"""Learning methods for HW7 (Blackjack), written from scratch.

States are any hashable keys (paper labels "A".."E" or Gymnasium
observations (player_sum, dealer_card, usable_ace)). The terminal
marker END has zero continuation value and is never a playable state.

Actions follow Gymnasium: 0 = stick, 1 = hit.
"""
from collections import defaultdict

END = "END"
STICK, HIT = 0, 1
ACTIONS = (STICK, HIT)
ACTION_NAME = {STICK: "stick", HIT: "hit"}


def fixed_policy(player_sum):
    """Baseline policy: hit below 20, stick at 20 or 21."""
    return HIT if player_sum < 20 else STICK


# ---------------------------------------------------------------------------
# 1. Model-based learning + fixed-policy evaluation
# ---------------------------------------------------------------------------
class ModelBased:
    """Counts transitions, estimates T(s'|s,a) and mean R(s,a,s')."""

    def __init__(self):
        self.n_sa = defaultdict(int)          # N(s,a)
        self.n_sas = defaultdict(int)         # N(s,a,s')
        self.r_sum = defaultdict(float)       # sum of rewards for (s,a,s')

    def observe(self, s, a, r, s2):
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.r_sum[(s, a, s2)] += r

    def model(self):
        """Return {(s,a): [(s2, T, R_mean, N)]} for observed pairs only."""
        out = defaultdict(list)
        for (s, a, s2), n in self.n_sas.items():
            out[(s, a)].append((s2, n / self.n_sa[(s, a)], self.r_sum[(s, a, s2)] / n, n))
        return out

    def evaluate(self, policy, states, sweeps=None, tol=None, max_sweeps=10_000):
        """Synchronous policy evaluation with the learned model.

        policy(s) -> action. Only the previous sweep's values are used.
        A state whose policy action was never observed gets no estimate (None).
        Returns (history_of_value_dicts, converged, n_sweeps, last_delta).
        """
        model = self.model()
        V = {s: 0.0 for s in states}
        history = [dict(V)]
        n, delta, converged = 0, 0.0, False
        limit = sweeps if sweeps is not None else max_sweeps
        while n < limit:
            newV = {}
            for s in states:
                outs = model.get((s, policy(s)))
                if not outs:
                    newV[s] = None                      # unobserved: no estimate
                    continue
                total = 0.0
                for s2, t, r, _ in outs:
                    v2 = 0.0 if s2 == END else (V.get(s2) or 0.0)
                    total += t * (r + v2)
                newV[s] = total
            delta = max((abs((newV[s] or 0.0) - (V[s] or 0.0)) for s in states), default=0.0)
            V = newV
            n += 1
            history.append(dict(V))
            if tol is not None and delta < tol:
                converged = True
                break
        return history, converged, n, delta


# ---------------------------------------------------------------------------
# 2. Direct evaluation: every-visit Monte Carlo
# ---------------------------------------------------------------------------
class MonteCarlo:
    def __init__(self):
        self.ret_sum = defaultdict(float)
        self.count = defaultdict(int)
        self.returns = defaultdict(list)       # kept only for the paper replay
        self.keep_returns = False

    def process_game(self, transitions, gamma=1.0):
        """transitions: list of (s, a, r, s2). Every visit gets its return."""
        G = 0.0
        visits = []
        for s, a, r, s2 in reversed(transitions):
            G = r + gamma * G
            visits.append((s, G))
        for s, G in reversed(visits):
            self.ret_sum[s] += G
            self.count[s] += 1
            if self.keep_returns:
                self.returns[s].append(G)
        return list(reversed(visits))

    def value(self, s):
        return self.ret_sum[s] / self.count[s] if self.count[s] else None


# ---------------------------------------------------------------------------
# 3. TD(0)
# ---------------------------------------------------------------------------
class TD0:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.V = defaultdict(float)
        self.count = defaultdict(int)

    def update(self, s, r, s2):
        old = self.V[s]
        v2 = 0.0 if s2 == END else self.V[s2]
        target = r + self.gamma * v2
        new = old + self.alpha * (target - old)
        self.V[s] = new
        self.count[s] += 1
        return old, v2, target, new


# ---------------------------------------------------------------------------
# 4. Q-learning
# ---------------------------------------------------------------------------
class QLearning:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.Q = defaultdict(float)            # (s,a) -> value, unseen = 0
        self.count = defaultdict(int)

    def max_q(self, s):
        if s == END:
            return 0.0
        return max(self.Q[(s, a)] for a in ACTIONS)   # both actions, unseen = 0

    def update(self, s, a, r, s2):
        old = self.Q[(s, a)]
        m = self.max_q(s2)
        target = r + self.gamma * m
        new = old + self.alpha * (target - old)
        self.Q[(s, a)] = new
        self.count[(s, a)] += 1
        return old, m, target, new

    def greedy(self, s, rng):
        """Greedy action; ties broken randomly with the seeded generator."""
        q = [self.Q[(s, a)] for a in ACTIONS]
        best = max(q)
        ties = [a for a in ACTIONS if q[a] == best]
        return ties[0] if len(ties) == 1 else int(rng.choice(ties))
