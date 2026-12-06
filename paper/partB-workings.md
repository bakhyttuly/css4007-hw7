# HW7 Part B — Four methods on paper

Fixed policy: hit below 20, stick at 20 or 21 (A hit, B stick, C hit, D hit, E stick). Discount gamma = 1.0, learning rate alpha = 0.1, everything starts at 0. Dealer shows 6. END is a terminal marker with value 0.

States: A = (18, no ace), B = (20, no ace), C = (17, usable ace), D = (17, no ace), E = (21, no ace).

Games (state, action, next state, reward):

| Game | Step | State | Action | Next | Reward |
| --- | ---: | --- | --- | --- | ---: |
| 1 | 1 | A | hit | B | 0 |
| 1 | 2 | B | stick | END | +1 |
| 2 | 1 | A | hit | END | -1 |
| 3 | 1 | C | hit | D | 0 |
| 3 | 2 | D | hit | E | 0 |
| 3 | 3 | E | stick | END | 0 |
| 4 | 1 | A | hit | B | 0 |
| 4 | 2 | B | stick | END | -1 |

---

## 1. Model-based learning

**Rules.**
N(s,a) = number of times a was taken in s. N(s,a,s') = number of times it led to s'.
T^(s'|s,a) = N(s,a,s') / N(s,a). R^(s,a,s') = mean of the rewards seen for that triple.
Policy evaluation sweep: V_{k+1}(s) = sum over s' of T^(s'|s,pi(s)) * [ R^(s,pi(s),s') + V_k(s') ], with V_k(END) = 0, using only the previous sweep.

**Counts.**

| (s, a) | N(s,a) | Observed outcomes |
| --- | ---: | --- |
| (A, hit) | 3 | B twice (games 1, 4), END once (game 2) |
| (B, stick) | 2 | END twice (reward +1 in game 1, -1 in game 4) |
| (C, hit) | 1 | D |
| (D, hit) | 1 | E |
| (E, stick) | 1 | END |

Unobserved: (A, stick), (B, hit), (C, stick), (D, stick), (E, hit).

**Learned model.**

| (s, a, s') | N | T^ = N / N(s,a) | Rewards seen | R^ (mean) |
| --- | ---: | --- | --- | ---: |
| (A, hit, B) | 2 | 2/3 = 0.6667 | 0, 0 | 0 |
| (A, hit, END) | 1 | 1/3 = 0.3333 | -1 | -1 |
| (B, stick, END) | 2 | 2/2 = 1 | +1 and -1 | (+1 + -1)/2 = 0 |
| (C, hit, D) | 1 | 1 | 0 | 0 |
| (D, hit, E) | 1 | 1 | 0 | 0 |
| (E, stick, END) | 1 | 1 | 0 | 0 |

**Sweep 1 (V0 = 0 for all states).**
- V1(A) = 2/3 * (0 + V0(B)) + 1/3 * (-1 + 0) = 2/3 * 0 - 1/3 = -1/3 = -0.3333
- V1(B) = 1 * (0 + 0) = 0
- V1(C) = 1 * (0 + V0(D)) = 0
- V1(D) = 1 * (0 + V0(E)) = 0
- V1(E) = 1 * (0 + 0) = 0

**Sweep 2 (use V1 only).**
- V2(A) = 2/3 * (0 + V1(B)) + 1/3 * (-1 + 0) = 2/3 * (0 + 0) - 1/3 = -1/3 = -0.3333
- V2(B) = 1 * (0 + 0) = 0
- V2(C) = 1 * (0 + V1(D)) = 0
- V2(D) = 1 * (0 + V1(E)) = 0
- V2(E) = 1 * (0 + 0) = 0

| State | V0 | V1 | V2 |
| --- | ---: | ---: | ---: |
| A | 0 | -0.3333 | -0.3333 |
| B | 0 | 0 | 0 |
| C | 0 | 0 | 0 |
| D | 0 | 0 | 0 |
| E | 0 | 0 | 0 |

**Why sample probabilities need not match true game probabilities.** They are frequencies from three tries at A and two at B. With so few samples, 2/3 and 1/3 can be far from the true chances (hitting 18 against a 6 busts much more often than one time in three), and the mean reward at B depends on one win and one loss. More games would move the estimates toward the truth. Also, these four histories were constructed, not drawn at random.

---

## 2. Direct evaluation (every-visit Monte Carlo)

**Rule.** For every visit to a nonterminal state, the return G = sum of the rewards from that step until the game ends (gamma = 1). The estimate of V(s) is the average of G over all visits to s.

| Game | Visit | Rewards from here to the end | G |
| --- | --- | --- | ---: |
| 1 | A (step 1) | 0 + 1 | +1 |
| 1 | B (step 2) | +1 | +1 |
| 2 | A (step 1) | -1 | -1 |
| 3 | C (step 1) | 0 + 0 + 0 | 0 |
| 3 | D (step 2) | 0 + 0 | 0 |
| 3 | E (step 3) | 0 | 0 |
| 4 | A (step 1) | 0 + -1 | -1 |
| 4 | B (step 2) | -1 | -1 |

| State | Returns | Count | Average |
| --- | --- | ---: | ---: |
| A | +1, -1, -1 | 3 | (1 - 1 - 1)/3 = -1/3 = -0.3333 |
| B | +1, -1 | 2 | (1 - 1)/2 = 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

---

## 3. TD(0)

**Rule.** After every transition, target = r + gamma * V(s') (V(END) = 0), and new V(s) = old V(s) + alpha * (target - old V(s)), with alpha = 0.1. Values carry over between games; pass 2 replays games 1-4 without resetting.

**Pass 1** (start with V = 0 for A-E)

| Update | Transition | Old V(s) | r | V(s') | Target = r + V(s') | New V(s) = old + 0.1 (target - old) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | G1 A -> B | 0 | 0 | 0 | 0 | 0 + 0.1 (0 - 0) = 0 |
| 2 | G1 B -> END | 0 | +1 | 0 | 1 | 0 + 0.1 (1 - 0) = 0.1 |
| 3 | G2 A -> END | 0 | -1 | 0 | -1 | 0 + 0.1 (-1 - 0) = -0.1 |
| 4 | G3 C -> D | 0 | 0 | 0 | 0 | 0 |
| 5 | G3 D -> E | 0 | 0 | 0 | 0 | 0 |
| 6 | G3 E -> END | 0 | 0 | 0 | 0 | 0 |
| 7 | G4 A -> B | -0.1 | 0 | 0.1 | 0.1 | -0.1 + 0.1 (0.1 + 0.1) = -0.08 |
| 8 | G4 B -> END | 0.1 | -1 | 0 | -1 | 0.1 + 0.1 (-1 - 0.1) = -0.01 |

Values after pass 1: A = -0.08, B = -0.01, C = D = E = 0.

**Pass 2** (continue from those values)

| Update | Transition | Old V(s) | r | V(s') | Target | New V(s) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 9 | G1 A -> B | -0.08 | 0 | -0.01 | -0.01 | -0.08 + 0.1 (-0.01 + 0.08) = -0.073 |
| 10 | G1 B -> END | -0.01 | +1 | 0 | 1 | -0.01 + 0.1 (1 + 0.01) = 0.091 |
| 11 | G2 A -> END | -0.073 | -1 | 0 | -1 | -0.073 + 0.1 (-1 + 0.073) = -0.1657 |
| 12 | G3 C -> D | 0 | 0 | 0 | 0 | 0 |
| 13 | G3 D -> E | 0 | 0 | 0 | 0 | 0 |
| 14 | G3 E -> END | 0 | 0 | 0 | 0 | 0 |
| 15 | G4 A -> B | -0.1657 | 0 | 0.091 | 0.091 | -0.1657 + 0.1 (0.091 + 0.1657) = -0.14003 |
| 16 | G4 B -> END | 0.091 | -1 | 0 | -1 | 0.091 + 0.1 (-1 - 0.091) = -0.0181 |

| State | After pass 1 | After pass 2 |
| --- | ---: | ---: |
| A | -0.08 | -0.14003 |
| B | -0.01 | -0.0181 |
| C | 0 | 0 |
| D | 0 | 0 |
| E | 0 | 0 |

---

## 4. Q-learning

**Rule.** After every transition, target = r + gamma * max over a' of Q(s', a') over **both** hit and stick (unobserved actions count as 0; Q(END, .) = 0). New Q(s,a) = old Q(s,a) + 0.1 (target - old Q(s,a)). Start with a fresh Q-table of zeros and replay games 1-4 twice.

**Pass 1**

| Update | Transition | Old Q(s,a) | r | max Q(s', .) | Target | New Q(s,a) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | G1 (A, hit) -> B | 0 | 0 | max(Q(B,hit)=0, Q(B,stick)=0) = 0 | 0 | 0 |
| 2 | G1 (B, stick) -> END | 0 | +1 | 0 | 1 | 0.1 |
| 3 | G2 (A, hit) -> END | 0 | -1 | 0 | -1 | -0.1 |
| 4 | G3 (C, hit) -> D | 0 | 0 | 0 | 0 | 0 |
| 5 | G3 (D, hit) -> E | 0 | 0 | 0 | 0 | 0 |
| 6 | G3 (E, stick) -> END | 0 | 0 | 0 | 0 | 0 |
| 7 | G4 (A, hit) -> B | -0.1 | 0 | max(Q(B,hit)=0, Q(B,stick)=0.1) = 0.1 | 0.1 | -0.1 + 0.1 (0.1 + 0.1) = -0.08 |
| 8 | G4 (B, stick) -> END | 0.1 | -1 | 0 | -1 | 0.1 + 0.1 (-1 - 0.1) = -0.01 |

**Pass 2**

| Update | Transition | Old Q(s,a) | r | max Q(s', .) | Target | New Q(s,a) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 9 | G1 (A, hit) -> B | -0.08 | 0 | max(Q(B,hit)=0, Q(B,stick)=-0.01) = 0 | 0 | -0.08 + 0.1 (0 + 0.08) = -0.072 |
| 10 | G1 (B, stick) -> END | -0.01 | +1 | 0 | 1 | -0.01 + 0.1 (1 + 0.01) = 0.091 |
| 11 | G2 (A, hit) -> END | -0.072 | -1 | 0 | -1 | -0.072 + 0.1 (-1 + 0.072) = -0.1648 |
| 12 | G3 (C, hit) -> D | 0 | 0 | 0 | 0 | 0 |
| 13 | G3 (D, hit) -> E | 0 | 0 | 0 | 0 | 0 |
| 14 | G3 (E, stick) -> END | 0 | 0 | 0 | 0 | 0 |
| 15 | G4 (A, hit) -> B | -0.1648 | 0 | max(Q(B,hit)=0, Q(B,stick)=0.091) = 0.091 | 0.091 | -0.1648 + 0.1 (0.091 + 0.1648) = -0.13922 |
| 16 | G4 (B, stick) -> END | 0.091 | -1 | 0 | -1 | 0.091 + 0.1 (-1 - 0.091) = -0.0181 |

**Final Q-values after pass 2, with greedy actions**

| State | Q(hit) | Q(stick) | Greedy action |
| --- | ---: | ---: | --- |
| A | -0.13922 | 0 (never tried) | stick (0 > -0.13922) |
| B | 0 (never tried) | -0.0181 | hit (0 > -0.0181) |
| C | 0 | 0 (never tried) | tie hit / stick |
| D | 0 | 0 (never tried) | tie hit / stick |
| E | 0 (never tried) | 0 | tie hit / stick |

**Why an untried action's zero does not show it is good.** The 0 is only the starting value; no game ever tried it. At B (sum 20) hitting would bust on almost every card except an ace, so its true value is probably very negative, yet its estimate 0 beats the observed Q(B, stick) = -0.0181. The greedy choice at B comes from missing experience, not evidence. Exploring such actions is how Q-learning corrects this.

---

## Final comparison of the four methods

| State | Model-based V2 | Monte Carlo (count) | TD(0) after pass 2 | Q(hit) | Q(stick) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | -0.3333 | -0.3333 (3) | -0.14003 | -0.13922 | 0 (untried) |
| B | 0 | 0 (2) | -0.0181 | 0 (untried) | -0.0181 |
| C | 0 | 0 (1) | 0 | 0 | 0 (untried) |
| D | 0 | 0 (1) | 0 | 0 | 0 (untried) |
| E | 0 | 0 (1) | 0 | 0 (untried) | 0 |

**Why the tables need not agree.**
- Model-based evaluation and Monte Carlo use all the samples at once with equal weight, so for A they give the plain average -1/3.
- TD(0) uses alpha = 0.1 and has only seen 16 updates; it moves part of the way towards each target, and bootstraps from successor values that are themselves still moving, so A is still at -0.14 and has not reached -0.33.
- Q-learning estimates the value of one action and takes a max at the successor, so it estimates something different (action values of a greedy continuation), not the value of the fixed policy.
- The sample is tiny and constructed, and the methods process it in different amounts (one MC pass, two TD/Q passes, two sweeps).
- Replaying fixed games checks the update formulas; it does not test action selection or exploration.
