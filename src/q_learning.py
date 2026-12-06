"""Part D (2): learn actions with Q-learning, then evaluate frozen policies.

    python src/q_learning.py

Training: seeds 11, 22, 33; 50,000 games each; alpha 0.1, gamma 1.0;
epsilon 0.2 and epsilon 0 (fresh tables each time). Exploration picks
uniformly between stick and hit; greedy ties are broken randomly with a
generator seeded with the training seed.

Evaluation: each frozen greedy table and the hit-below-20 baseline play
10,000 new games with evaluation seed 1011 / 1022 / 1033 (paired with
training seed 11 / 22 / 33). The evaluation environment is restarted with
the same seed for every policy. No exploration and no updates.
Outputs go to outputs/q-learning/.
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl import END, STICK, HIT, QLearning, fixed_policy  # noqa: E402
from common import OUTPUTS, MAX_ACTIONS, make_env, key, grid, write_versions  # noqa: E402

TRAIN_SEEDS = (11, 22, 33)
EVAL_SEED = {11: 1011, 22: 1022, 33: 1033}
EPSILONS = (0.2, 0.0)
N_TRAIN, N_EVAL, BLOCK = 50_000, 10_000, 1_000
ALPHA, GAMMA = 0.1, 1.0
OUT = OUTPUTS / "q-learning"


def train(seed, eps):
    env = make_env()
    rng = np.random.default_rng(seed)          # exploration + tie-breaking generator
    ql = QLearning(ALPHA, GAMMA)
    rewards, cutoffs = [], []
    for g in range(1, N_TRAIN + 1):
        obs, _ = env.reset(seed=seed) if g == 1 else env.reset()
        s, total, done = key(obs), 0.0, False
        for _ in range(MAX_ACTIONS):
            if eps > 0 and rng.random() < eps:     # exploration branch (absent when eps = 0)
                a = int(rng.integers(2))
            else:
                a = ql.greedy(s, rng)
            obs2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            s2 = END if done else key(obs2)
            ql.update(s, a, float(r), s2)          # terminal: target = r (no continuation)
            total += r
            if done:
                break
            s = s2
        if done:
            rewards.append(total)
        else:
            cutoffs.append(g)
    env.close()
    return ql, rewards, cutoffs


def evaluate(choose, eval_seed):
    """Play N_EVAL games with a frozen policy. choose(state, rng) -> action."""
    env = make_env()
    rng = np.random.default_rng(eval_seed)     # only used for ties in frozen tables
    res = dict(wins=0, losses=0, draws=0, cutoffs=0, total=0.0)
    for g in range(1, N_EVAL + 1):
        obs, _ = env.reset(seed=eval_seed) if g == 1 else env.reset()
        s, done = key(obs), False
        for _ in range(MAX_ACTIONS):
            obs2, r, term, trunc, _ = env.step(choose(s, rng))
            done = term or trunc
            if done:
                break
            s = key(obs2)
        if not done:
            res["cutoffs"] += 1
            continue
        res["total"] += r
        res["wins" if r > 0 else "losses" if r < 0 else "draws"] += 1
    env.close()
    played = N_EVAL - res["cutoffs"]
    res["mean"] = res["total"] / played if played else float("nan")
    return res


def save_table(ql, seed, eps):
    tag = f"seed{seed}_eps{eps}"
    states = sorted({s for (s, _a) in ql.count} | {s for (s, _a) in ql.Q})
    with open(OUT / f"q_{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player_sum", "dealer_showing", "usable_ace", "Q_stick", "Q_hit",
                    "visits_stick", "visits_hit", "greedy"])
        for s in states:
            qs, qh = ql.Q[(s, STICK)], ql.Q[(s, HIT)]
            greedy = "tie" if qs == qh else ("hit" if qh > qs else "stick")
            w.writerow([*s, f"{qs:.6f}", f"{qh:.6f}", ql.count[(s, STICK)], ql.count[(s, HIT)], greedy])

    def pol(s):
        if ql.count[(s, STICK)] + ql.count[(s, HIT)] == 0:
            return None
        qs, qh = ql.Q[(s, STICK)], ql.Q[(s, HIT)]
        return "?" if qs == qh else ("H" if qh > qs else "S")
    every = {(s, d, a): None for s in range(4, 22) for d in range(1, 11) for a in (0, 1)}
    P = {s: pol(s) for s in every}
    Qs = {s: (ql.Q[(s, STICK)] if ql.count[(s, STICK)] else None) for s in every}
    Qh = {s: (ql.Q[(s, HIT)] if ql.count[(s, HIT)] else None) for s in every}
    Ns = {s: ql.count[(s, STICK)] or None for s in every}
    Nh = {s: ql.count[(s, HIT)] or None for s in every}
    doc = [f"# Q-learning, training seed {seed}, epsilon {eps}", "",
           "Greedy policy: H = hit, S = stick, ? = tie (Q-values equal), `.` = state never visited.",
           "In Q and visit tables `.` means that action was never tried there (the 0 is only the "
           "initial value, not an estimate).", ""]
    f3 = lambda v: f"{v:+.3f}"  # noqa: E731
    for ace, name in ((1, "usable ace"), (0, "no usable ace")):
        doc += [f"## Greedy hit/stick - {name}", "", grid(P, ace, str, missing="."), "",
                f"## Q(stick) - {name}", "", grid(Qs, ace, f3), "",
                f"## Q(hit) - {name}", "", grid(Qh, ace, f3), "",
                f"## Visits to stick - {name}", "", grid(Ns, ace, str), "",
                f"## Visits to hit - {name}", "", grid(Nh, ace, str), ""]
    (OUT / f"policy_{tag}.md").write_text("\n".join(doc), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_versions()
    curves, results = {}, []
    baseline = {}
    for seed in TRAIN_SEEDS:
        ev = EVAL_SEED[seed]
        baseline[seed] = evaluate(lambda s, rng: fixed_policy(s[0]), ev)
        results.append((seed, "baseline hit<20", "-", ev, baseline[seed], 0))
        for eps in EPSILONS:
            ql, rewards, cutoffs = train(seed, eps)
            save_table(ql, seed, eps)
            blocks = [float(np.mean(rewards[i:i + BLOCK])) for i in range(0, len(rewards), BLOCK)]
            curves[(seed, eps)] = blocks
            res = evaluate(lambda s, rng, q=ql: q.greedy(s, rng), ev)
            results.append((seed, "Q-learning greedy", eps, ev, res, len(cutoffs)))
            print(f"seed {seed} eps {eps}: train mean {np.mean(rewards):+.4f}, train cut-offs {len(cutoffs)}, "
                  f"eval mean {res['mean']:+.4f} (baseline {baseline[seed]['mean']:+.4f})")

    with open(OUT / "training_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epsilon", "block", "games", "mean_reward"])
        for (seed, eps), bl in curves.items():
            for i, m in enumerate(bl, 1):
                w.writerow([seed, eps, i, i * BLOCK, f"{m:.4f}"])

    md = ["| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward "
          "| vs baseline |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    with open(OUT / "evaluation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["training_seed", "policy", "epsilon", "eval_seed", "wins", "losses", "draws",
                    "cutoffs", "mean_reward", "training_cutoffs"])
        for seed, name, eps, ev, r, tc in results:
            w.writerow([seed, name, eps, ev, r["wins"], r["losses"], r["draws"], r["cutoffs"],
                        f"{r['mean']:.4f}", tc])
            diff = "" if name.startswith("baseline") else f"{r['mean'] - baseline[seed]['mean']:+.4f}"
            label = name if eps == "-" else f"{name}, eps {eps}"
            md.append(f"| {seed} | {label} | {ev} | {r['wins']} | {r['losses']} | {r['draws']} | {r['cutoffs']} "
                      f"| {r['mean']:+.4f} | {diff} |")
    (OUT / "evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # Training curves (solid) vs frozen-policy evaluation (dashed) and baseline (dotted)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    colors = {11: "tab:blue", 22: "tab:orange", 33: "tab:green"}
    for ax, eps in zip(axes, EPSILONS):
        for seed in TRAIN_SEEDS:
            bl = curves[(seed, eps)]
            x = [(i + 1) * BLOCK for i in range(len(bl))]
            ax.plot(x, bl, color=colors[seed], lw=1.4, label=f"training, seed {seed}")
            r = next(r for s, n, e, _, r, _ in results if s == seed and e == eps)
            ax.axhline(r["mean"], color=colors[seed], ls="--", lw=1,
                       label=f"evaluation greedy, seed {seed} ({r['mean']:+.3f})")
        bmean = np.mean([baseline[s]["mean"] for s in TRAIN_SEEDS])
        ax.axhline(bmean, color="black", ls=":", lw=1.5, label=f"baseline hit<20, eval mean ({bmean:+.3f})")
        ax.set_title(f"Q-learning, epsilon = {eps}")
        ax.set_xlabel("training games")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel(f"mean reward per block of {BLOCK} games")
    fig.suptitle("Training mean reward (solid) vs frozen-policy evaluation on 10,000 new games (dashed)")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=130)


if __name__ == "__main__":
    main()
