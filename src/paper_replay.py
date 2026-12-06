"""Part C: reproduce the Part B paper calculations on the supplied histories.

Run from the repository root:
    python src/paper_replay.py

Reads data/paper-games.csv and data/states.csv (no Gymnasium dealing) and
writes outputs/paper-replay/replay_output.txt, comparison.csv, comparison.md.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl import END, ACTIONS, ACTION_NAME, ModelBased, MonteCarlo, TD0, QLearning, fixed_policy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "paper-replay"
ALPHA, GAMMA = 0.1, 1.0
LABELS = ["A", "B", "C", "D", "E"]

# Values from the handwritten Part B (paper/scans/partB-*.jpg), as written there.
PAPER = {
    ("Model-based", "V1", "A"): -0.3333, ("Model-based", "V1", "B"): 0, ("Model-based", "V1", "C"): 0,
    ("Model-based", "V1", "D"): 0, ("Model-based", "V1", "E"): 0,
    ("Model-based", "V2", "A"): -0.3333, ("Model-based", "V2", "B"): 0, ("Model-based", "V2", "C"): 0,
    ("Model-based", "V2", "D"): 0, ("Model-based", "V2", "E"): 0,
    ("Monte Carlo", "average", "A"): -0.3333, ("Monte Carlo", "average", "B"): 0,
    ("Monte Carlo", "average", "C"): 0, ("Monte Carlo", "average", "D"): 0, ("Monte Carlo", "average", "E"): 0,
}
PAPER_TD = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
            -0.073, 0.091, -0.1657, 0, 0, 0, -0.14003, -0.0181]
PAPER_Q = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
           -0.072, 0.091, -0.1648, 0, 0, 0, -0.13922, -0.0181]
PAPER_Q_FINAL = {("A", 1): -0.13922, ("A", 0): 0, ("B", 1): 0, ("B", 0): -0.0181,
                 ("C", 1): 0, ("C", 0): 0, ("D", 1): 0, ("D", 0): 0, ("E", 1): 0, ("E", 0): 0}


def load():
    states = {}
    with open(ROOT / "data" / "states.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            states[row["label"]] = (int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"]))
    games = {}
    with open(ROOT / "data" / "paper-games.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            games.setdefault(int(row["game"]), []).append(
                (row["state"], int(row["action"]), float(row["reward"]), row["next_state"]))
    return states, [games[g] for g in sorted(games)]


def fmt(x):
    return "unobserved" if x is None else f"{x:.6f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    states, games = load()
    policy = lambda s: fixed_policy(states[s][0])  # noqa: E731
    lines, rows = [], []
    p = lines.append

    p("HW7 Part C - replay of the supplied paper histories")
    p(f"gamma = {GAMMA}, alpha = {ALPHA}, all tables start at 0, V(END) = 0")
    p("Policy for evaluation: hit below 20, stick at 20 or 21 -> " +
      ", ".join(f"{s}={ACTION_NAME[policy(s)]}" for s in LABELS))
    p("States: " + ", ".join(f"{s}={states[s]}" for s in LABELS))

    # ---------------- 1. Model-based -----------------
    p("\n=== 1. Model-based learning (two synchronous sweeps) ===")
    mb = ModelBased()
    for g in games:
        for s, a, r, s2 in g:
            mb.observe(s, a, r, s2)
    p("Counts N(s,a):")
    for s in LABELS:
        for a in ACTIONS:
            n = mb.n_sa.get((s, a), 0)
            p(f"  N({s},{ACTION_NAME[a]}) = {n}" + ("   <- unobserved" if n == 0 else ""))
    p("Learned model (s, a, s'): N, T = N/N(s,a), mean R:")
    for (s, a), outs in sorted(mb.model().items()):
        for s2, t, r, n in outs:
            p(f"  ({s},{ACTION_NAME[a]},{s2}): N={n}, T={n}/{mb.n_sa[(s, a)]}={t:.6f}, R={r:.6f}")
    hist, _, _, _ = mb.evaluate(policy, LABELS, sweeps=2)
    for k in (1, 2):
        p(f"Sweep {k}: " + ", ".join(f"V{k}({s})={fmt(hist[k][s])}" for s in LABELS))
        for s in LABELS:
            rows.append(("Model-based", s, f"V{k}", PAPER[("Model-based", f"V{k}", s)], hist[k][s]))

    # ---------------- 2. Monte Carlo -----------------
    p("\n=== 2. Every-visit Monte Carlo (one pass) ===")
    mc = MonteCarlo()
    mc.keep_returns = True
    for i, g in enumerate(games, 1):
        visits = mc.process_game(g, GAMMA)
        p(f"Game {i}: " + ", ".join(f"{s} G={G:+.0f}" for s, G in visits))
    for s in LABELS:
        p(f"  {s}: returns {mc.returns[s]}, count {mc.count[s]}, average {fmt(mc.value(s))}")
        rows.append(("Monte Carlo", s, "average", PAPER[("Monte Carlo", "average", s)], mc.value(s)))

    # ---------------- 3. TD(0) -----------------
    p("\n=== 3. TD(0), two passes over games 1-4 ===")
    td = TD0(ALPHA, GAMMA)
    u = 0
    for pas in (1, 2):
        p(f"Pass {pas}")
        for gi, g in enumerate(games, 1):
            for s, a, r, s2 in g:
                old, v2, target, new = td.update(s, r, s2)
                u += 1
                p(f"  {u:2d}. G{gi} {s}->{s2}: old {old:.6f}, r {r:+.0f}, V(s') {v2:.6f}, "
                  f"target {target:.6f}, new {new:.6f}")
                rows.append(("TD(0)", s, f"pass {pas}, update {u}", PAPER_TD[u - 1], new))
        p("  values: " + ", ".join(f"{s}={td.V[s]:.6f}" for s in LABELS))

    # ---------------- 4. Q-learning -----------------
    p("\n=== 4. Q-learning, fresh table, two passes over games 1-4 ===")
    ql = QLearning(ALPHA, GAMMA)
    u = 0
    for pas in (1, 2):
        p(f"Pass {pas}")
        for gi, g in enumerate(games, 1):
            for s, a, r, s2 in g:
                old, m, target, new = ql.update(s, a, r, s2)
                u += 1
                p(f"  {u:2d}. G{gi} ({s},{ACTION_NAME[a]})->{s2}: old {old:.6f}, r {r:+.0f}, "
                  f"max Q(s') {m:.6f}, target {target:.6f}, new {new:.6f}")
                rows.append(("Q-learning", f"({s},{ACTION_NAME[a]})", f"pass {pas}, update {u}", PAPER_Q[u - 1], new))
    p("Final Q-table (untried = never updated, still the initial 0):")
    for s in LABELS:
        qh, qs = ql.Q[(s, 1)], ql.Q[(s, 0)]
        tag = lambda a: "" if ql.count[(s, a)] else " (untried)"  # noqa: E731
        greedy = "tie hit/stick" if qh == qs else ("hit" if qh > qs else "stick")
        p(f"  {s}: Q(hit)={qh:.6f}{tag(1)}, Q(stick)={qs:.6f}{tag(0)}, greedy: {greedy}")
        for a in (1, 0):
            rows.append(("Q-learning", f"({s},{ACTION_NAME[a]})", "final", PAPER_Q_FINAL[(s, a)], ql.Q[(s, a)]))

    # ---------------- comparison -----------------
    p("\n=== Paper vs program ===")
    with open(OUT / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "state/state-action", "sweep/pass/update", "paper", "program", "difference"])
        md = ["| Method | State / action | Sweep / pass / update | Paper | Program | Difference |",
              "| --- | --- | --- | ---: | ---: | ---: |"]
        worst = 0.0
        for meth, st, step, paper, prog in rows:
            d = prog - paper
            worst = max(worst, abs(d))
            w.writerow([meth, st, step, paper, repr(prog), f"{d:.2e}"])
            md.append(f"| {meth} | {st} | {step} | {paper} | {prog:.6f} | {d:+.1e} |")
    (OUT / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    p(f"{len(rows)} values compared; largest |paper - program| = {worst:.2e}")
    p("All differences come from rounding on paper (e.g. -1/3 written as -0.3333); "
      "the program keeps full precision." if worst < 1e-4 else "CHECK: difference above rounding level!")

    text = "\n".join(lines) + "\n"
    (OUT / "replay_output.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
