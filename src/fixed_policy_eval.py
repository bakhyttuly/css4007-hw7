"""Part D (1): evaluate the fixed policy "hit below 20" on simulated games.

    python src/fixed_policy_eval.py

For seeds 11, 22, 33: deal 10,000 games with Gymnasium, log every transition,
then feed the SAME saved games in the same order to the learned model
(policy evaluation), every-visit Monte Carlo and TD(0). Estimates are saved
after 100, 1,000 and 10,000 games in outputs/fixed-policy/.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl import END, ACTIONS, ACTION_NAME, ModelBased, MonteCarlo, TD0, fixed_policy  # noqa: E402
from common import OUTPUTS, MAX_ACTIONS, make_env, key, grid, write_versions  # noqa: E402

SEEDS = (11, 22, 33)
N_GAMES = 10_000
CHECKPOINTS = (100, 1_000, 10_000)
ALPHA, GAMMA, TOL, MAX_SWEEPS = 0.1, 1.0, 1e-6, 10_000
OUT = OUTPUTS / "fixed-policy"


def collect(seed):
    """Play N_GAMES with the fixed policy. Learners never see hidden cards:
    only observations, actions and rewards are logged."""
    env = make_env()
    games, cutoffs = [], []
    for g in range(1, N_GAMES + 1):
        obs, _ = env.reset(seed=seed) if g == 1 else env.reset()   # seed only the first reset
        s, trans, done = key(obs), [], False
        for step in range(1, MAX_ACTIONS + 1):
            a = fixed_policy(s[0])
            obs2, r, term, trunc, _ = env.step(a)
            done = term or trunc
            s2 = END if done else key(obs2)            # terminal -> END for the learners
            trans.append((step, s, a, float(r), s2, done))
            if done:
                break
            s = s2
        (games if done else cutoffs).append((g, trans))
    env.close()
    return games, cutoffs


def save_log(seed, games):
    with open(OUT / f"games_seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action",
                    "reward", "next_player_sum", "next_dealer_showing", "next_usable_ace", "terminal"])
        for g, trans in games:
            for step, s, a, r, s2, done in trans:
                nxt = ("END", "", "") if s2 == END else s2
                w.writerow([seed, g, step, *s, a, int(r), *nxt, int(done)])


def learn(games):
    """Feed the saved games, in order, to the three learners; snapshot at checkpoints."""
    mb, mc, td = ModelBased(), MonteCarlo(), TD0(ALPHA, GAMMA)
    snaps = {}
    for i, (g, trans) in enumerate(games, 1):
        mc.process_game([(s, a, r, s2) for _, s, a, r, s2, _ in trans], GAMMA)
        for _, s, a, r, s2, _ in trans:
            mb.observe(s, a, r, s2)
            td.update(s, r, s2)
        if i in CHECKPOINTS:
            states = sorted({s for (s, _a) in mb.n_sa})
            pol = lambda s: fixed_policy(s[0])  # noqa: E731
            hist, conv, n_sw, delta = mb.evaluate(pol, states, tol=TOL, max_sweeps=MAX_SWEEPS)
            V_mb = hist[-1]
            # successors that are nonterminal but never had their policy action observed
            missing_succ = {s for (s, a, s2) in mb.n_sas
                            if s2 != END and (s2, fixed_policy(s2[0])) not in mb.n_sa}
            snaps[i] = dict(
                states=states, visits={s: mc.count[s] for s in states},
                mb=V_mb, mc={s: mc.value(s) for s in states}, td={s: td.V[s] for s in states},
                converged=conv, sweeps=n_sw, delta=delta, missing_succ=missing_succ,
                unobserved=[(s, a) for s in states for a in ACTIONS if (s, a) not in mb.n_sa],
            )
    return snaps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write_versions()
    summary = ["# Part D (1) - fixed policy (hit below 20) evaluated three ways", "",
               f"Seeds {SEEDS}, {N_GAMES} games each; gamma {GAMMA}; TD alpha {ALPHA}; "
               f"model-based tolerance {TOL}, at most {MAX_SWEEPS} sweeps.", "",
               "| Seed | Games | Cut-offs | Checkpoint | States seen | Model sweeps | Converged | Last change "
               "| Unobserved (s,a) | Successors without info |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    allsnaps = {}
    for seed in SEEDS:
        games, cutoffs = collect(seed)
        save_log(seed, games)
        snaps = learn(games)
        allsnaps[seed] = snaps
        with open(OUT / f"values_seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["checkpoint", "player_sum", "dealer_showing", "usable_ace", "visits",
                        "model_based", "monte_carlo", "td0"])
            for n, sn in snaps.items():
                for s in sn["states"]:
                    w.writerow([n, *s, sn["visits"][s], *(("" if sn[m][s] is None else f"{sn[m][s]:.6f}")
                                                         for m in ("mb", "mc", "td"))])
        for n, sn in snaps.items():
            summary.append(f"| {seed} | {N_GAMES} | {len(cutoffs)} | {n} | {len(sn['states'])} | {sn['sweeps']} "
                           f"| {'yes' if sn['converged'] else 'NO'} | {sn['delta']:.1e} | {len(sn['unobserved'])} "
                           f"| {len(sn['missing_succ'])} |")
            doc = [f"# Fixed-policy values, seed {seed}, after {n} games", "",
                   "Rows: player sum. Columns: dealer showing card (A = ace). "
                   "`.` = state never visited, so no estimate (not a zero).", ""]
            f3 = lambda v: f"{v:+.3f}"  # noqa: E731
            for ace, name in ((1, "usable ace"), (0, "no usable ace")):
                doc += [f"## Visit counts - {name}", "", grid(sn["visits"], ace, str), ""]
                for m, title in (("mb", "Model-based"), ("mc", "Monte Carlo"), ("td", "TD(0)")):
                    doc += [f"## {title} - {name}", "", grid(sn[m], ace, f3), ""]
            (OUT / f"tables_seed{seed}_n{n}.md").write_text("\n".join(doc), encoding="utf-8")
        print(f"seed {seed}: {len(games)} games, {len(cutoffs)} cut-offs")

    # Compare methods at frequently and rarely visited states (chosen from seed 11 at 10,000 games)
    last = allsnaps[SEEDS[0]][CHECKPOINTS[-1]]
    order = sorted(last["states"], key=lambda s: last["visits"][s])
    picks = order[-3:][::-1] + [s for s in order if last["visits"][s] >= 1][:3]
    summary += ["", "## Methods at frequently and rarely visited states", "",
                "State = (player sum, dealer card, usable ace). `-` = not visited yet.", "",
                "| State | Seed | Games | Visits | Model-based | Monte Carlo | TD(0) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    show = lambda v: "-" if v is None else f"{v:+.3f}"  # noqa: E731
    for s in picks:
        for seed in SEEDS:
            for n in CHECKPOINTS:
                sn = allsnaps[seed][n]
                summary.append(f"| {s} | {seed} | {n} | {sn['visits'].get(s, 0)} | {show(sn['mb'].get(s))} "
                               f"| {show(sn['mc'].get(s))} | {show(sn['td'].get(s))} |")
    unobs = sorted({ACTION_NAME[a] for s, a in last["unobserved"]})
    summary += ["", "Unobserved state-action pairs: under the fixed policy only one action is ever taken in "
                f"each state, so the other action ({', '.join(unobs)}) is never observed. Those pairs have no "
                "model entry and no estimate; they are not needed to evaluate this policy.",
                "Successors without information: a nonterminal next state whose policy action was never "
                "observed would have no outgoing model and its value would be unknown. The column above "
                "counts such cases; every observed successor was itself played later in the same game, "
                "so the count is 0 unless a game was cut off."]
    (OUT / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
