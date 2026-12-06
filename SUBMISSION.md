# HW7 submission — Blackjack

## AI-use declaration

I used Claude (Anthropic) in this homework:

- **Part A and Part B:** Claude explained the questions and checked my numbers. It also gave me a short text that I copied by hand on paper. The scans in `paper/scans/` are my handwriting. The typed versions (`paper/partA-answers.md`, `paper/partB-workings.md`) were made with AI help.
- **Parts C and D:** Claude wrote the code in `src/`, ran the experiments and helped write this file. I read the code and the results and can explain them.
- Claude also helped with git commits.

## Setup and reproduction

Versions used (also in `outputs/versions.txt`): Python 3.13, **gymnasium 1.4.0**, numpy 2.2.3, matplotlib 3.10.1.
Environment: `Blackjack-v1`, `natural=False`, `sab=False`. Actions: 0 = stick, 1 = hit.

```bash
pip install -r requirements.txt
python src/paper_replay.py        # Part C  -> outputs/paper-replay/
python src/fixed_policy_eval.py   # Part D1 -> outputs/fixed-policy/   (~2 s)
python src/q_learning.py          # Part D2 -> outputs/q-learning/     (~20 s)
```

Code:

| File | What it does |
| --- | --- |
| `src/rl.py` | The four learners, written from scratch: `ModelBased`, `MonteCarlo` (every-visit), `TD0`, `QLearning`. Fixed policy: hit below 20. |
| `src/paper_replay.py` | Part C: replays `data/paper-games.csv` and compares with the paper. |
| `src/fixed_policy_eval.py` | Part D1: deals games, saves logs, runs the three evaluation methods. |
| `src/q_learning.py` | Part D2: Q-learning training, frozen-policy evaluation, plots. |
| `src/common.py` | Environment, observation keys, table printing, versions. |

All settings follow the README: discount 1.0, learning rate 0.1, tables start at 0, terminal transitions are converted to `END` (value 0), 100-player-action safety limit.

## Part A — Count states and actions

- Scans: `paper/scans/partA-1-blackjack.jpg` … `partA-6-table.jpg` (Blackjack, Durak, Durak defense, tic-tac-toe, Nim, comparison table).
- Typed copy with all answers: [`paper/partA-answers.md`](paper/partA-answers.md). It also has the MDP description and the "why usable ace" answer, and the Durak simulator-state answer, which are not on the scans.

Main results: Blackjack 10·10·2 = 200 observations, 400 Q-entries (exact for this restricted table, only part of the full state). Durak C(36,6) = 1,947,792 hands, C(29,6) = 475,020 opponent hands, 6 openings, 4 legal defense actions. Tic-tac-toe 3⁹ = 19,683 encodings (upper bound), X to move, 5 legal moves. Nim 3·4·5 = 60 configurations, ×2 = 120 encodings, 9 / 3 / 0 actions.

## Part B — Paper calculations

Scans (committed before any learning code, commit `b296d7b`):
`paper/scans/partB-1-model-based.jpg`, `partB-2-model-sweeps-mc.jpg`, `partB-3-td.jpg`, `partB-4-td-q-pass1.jpg`, `partB-5-q-pass2.jpg`, `partB-6-tables.jpg`.
No corrections were needed: Part C matched every value.

## Part C — Reproduce the calculations

Command: `python src/paper_replay.py`. Full output: [`outputs/paper-replay/replay_output.txt`](outputs/paper-replay/replay_output.txt) (counts, probabilities, mean rewards, both sweeps, MC returns, every TD and Q update, final tables).
Full table of all 57 compared values: [`outputs/paper-replay/comparison.md`](outputs/paper-replay/comparison.md). Below are the nonzero values (the other 34 values are 0 on paper and 0 in the program).

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | A | V1 | -0.3333 | -0.333333 | -3.3e-05 | -1/3 rounded on paper |
| Model-based | A | V2 | -0.3333 | -0.333333 | -3.3e-05 | -1/3 rounded on paper |
| Monte Carlo | A | average (3 returns) | -0.3333 | -0.333333 | -3.3e-05 | -1/3 rounded on paper |
| TD(0) | B | pass 1, update 2 | 0.1 | 0.1 | 0 | match |
| TD(0) | A | pass 1, update 3 | -0.1 | -0.1 | 0 | match |
| TD(0) | A | pass 1, update 7 | -0.08 | -0.08 | 0 | match |
| TD(0) | B | pass 1, update 8 | -0.01 | -0.01 | ~1e-17 | match (float precision) |
| TD(0) | A | pass 2, update 9 | -0.073 | -0.073 | ~1e-17 | match |
| TD(0) | B | pass 2, update 10 | 0.091 | 0.091 | 0 | match |
| TD(0) | A | pass 2, update 11 | -0.1657 | -0.1657 | ~1e-17 | match |
| TD(0) | A | pass 2, update 15 | -0.14003 | -0.14003 | ~1e-17 | match |
| TD(0) | B | pass 2, update 16 | -0.0181 | -0.0181 | ~1e-18 | match |
| Q-learning | (B, stick) | pass 1, update 2 | 0.1 | 0.1 | 0 | match |
| Q-learning | (A, hit) | pass 1, update 3 | -0.1 | -0.1 | 0 | match |
| Q-learning | (A, hit) | pass 1, update 7 | -0.08 | -0.08 | 0 | match |
| Q-learning | (B, stick) | pass 1, update 8 | -0.01 | -0.01 | ~1e-17 | match |
| Q-learning | (A, hit) | pass 2, update 9 | -0.072 | -0.072 | ~1e-17 | match |
| Q-learning | (B, stick) | pass 2, update 10 | 0.091 | 0.091 | 0 | match |
| Q-learning | (A, hit) | pass 2, update 11 | -0.1648 | -0.1648 | 0 | match |
| Q-learning | (A, hit) | pass 2, update 15 / final | -0.13922 | -0.13922 | 0 | match |
| Q-learning | (B, stick) | pass 2, update 16 / final | -0.0181 | -0.0181 | ~1e-18 | match |

Largest difference: 3.3e-05, only from writing -1/3 as -0.3333. The program keeps full precision.
Final greedy actions (paper and program agree): A stick (Q(stick) is an untried 0), B hit (Q(hit) is an untried 0), C/D/E ties.

## Part D — Simulated games

### Fixed-policy value estimates

Seeds 11, 22, 33; 10,000 games each with hit-below-20. The environment is seeded only at the first reset of each run.

- Game logs (seed, game, step, observation, action, reward, next observation, terminal flag; terminal shown as `END`): `outputs/fixed-policy/games_seed{11,22,33}.csv`.
- Values and visit counts after 100 / 1,000 / 10,000 games: `outputs/fixed-policy/values_seed*.csv`.
- Tables by player sum × dealer card, **separately for usable ace and no usable ace**, with visit counts: `outputs/fixed-policy/tables_seed{S}_n{N}.md`.
- Summary, convergence and method comparison at chosen states: [`outputs/fixed-policy/summary.md`](outputs/fixed-policy/summary.md).

Model-based evaluation converged every time (5–12 sweeps, tolerance 0.000001, never close to the 10,000 limit). There were **0 cut-offs**.

**Missing and unobserved entries.** States never visited have no estimate and are shown as `.` (not 0). With usable ace, sums below 12 can never happen. Under the fixed policy only one action is used in each state, so the other action is never observed: those pairs have no model entry and are not filled in from game rules. Every observed successor was itself played later in the same game, so no value depended on missing successor information (count 0 in the summary).

**How the methods compare** (mean absolute difference at 10,000 games):

| Seed | States visited ≥ 100 times: MB vs MC / MB vs TD | States visited < 10 times: MB vs MC / MB vs TD |
| --- | --- | --- |
| 11 | 0.019 / 0.114 | 0.312 / 0.320 |
| 22 | 0.024 / 0.107 | 0.280 / 0.283 |
| 33 | 0.016 / 0.096 | 0.288 / 0.240 |

- At **frequently visited** states model-based and Monte Carlo almost agree, because both average all the data with equal weight. Example (20, 10, no ace), seed 11: MB +0.416, MC +0.416, TD +0.439.
- **TD(0)** uses a fixed step 0.1, so it keeps moving with the most recent games and stays noisier (seed 22 at (20,10,0): TD +0.094 vs MC +0.417).
- At **rarely visited** states the methods disagree strongly. MC with 1 visit can only give +1, 0 or −1. The model-based estimate is more stable there, because it also uses what was learned about the successor states.
- With more games (100 → 1,000 → 10,000) more states get estimates (≈100 → 245 → 280 states) and the three methods move closer at common states.
- Most frequent states have negative value (average about −0.39): hitting until 20 busts often.

### Q-learning and baseline evaluation

Training: 50,000 games per seed, α 0.1, γ 1.0, ε 0.2 and then ε 0 (fresh tables). Evaluation: frozen greedy table, 10,000 new games, no exploration, no updates; the environment is restarted with the same evaluation seed for every policy.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | baseline hit<20 | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-learning, ε 0.2 | 1011 | 4204 | 4894 | 902 | 0 | -0.0690 |
| 11 | Q-learning, ε 0 | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | baseline hit<20 | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-learning, ε 0.2 | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | Q-learning, ε 0 | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | baseline hit<20 | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-learning, ε 0.2 | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | Q-learning, ε 0 | 1033 | 4227 | 4877 | 896 | 0 | -0.0650 |

No training or evaluation game reached the 100-action limit, so no games were excluded.

### Plots and learned policies

- Training curves (mean reward per 1,000 games, solid) with evaluation results (dashed) and the baseline (dotted): [`outputs/q-learning/training_curves.png`](outputs/q-learning/training_curves.png), data in `training_curves.csv`.
- Q-values and state-action visit counts: `outputs/q-learning/q_seed{S}_eps{E}.csv`.
- Greedy hit/stick tables, Q tables and visit tables, **separately for usable ace and no usable ace**: `outputs/q-learning/policy_seed{S}_eps{E}.md`.

### Explain your results

- **Model, values or action values.** Model-based learning learns a model (T and mean R) and then computes state values. Monte Carlo and TD(0) learn state values directly. Q-learning learns action values Q(s, a).
- **Prediction vs control.** The first three methods only evaluate the given policy (hit below 20); they never choose actions. Q-learning is control: it chooses actions and learns a better policy.
- **Terminal transitions.** At `END` there is no continuation: the TD target is just r and the Q target is just r (no max). Monte Carlo returns stop at the end of the game.
- **Usable ace.** With a usable ace a hit cannot bust (the ace becomes 1), so the learned policies hit more with a usable ace. Example, ε 0.2: at sum 18, seed 11 hits against 8 of 10 dealer cards with a usable ace, but against 0 of 10 without one. Without a usable ace the policy sticks from about 13–17 against a weak dealer (2–6) and from 18 always.
- **Exploration and coverage.** With ε 0.2 almost every state-action pair was tried (279–280 of 280 states have both actions). With ε 0, 16–21 states only ever tried one action. ε 0 still learned, because all Q-values start at 0 and most real rewards are negative: a tried action soon looks worse than the untried 0, so the greedy choice switches to the other action. This is accidental exploration, not evidence that the untried action is good. During training ε 0.2 shows lower reward (random moves cost points), but the frozen greedy policies are about equally good.
- **Variation across seeds.** Evaluation mean reward of the learned policies is between −0.064 and −0.080 for all six runs; the training curves are noisy (blocks of 1,000 games, α fixed at 0.1). Rarely visited states still have noisy Q-values, so some single cells in the policy tables look odd (e.g. a single "stick at 13").
- **Did Q-learning improve on the baseline?** Yes, in all 6 runs: about **+0.27 to +0.29** mean reward per game (≈ −0.07 vs −0.35). The baseline loses mostly because it keeps hitting at 12–19 and busts. Finite training gives no guarantee; here every seed improved, but the learned policies are still not perfect.
