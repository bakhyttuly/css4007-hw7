| Method | State / action | Sweep / pass / update | Paper | Program | Difference |
| --- | --- | --- | ---: | ---: | ---: |
| Model-based | A | V1 | -0.3333 | -0.333333 | -3.3e-05 |
| Model-based | B | V1 | 0 | 0.000000 | +0.0e+00 |
| Model-based | C | V1 | 0 | 0.000000 | +0.0e+00 |
| Model-based | D | V1 | 0 | 0.000000 | +0.0e+00 |
| Model-based | E | V1 | 0 | 0.000000 | +0.0e+00 |
| Model-based | A | V2 | -0.3333 | -0.333333 | -3.3e-05 |
| Model-based | B | V2 | 0 | 0.000000 | +0.0e+00 |
| Model-based | C | V2 | 0 | 0.000000 | +0.0e+00 |
| Model-based | D | V2 | 0 | 0.000000 | +0.0e+00 |
| Model-based | E | V2 | 0 | 0.000000 | +0.0e+00 |
| Monte Carlo | A | average | -0.3333 | -0.333333 | -3.3e-05 |
| Monte Carlo | B | average | 0 | 0.000000 | +0.0e+00 |
| Monte Carlo | C | average | 0 | 0.000000 | +0.0e+00 |
| Monte Carlo | D | average | 0 | 0.000000 | +0.0e+00 |
| Monte Carlo | E | average | 0 | 0.000000 | +0.0e+00 |
| TD(0) | A | pass 1, update 1 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | B | pass 1, update 2 | 0.1 | 0.100000 | +0.0e+00 |
| TD(0) | A | pass 1, update 3 | -0.1 | -0.100000 | +0.0e+00 |
| TD(0) | C | pass 1, update 4 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | D | pass 1, update 5 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | E | pass 1, update 6 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | A | pass 1, update 7 | -0.08 | -0.080000 | +0.0e+00 |
| TD(0) | B | pass 1, update 8 | -0.01 | -0.010000 | -8.7e-18 |
| TD(0) | A | pass 2, update 9 | -0.073 | -0.073000 | -1.4e-17 |
| TD(0) | B | pass 2, update 10 | 0.091 | 0.091000 | +0.0e+00 |
| TD(0) | A | pass 2, update 11 | -0.1657 | -0.165700 | -2.8e-17 |
| TD(0) | C | pass 2, update 12 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | D | pass 2, update 13 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | E | pass 2, update 14 | 0 | 0.000000 | +0.0e+00 |
| TD(0) | A | pass 2, update 15 | -0.14003 | -0.140030 | -2.8e-17 |
| TD(0) | B | pass 2, update 16 | -0.0181 | -0.018100 | -3.5e-18 |
| Q-learning | (A,hit) | pass 1, update 1 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (B,stick) | pass 1, update 2 | 0.1 | 0.100000 | +0.0e+00 |
| Q-learning | (A,hit) | pass 1, update 3 | -0.1 | -0.100000 | +0.0e+00 |
| Q-learning | (C,hit) | pass 1, update 4 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (D,hit) | pass 1, update 5 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (E,stick) | pass 1, update 6 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (A,hit) | pass 1, update 7 | -0.08 | -0.080000 | +0.0e+00 |
| Q-learning | (B,stick) | pass 1, update 8 | -0.01 | -0.010000 | -8.7e-18 |
| Q-learning | (A,hit) | pass 2, update 9 | -0.072 | -0.072000 | -1.4e-17 |
| Q-learning | (B,stick) | pass 2, update 10 | 0.091 | 0.091000 | +0.0e+00 |
| Q-learning | (A,hit) | pass 2, update 11 | -0.1648 | -0.164800 | +0.0e+00 |
| Q-learning | (C,hit) | pass 2, update 12 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (D,hit) | pass 2, update 13 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (E,stick) | pass 2, update 14 | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (A,hit) | pass 2, update 15 | -0.13922 | -0.139220 | +0.0e+00 |
| Q-learning | (B,stick) | pass 2, update 16 | -0.0181 | -0.018100 | -3.5e-18 |
| Q-learning | (A,hit) | final | -0.13922 | -0.139220 | +0.0e+00 |
| Q-learning | (A,stick) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (B,hit) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (B,stick) | final | -0.0181 | -0.018100 | -3.5e-18 |
| Q-learning | (C,hit) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (C,stick) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (D,hit) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (D,stick) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (E,hit) | final | 0 | 0.000000 | +0.0e+00 |
| Q-learning | (E,stick) | final | 0 | 0.000000 | +0.0e+00 |
