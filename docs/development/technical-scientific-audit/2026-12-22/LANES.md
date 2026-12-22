# UpstreamDrift Audit Lanes and Shared Files

Which issues can run in parallel, and which must wait for each other. Read the
[implementation plan](IMPLEMENTATION_PLAN.md) first; it holds the agent protocol, gates and owner decisions. Each ID is the start
of a file name in [issues/](issues/). Letters in brackets are the estimated size: S under 100 changed lines, M 100–400, L more.

## Shared Files

These files are touched by 4 or more issues. Give each file one owner at a time and merge the issues in the order
shown. Two agents editing the same file in parallel will conflict.

| File                                                                                 | Issues in Suggested Order                                        |
| ------------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| `.github/workflows/ci-standard.yml`                                                  | `UD-P-03`, `UD-P-04`, `UD-D-09`, `UD-F-13`, `UD-P-05`, `UD-R-19` |
| `src/shared/python/biomechanics/hill_muscle.py`                                      | `UD-E-05`, `UD-E-06`, `UD-E-12`, `UD-E-17`, `UD-K-16`            |
| `src/shared/python/humanoid_character_builder/core/anthropometry.py`                 | `UD-K-01`, `UD-K-02`, `UD-L-03`, `UD-K-06`, `UD-L-14`            |
| `pyproject.toml`                                                                     | `UD-P-05`, `UD-R-10`, `UD-R-11`, `UD-G-12`                       |
| `rust_core/upstream-muscle/src/hill.rs`                                              | `UD-E-06`, `UD-E-12`, `UD-E-17`, `UD-K-16`                       |
| `src/api/server.py`                                                                  | `UD-P-01`, `UD-P-02`, `UD-P-06`, `UD-P-08`                       |
| `src/config/kinetic_match.json`                                                      | `UD-G-01`, `UD-G-06`, `UD-G-04`, `UD-G-09`                       |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/_id_solver_mixin.py` | `UD-C-10`, `UD-C-15`, `UD-C-16`, `UD-C-21`                       |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/biomechanics.py`     | `UD-C-02`, `UD-C-08`, `UD-C-09`, `UD-Q-02`                       |
| `src/engines/physics_engines/mujoco/python/mujoco_humanoid_golf/physics_engine.py`   | `UD-C-02`, `UD-C-17`, `UD-C-23`, `UD-C-24`                       |
| `src/engines/physics_engines/pinocchio/python/pinocchio_physics_engine.py`           | `UD-D-03`, `UD-D-06`, `UD-D-13`, `UD-D-15`                       |
| `src/engines/simscape/adapter.py`                                                    | `UD-F-03`, `UD-F-05`, `UD-F-06`, `UD-F-07`                       |
| `src/shared/python/injury/spinal_load_analysis.py`                                   | `UD-K-05`, `UD-K-09`, `UD-K-12`, `UD-K-15`                       |
| `src/shared/python/motion_matching/kinetic_match.py`                                 | `UD-G-01`, `UD-G-05`, `UD-G-04`, `UD-G-10`                       |
| `src/shared/python/motion_matching/loaders/c3d_body.py`                              | `UD-H-01`, `UD-H-05`, `UD-H-08`, `UD-H-16`                       |
| `src/shared/python/motion_pipeline/matching/inverse_dyn_pinocchio.py`                | `UD-B-09`, `UD-I-21`, `UD-O-06`, `UD-G-12`                       |
| `src/shared/python/perturbation/perturbation_base.py`                                | `UD-J-02`, `UD-J-03`, `UD-J-10`, `UD-J-11`                       |
| `src/shared/python/physics/ball_enhanced_simulator.py`                               | `UD-A-01`, `UD-A-03`, `UD-A-10`, `UD-R-13`                       |

## Waves and Lanes

Lanes in the same wave share no file that needs fixing, except the shared files above, so they can run in parallel. Within
a lane, work from left to right: later issues touch the same files as earlier ones or depend on them. The number of
agents at work is limited by the repository's cap on open pull requests, not by the number of lanes.

### Wave 1

| Lane | Issues in Order                               | Needs First | Assignee                   |
| ---- | --------------------------------------------- | ----------- | -------------------------- |
| 1.01 | `UD-C-08` (M) → `UD-C-09` (M) → `UD-Q-02` (M) | –           | Low-level agent            |
| 1.02 | `UD-F-02` (L) → `UD-F-08` (M) → `UD-F-01` (S) | –           | Owner decision, then agent |
| 1.03 | `UD-G-01` (S) → `UD-G-05` (M) → `UD-G-06` (M) | –           | Low-level agent            |
| 1.04 | `UD-B-01` (M) → `UD-B-02` (S)                 | –           | Low-level agent            |
| 1.05 | `UD-G-03` (S) → `UD-H-02` (S)                 | –           | Low-level agent            |
| 1.06 | `UD-I-01` (L) → `UD-I-09` (M)                 | –           | Senior agent               |
| 1.07 | `UD-K-01` (M) → `UD-K-02` (M)                 | –           | Low-level agent            |
| 1.08 | `UD-L-02` (M) → `UD-L-03` (M)                 | –           | Low-level agent            |
| 1.09 | `UD-L-05` (M) → `UD-L-06` (L)                 | –           | Senior agent               |
| 1.10 | `UD-N-01` (S) → `UD-N-04` (S)                 | –           | Senior agent               |
| 1.11 | `UD-P-01` (S) → `UD-P-03` (M)                 | –           | Low-level agent            |
| 1.12 | `UD-A-02` (S)                                 | –           | Low-level agent            |
| 1.13 | `UD-C-01` (S)                                 | –           | Low-level agent            |
| 1.14 | `UD-C-02` (S)                                 | –           | Low-level agent            |
| 1.15 | `UD-C-03` (M)                                 | –           | Low-level agent            |
| 1.16 | `UD-C-07` (S)                                 | –           | Low-level agent            |
| 1.17 | `UD-D-01` (S)                                 | –           | Low-level agent            |
| 1.18 | `UD-E-01` (S)                                 | –           | Low-level agent            |
| 1.19 | `UD-F-03` (M)                                 | –           | Low-level agent            |
| 1.20 | `UD-H-01` (M)                                 | –           | Low-level agent            |
| 1.21 | `UD-H-03` (M)                                 | –           | Low-level agent            |
| 1.22 | `UD-I-02` (M)                                 | –           | Low-level agent            |
| 1.23 | `UD-I-04` (M)                                 | –           | Senior agent               |
| 1.24 | `UD-J-04` (M)                                 | –           | Low-level agent            |
| 1.25 | `UD-L-07` (M)                                 | –           | Low-level agent            |
| 1.26 | `UD-M-01` (M)                                 | –           | Low-level agent            |
| 1.27 | `UD-P-04` (L)                                 | –           | Senior agent               |
| 1.28 | `UD-R-01` (S)                                 | –           | Low-level agent            |

### Wave 2

| Lane | Issues in Order                                                                                                                                                               | Needs First                     | Assignee                   |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | -------------------------- |
| 2.01 | `UD-B-06` (S) → `UD-D-02` (S) → `UD-D-03` (M) → `UD-D-04` (S) → `UD-D-05` (M) → `UD-D-08` (L) → `UD-D-09` (M) → `UD-G-02` (S) → `UD-G-07` (L) → `UD-N-03` (M) → `UD-N-05` (S) | `UD-D-01`, `UD-G-03`, `UD-N-01` | Owner decision, then agent |
| 2.02 | `UD-A-01` (M) → `UD-A-03` (S) → `UD-A-06` (S) → `UD-A-10` (M) → `UD-C-18` (S) → `UD-J-01` (M) → `UD-R-09` (S) → `UD-R-13` (M)                                                 | –                               | Low-level agent            |
| 2.03 | `UD-B-11` (S) → `UD-B-12` (S) → `UD-O-02` (M) → `UD-O-01` (M) → `UD-O-07` (L) → `UD-O-17` (L) → `UD-O-20` (M) → `UD-R-16` (S)                                                 | –                               | Senior agent               |
| 2.04 | `UD-E-10` (M) → `UD-J-02` (M) → `UD-J-10` (M) → `UD-J-03` (M) → `UD-J-11` (M)                                                                                                 | –                               | Low-level agent            |
| 2.05 | `UD-L-04` (S) → `UD-L-08` (M) → `UD-L-14` (M) → `UD-L-13` (S) → `UD-L-01` (M)                                                                                                 | –                               | Low-level agent            |
| 2.06 | `UD-O-03` (M) → `UD-O-04` (M) → `UD-O-05` (S) → `UD-O-10` (M) → `UD-O-21` (M)                                                                                                 | –                               | Low-level agent            |
| 2.07 | `UD-I-03` (S) → `UD-I-05` (S) → `UD-I-16` (S) → `UD-I-17` (M)                                                                                                                 | –                               | Low-level agent            |
| 2.08 | `UD-K-03` (S) → `UD-K-04` (M) → `UD-K-05` (M) → `UD-K-09` (M)                                                                                                                 | –                               | Low-level agent            |
| 2.09 | `UD-B-03` (S) → `UD-B-04` (S) → `UD-B-10` (M)                                                                                                                                 | `UD-B-01`                       | Senior agent               |
| 2.10 | `UD-C-05` (M) → `UD-C-16` (S) → `UD-C-22` (S)                                                                                                                                 | `UD-C-01`                       | Low-level agent            |
| 2.11 | `UD-E-05` (S) → `UD-E-06` (M) → `UD-E-07` (M)                                                                                                                                 | –                               | Low-level agent            |
| 2.12 | `UD-F-05` (M) → `UD-F-10` (S) → `UD-F-11` (M)                                                                                                                                 | –                               | Low-level agent            |
| 2.13 | `UD-F-09` (S) → `UD-F-13` (M) → `UD-F-04` (M)                                                                                                                                 | –                               | Senior agent               |
| 2.14 | `UD-H-04` (M) → `UD-H-08` (S) → `UD-H-10` (M)                                                                                                                                 | –                               | Low-level agent            |
| 2.15 | `UD-L-09` (S) → `UD-L-10` (S) → `UD-L-11` (S)                                                                                                                                 | `UD-L-07`                       | Low-level agent            |
| 2.16 | `UD-M-03` (M) → `UD-M-04` (M) → `UD-M-05` (M)                                                                                                                                 | `UD-M-01`                       | Low-level agent            |
| 2.17 | `UD-P-06` (S) → `UD-P-12` (S) → `UD-P-09` (M)                                                                                                                                 | –                               | Low-level agent            |
| 2.18 | `UD-Q-03` (M) → `UD-Q-01` (M) → `UD-Q-10` (S)                                                                                                                                 | –                               | Low-level agent            |
| 2.19 | `UD-R-10` (S) → `UD-R-11` (M) → `UD-R-15` (S)                                                                                                                                 | –                               | Low-level agent            |
| 2.20 | `UD-A-05` (S) → `UD-A-08` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.21 | `UD-A-12` (S) → `UD-Q-09` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.22 | `UD-B-07` (S) → `UD-B-14` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.23 | `UD-C-04` (S) → `UD-C-11` (M)                                                                                                                                                 | –                               | Low-level agent            |
| 2.24 | `UD-C-14` (M) → `UD-C-20` (M)                                                                                                                                                 | `UD-C-01`                       | Low-level agent            |
| 2.25 | `UD-E-02` (M) → `UD-E-03` (S)                                                                                                                                                 | `UD-E-01`                       | Low-level agent            |
| 2.26 | `UD-E-04` (S) → `UD-E-11` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.27 | `UD-I-06` (M) → `UD-I-12` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.28 | `UD-I-11` (S) → `UD-I-13` (M)                                                                                                                                                 | `UD-I-01`                       | Low-level agent            |
| 2.29 | `UD-I-14` (S) → `UD-I-15` (M)                                                                                                                                                 | –                               | Low-level agent            |
| 2.30 | `UD-J-08` (M) → `UD-J-09` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.31 | `UD-K-10` (M) → `UD-K-11` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.32 | `UD-N-08` (M) → `UD-N-09` (M)                                                                                                                                                 | –                               | Low-level agent            |
| 2.33 | `UD-O-08` (S) → `UD-O-12` (M)                                                                                                                                                 | –                               | Low-level agent            |
| 2.34 | `UD-O-11` (M) → `UD-O-09` (M)                                                                                                                                                 | –                               | Low-level agent            |
| 2.35 | `UD-O-13` (M) → `UD-O-14` (S)                                                                                                                                                 | –                               | Low-level agent            |
| 2.36 | `UD-P-02` (M) → `UD-P-08` (S)                                                                                                                                                 | `UD-P-01`                       | Low-level agent            |
| 2.37 | `UD-Q-05` (S) → `UD-Q-07` (S)                                                                                                                                                 | –                               | Low-level agent            |

Single-issue lanes, each independent of the others in this wave:

- UD-A: `UD-A-04` (S), `UD-A-07` (S), `UD-A-09` (S, senior), `UD-A-11` (M)
- UD-B: `UD-B-05` (S), `UD-B-08` (S), `UD-B-09` (M), `UD-B-13` (S)
- UD-C: `UD-C-06` (S, senior), `UD-C-10` (S), `UD-C-12` (S), `UD-C-13` (M), `UD-C-15` (S), `UD-C-17` (S), `UD-C-19` (M), `UD-C-21` (M), `UD-C-23` (S)
- UD-D: `UD-D-06` (S), `UD-D-07` (M)
- UD-E: `UD-E-08` (S), `UD-E-09` (S)
- UD-F: `UD-F-06` (M), `UD-F-07` (S), `UD-F-12` (M)
- UD-G: `UD-G-04` (M), `UD-G-08` (S), `UD-G-09` (S), `UD-G-10` (S), `UD-G-15` (M)
- UD-H: `UD-H-05` (S), `UD-H-06` (S), `UD-H-07` (S), `UD-H-09` (S), `UD-H-11` (S), `UD-H-12` (S), `UD-H-13` (M)
- UD-I: `UD-I-07` (S), `UD-I-08` (M, senior), `UD-I-10` (M), `UD-I-18` (S), `UD-I-19` (S), `UD-I-20` (M), `UD-I-21` (M)
- UD-J: `UD-J-05` (S), `UD-J-06` (S), `UD-J-07` (M)
- UD-K: `UD-K-06` (M), `UD-K-07` (S), `UD-K-08` (S)
- UD-L: `UD-L-12` (S), `UD-L-15` (S), `UD-L-16` (M), `UD-L-17` (S), `UD-L-18` (S), `UD-L-19` (S)
- UD-M: `UD-M-02` (S), `UD-M-07` (S), `UD-M-08` (S)
- UD-N: `UD-N-02` (S, senior), `UD-N-06` (S), `UD-N-07` (S), `UD-N-10` (S), `UD-N-11` (S), `UD-N-12` (S)
- UD-O: `UD-O-06` (M, senior), `UD-O-15` (S), `UD-O-16` (M), `UD-O-18` (M), `UD-O-19` (S)
- UD-P: `UD-P-05` (S), `UD-P-07` (M)
- UD-Q: `UD-Q-04` (M), `UD-Q-06` (S), `UD-Q-08` (S)
- UD-R: `UD-R-02` (M), `UD-R-06` (M), `UD-R-08` (S), `UD-R-12` (M), `UD-R-17` (S), `UD-R-18` (L, senior), `UD-R-19` (M)

### Wave 3

| Lane | Issues in Order                               | Needs First | Assignee        |
| ---- | --------------------------------------------- | ----------- | --------------- |
| 3.01 | `UD-H-14` (S) → `UD-H-16` (S) → `UD-H-17` (S) | –           | Low-level agent |
| 3.02 | `UD-A-15` (S) → `UD-R-24` (S)                 | –           | Low-level agent |
| 3.03 | `UD-D-10` (S) → `UD-D-11` (S)                 | –           | Low-level agent |
| 3.04 | `UD-E-17` (S) → `UD-K-16` (S)                 | –           | Low-level agent |
| 3.05 | `UD-M-10` (S) → `UD-M-11` (S)                 | –           | Low-level agent |

Single-issue lanes, each independent of the others in this wave:

- UD-A: `UD-A-13` (S), `UD-A-14` (S)
- UD-C: `UD-C-24` (S)
- UD-D: `UD-D-12` (S), `UD-D-13` (S, senior), `UD-D-14` (S), `UD-D-15` (S), `UD-D-16` (S)
- UD-E: `UD-E-12` (S), `UD-E-13` (S), `UD-E-14` (S), `UD-E-15` (S), `UD-E-16` (S)
- UD-F: `UD-F-14` (S), `UD-F-15` (S)
- UD-G: `UD-G-11` (S), `UD-G-12` (S), `UD-G-13` (S), `UD-G-14` (S)
- UD-H: `UD-H-15` (S)
- UD-J: `UD-J-12` (S), `UD-J-13` (S)
- UD-K: `UD-K-12` (S), `UD-K-13` (S), `UD-K-14` (S), `UD-K-15` (S), `UD-K-17` (S), `UD-K-18` (S)
- UD-L: `UD-L-20` (S), `UD-L-21` (S)
- UD-M: `UD-M-06` (S), `UD-M-09` (S), `UD-M-12` (S)
- UD-N: `UD-N-13` (S)
- UD-O: `UD-O-22` (S), `UD-O-23` (S)
- UD-P: `UD-P-10` (S), `UD-P-11` (M), `UD-P-13` (S)
- UD-Q: `UD-Q-11` (S), `UD-Q-12` (S)
- UD-R: `UD-R-23` (S), `UD-R-25` (S), `UD-R-28` (S, senior), `UD-R-29` (S), `UD-R-30` (S), `UD-R-39` (S)
