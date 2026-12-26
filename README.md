# MNDDPG

Robust Multi-Agent Reinforcement Learning for Target Pursuit of Multiple Autonomous Surface Vehicle Systems

The implementation for the revised experiments is in [revised/](revised/). The three Python files at the repository root retain the original implementation. Use the commands below from the repository root.

## Quick start

Use Python 3.13 in a fresh environment. The training setup used PyTorch 2.8.0 with CUDA 12.9. Install a CUDA-enabled build for training. The configuration check and CPU tests can run without a GPU.

~~~sh
python -m pip install -r revised/requirements.txt
python revised/main.py settings
python -m unittest discover -s revised/tests
~~~

## Simulations

~~~sh
python revised/main.py run
python revised/main.py check
python revised/main.py replay
~~~

The first run trains the full set of policies on CUDA. This is a substantial workload. Repeating the command verifies unchanged results. Changing the training configuration triggers a new run and replaces the previous output after verification. Keep separate copies of any results you want to retain. Use *report* instead of *run* to rebuild the tables and figures from a completed run. Set MNDDPG_USETEX=1 with a working LaTeX installation to use the paper's TeX typography. The default uses Matplotlib mathtext.

[config.json](revised/config.json) defines the shared protocol and each algorithm's settings. MNDDPG, MADDPG, M3DDPG, MAPPO, MATD3, MASAC and HAPPO use 4, 6 and 8 ASVs with 2, 3 and 4 targets. Each run uses 100 episodes of 30 steps. The 20 training seeds, 100 training layouts and 40 evaluation layouts are shared across methods. The training and evaluation layouts are disjoint.

| Output under output/chapter4/ | Contents |
| --- | --- |
| tables/table1.csv and tables/table2.csv | Settings and five metrics for each fleet size |
| tables/by_seed.csv and tables/return_tests.csv | Paired training-seed summaries and two-sided exact sign tests with Holm correction |
| tables/individual.csv and tables/joint.csv | Individual and combined four-ASV ablations |
| figures/ | Learning curves, example trajectories and ablations (Figures 9–18) |
| data/ | Locally generated scores and final actors |

The initial evaluation is episode 0. Summary metrics use episodes 1–100. Lower-tail return averages the eight lowest returns among the 40 layouts. Pairwise win rate assigns half credit to ties. Attainment thresholds are fixed per fleet size in the configuration. For each trajectory plot, the code selects the episode-100 trial minimizing the largest final distance from any target to its nearest ASV. All trials enter the aggregate statistics.

## Additional evaluations

Run these after the main simulation.

~~~sh
python revised/main.py smoothness
python revised/main.py sensitivity
~~~

Smoothness uses the final actors on CPU and measures changes between consecutive displacement commands. Sensitivity reconstructs the six-ASV checkpoints on CUDA because only the final actors are stored. The script checks the final weights and the nominal scores before reporting the sweep. For each method the same policies are evaluated at 41 target displacement scales (0.080–0.120) and 21 sensing radii (10–30% of nominal). Only one factor changes at a time. Observation masks and centroid guidance use the test radius. Scoring retains the nominal radius. CSV files are written to output/additional/.

See [hardware-in-the-loop experiments](revised/hil/README.md) for the ESP32-P4 code, UE5 interface and paired trial protocol. Training generates the model weights locally. This repository contains code, configuration and instructions only.
