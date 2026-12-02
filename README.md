<h1 align="center">Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors</h1>

<p align="center">
  Heng-Zhuang Li · Zhen Xu · Hao-Run Cai · Si-Yang Liu · Jun-Peng Jiang · Han-Jia Ye<br>
  Nanjing University
</p>

<!-- arXiv: -->

<table align="center">
  <caption><b>One held-out test episode from each of the seven environments</b></caption>
  <tr>
    <td align="center"><b>MiniGrid FourRooms</b><br><img src="figures/minigrid.gif" width="220" alt="The agent navigates around a wall to reach the green goal"><br>Goal reached in 5 steps</td>
    <td align="center"><b>Cleaner</b><br><img src="figures/cleaner.gif" width="220" alt="A cleaning robot moves through the grid"><br>52.6% of the floor cleaned</td>
    <td align="center"><b>Maze</b><br><img src="figures/maze.gif" width="220" alt="The green square follows the maze corridors to the red goal"><br>Goal reached in 21 steps</td>
  </tr>
  <tr>
    <td align="center"><b>Minesweeper</b><br><img src="figures/minesweeper.gif" width="220" alt="The agent uncovers numbered cells on a Minesweeper board"><br>9 of 32 safe cells revealed</td>
    <td align="center"><b>Tetris</b><br><img src="figures/tetris.gif" width="220" alt="Falling pieces fill and clear rows on the Tetris board"><br>7 lines cleared</td>
    <td align="center"><b>PacMan</b><br><img src="figures/pacman.gif" width="220" alt="PacMan collects pellets while moving through the maze"><br>74 pellets collected</td>
  </tr>
  <tr>
    <td colspan="3" align="center"><b>Donkey · Warren</b><br><img src="figures/donkey-warren.gif" width="384" alt="Front-camera view of the car driving a lap of the Warren circuit"><br>Lap completed in 191 steps</td>
  </tr>
</table>

## TL;DR

**Visual In-Context Monte Carlo (VIMC)** learns which action to take from a table of past experience. Each row pairs a visual observation and an action with the return that followed. **VIMC-Pro** chooses which rows to show the regressor when the history grows larger than its context window.

## Abstract

Can a general-purpose regressor learn to act from pixels while its weights stay frozen? VIMC encodes each observation with DINOv3 and asks TabPFN-3.5 to predict the return of each candidate action. Once an episode ends, its discounted rewards supply the labels for the next context. A first-in, first-out buffer makes this a simple baseline, but repeated views can displace useful examples. VIMC-Pro keeps a larger experience store, groups observations by visual similarity, action and decision time, and gives more context slots to groups whose predicted returns systematically differ from their observed returns.

<p align="center"><img src="figures/method.png" width="100%" alt="VIMC forms action queries from frozen visual features and labels executed actions with Monte Carlo returns. VIMC-Pro groups experience, allocates context slots and samples within each group."></p>
<p align="center"><em>VIMC scores candidate actions using its current context (left). VIMC-Pro uses predictions recorded during the rollout to curate the next context (right).</em></p>

## Main results

The paper reports the following held-out task metrics as mean ± sample standard deviation across eight training seeds. Higher is better in every row.

| Environment | Test metric | VIMC | VIMC-Pro |
| --- | --- | ---: | ---: |
| MiniGrid FourRooms | Success (%) | 48.44 ± 12.05 | **73.05 ± 10.95** |
| Cleaner | Floor cleaned (%) | 36.13 ± 1.66 | **37.26 ± 0.87** |
| Maze | Success (%) | 28.13 ± 6.02 | **28.91 ± 8.64** |
| Minesweeper | Safe cells revealed (%) | **15.66 ± 1.40** | 12.92 ± 1.17 |
| Tetris | Lines cleared | 0.73 ± 0.20 | **0.97 ± 0.18** |
| PacMan | Pellets collected (%) | **18.88 ± 1.85** | 9.66 ± 4.59 |
| Donkey Warren | Maximum track progress (%) | **87.12 ± 7.04** | 66.03 ± 15.32 |

## Setup

From the repository root, install the pinned Python environment.

```sh
uv venv --python 3.11.8 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
```

Obtain the pretrained weights from their providers and place them in the checkout before training.

| Model | Local path |
| --- | --- |
| DINOv3 ViT-S/16 | `assets/dinov3/model.safetensors` |
| TabPFN-3.5 regressor | `assets/tabpfn/tabpfn-v3.5-20260909.safetensors` |

The runner verifies the TabPFN checkpoint against SHA-256 `ece4d67eadfea42eb0e610df5189bea60cb7f31073d81e9c7a019b76eacf0be3`.

The checkout includes fixed train/test instances, native environment code, and Donkey expert demonstrations. On Linux x86-64, the runner launches the bundled Donkey simulator. On Apple Silicon, keep the checkout under your home directory and run the one-time setup with Homebrew installed.

```sh
./scripts/setup-macos-donkey.sh
```

## Starting an experiment

### Training

Start with a four-episode CPU smoke run. For a paper-budget experiment, choose an environment, method and training seed. The runner selects CUDA when available.

```sh
python -m vimc --env maze --method VIMC --profile smoke --device cpu
python -m vimc --env maze --method VIMC-Pro --profile paper --seed 0
```

Environment flags are `minigrid`, `cleaner`, `maze`, `minesweeper`, `tetris`, `pacman`, and `donkey`. The comparison methods are `ICR-RL`, `KNN-TD`, `ExtraTrees-MC`, `DQN`, `Rainbow`, `PPO`, and `TRPO`. Use `--seed all` for all eight training seeds. The paper budgets and method settings are in [configs/](configs/).

### Evaluation

Training ends with frozen-policy evaluation. The Maze command above writes its held-out metrics and per-episode records to `runs/paper/maze/VIMC-Pro/seed-0/evaluations/final_test.json`. Donkey writes its final paper-budget evaluation to `evaluations/1000.json` within the run directory. Repeat the same command to resume an interrupted run with matching source, assets, configuration and device. Resume only from trusted run directories because checkpoints contain Python pickles.

To exercise training and evaluation for all 63 environment–method pairs at smoke budget, run both commands below. The checker reads the results from your run.

```sh
python -m vimc --env all --method all --profile smoke --seed 0 --output runs
python scripts/check_smoke.py --output runs --seed 0
```

## Citation

If you find **VIMC** useful or relevant to your research, please kindly cite our paper:

```
@misc{li2026visualincontextreinforcementlearning,
      title={Visual In-Context Reinforcement Learning with General-Purpose Pretrained Regressors}, 
      author={Heng-Zhuang Li and Zhen Xu and Hao-Run Cai and Si-Yang Liu and Jun-Peng Jiang and Han-Jia Ye},
      year={2026},
      eprint={2612.01153},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.01153}, 
}
```

## Reference code and licenses

The original VIMC implementation uses the [MIT license](LICENSE). The bundled environments and separately obtained model weights retain their respective licenses.

- Environment licenses cover [MiniGrid](minigrid/LICENSE), [Jumanji](jumanji/LICENSE), and [Donkey simulator](assets/donkey/SDSANDBOX-LICENSE.txt).
- Model licenses cover [DINOv3](assets/dinov3/LICENSE.md) and [TabPFN-3.5](assets/tabpfn/LICENSE.txt).
