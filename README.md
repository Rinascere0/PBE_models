# PBE_models

The archived networks of the neural battle AI of [Pokemon_Battle_Env](https://github.com/Rinascere0/Pokemon_Battle_Env) (PBE): the checkpoints at which the imitation-learning line of its training plan arrived.  PBE mounts this repository as a submodule at `ai/models/` and offers the networks from there as computer opponents.

## What is here

12 networks of one architecture, PBE's structured policy (`ai/neural/model.py`).  The data-size curve of the training plan has 8 series, and every series was trained and evaluated with 5 seeds (0 to 4); this repository keeps seed 0 of each series and all five seeds of the default series `newx16`, the computer level `net` draws from.  Each file is the checkpoint of the last epoch of one training (epoch 34), byte for byte the file that was evaluated.  `models.json` names them and holds the SHA-256 of every file and the score of every model; nothing else is tracked.  Each checkpoint also carries what its training recorded (`meta`: the arguments, with the paths of the machine it ran on; the games and decisions it was trained on; the reading of every epoch).

## The series

A series is one training distribution at one data budget.  A budget of N× is N times the decisions of the 1× series of its family (about 1.18 million decisions on the 600 preset teams, 1.18 million on the wide pool).  A tenth of the games were held out while training; the decisions are what the collector recorded, and that count differs a little from seed to seed.

`newx1_s0` is one of the three networks step 3 trained on the wide pool at 1× (`newx1`, seeds 0 to 2): step 5 evaluated them as they were, and `trained_as` in `models.json` is the name they were trained under.

The figures of a series below are over its five seeds, whether its networks are here or only seed 0 of them.

| Series | Games | Decisions | Teams of the training games | Data | Agreement with the teacher | Both teams unseen (primary) | Both teams familiar | Only the opponent's team unseen | Only the network's own team unseen | New configurations | Preset teams (OU) | Against RandomPlayer | Against AlphaPlayer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `t600` | 12,771 | 1,175,665 to 1,180,831 | 600 preset teams, paired at random in every game | 1× | 72.0% | 39.78 [36.7, 43.3] | 42.2 | 40.7 | 39.3 | 35.8 | 36.6 | 98.0 | 88.0 |
| `t600x2` | 25,555 | 2,356,022 to 2,359,185 | 600 preset teams, paired at random in every game | 2× | 76.5% | 44.28 [41.3, 47.3] | 49.4 | 44.3 | 46.2 | 41.4 | 40.0 | 96.8 | 90.5 |
| `t600x4` | 51,304 | 4,705,524 to 4,720,402 | 600 preset teams, paired at random in every game | 4× | 80.0% | 46.25 [43.4, 49.2] | 50.0 | 47.5 | 48.6 | 42.5 | 43.6 | 97.4 | 90.3 |
| `t600x8` | 102,546 | 9,418,271 to 9,445,015 | 600 preset teams, paired at random in every game | 8× | 82.6% | 48.08 [45.0, 51.3] | 51.5 | 47.6 | 48.1 | 44.9 | 45.5 | 98.1 | 89.6 |
| `t600x16` | 204,700 | 18,835,462 to 18,864,594 | 600 preset teams, paired at random in every game | 16× | 84.3% | 48.12 [45.0, 51.3] | 50.5 | 47.9 | 50.2 | 43.4 | 47.1 | 97.5 | 91.1 |
| `newx1` | 12,710 | 1,173,236 to 1,180,908 | the wide pool: a new pair of teams in every game | 1× | 71.6% | 41.08 [38.0, 44.1] | 40.5 | 44.8 | 43.5 | — | 37.4 | 97.5 | 89.4 |
| `newx4` | 50,753 | 4,706,219 to 4,714,683 | the wide pool: a new pair of teams in every game | 4× | 79.7% | 46.59 [43.1, 49.9] | 47.4 | 52.9 | 46.9 | — | 45.4 | 97.7 | 90.0 |
| `newx16` | 203,247 | 18,834,959 to 18,865,623 | the wide pool: a new pair of teams in every game | 16× | 84.1% | 49.50 [45.9, 53.1] | 49.8 | 54.1 | 48.3 | — | 48.4 | 96.8 | 90.5 |

## The models

Every network that is here, with the score of its own on the primary block (100 games of its own: the figure moves a few points from seed to seed); the rest is in `models.json`.  The name is what PBE takes for the network; the file is what is here.

| Name | File | SHA-256 | Agreement with the teacher | Both teams unseen |
|---|---|---|---|---|
| `t600_s0` | `t600_structured_s0.ep34.pt` | `6c5207a200db842e…` | 72.1% | 38.35 |
| `t600x2_s0` | `t600x2_structured_s0.ep34.pt` | `b2c803644041ba73…` | 76.5% | 44.65 |
| `t600x4_s0` | `t600x4_structured_s0.ep34.pt` | `0dadfc6d728a26c1…` | 80.1% | 47.15 |
| `t600x8_s0` | `t600x8_structured_s0.ep34.pt` | `38aee0bb059eb8d3…` | 82.7% | 48.70 |
| `t600x16_s0` | `t600x16_structured_s0.ep34.pt` | `e7563893098daf7e…` | 84.4% | 46.55 |
| `newx1_s0` | `newx1_structured_s0.ep34.pt` | `7ebfdb1cc2fa5ca7…` | 72.4% | 42.70 |
| `newx4_s0` | `newx4_structured_s0.ep34.pt` | `604ef4d0693d549d…` | 79.9% | 47.45 |
| `newx16_s0` | `newx16_structured_s0.ep34.pt` | `190b5530b207e351…` | 84.2% | 49.00 |
| `newx16_s1` | `newx16_structured_s1.ep34.pt` | `b3d1f7bb51f77c0c…` | 84.0% | 48.40 |
| `newx16_s2` | `newx16_structured_s2.ep34.pt` | `b055ff4f42bb882a…` | 84.0% | 49.65 |
| `newx16_s3` | `newx16_structured_s3.ep34.pt` | `fba4c9011dd2a040…` | 83.9% | 47.90 |
| `newx16_s4` | `newx16_structured_s4.ep34.pt` | `6b505e2eb7172dd8…` | 84.5% | 52.55 |

## How to read the scores

- A score is the percentage of points the network took: a win is 1, a draw 0.5, a loss 0.  A pair is one pairing of two teams played with the seats swapped.
- In every block but the last two the opponent is the strategy AI (`SmartPlayer`), 8 samples a decision under a fixed time budget: the teacher the networks were trained to imitate.  So 50 is “as strong as its teacher”.
- The blocks say which teams the two sides held (the full wording is in `models.json`, `score.blocks`): the primary block has both teams new to the series; then both familiar, one side's new, a team of configurations the series never saw, the repository's preset teams; the last two are against `RandomPlayer` and `AlphaPlayer`.
- The interval is 95%, hierarchical paired bootstrap: seeds drawn first, then the pairs (2000 replicates).  The series' figure is the mean of its 5 seeds; a model's figure is its own.

## The milestones they mark

The plan's steps, read under what was written before each of them ran:

- **Step 3: the architecture.**  The structured policy was chosen over the earlier network: with the same data it scores far higher against the strategy AI on teams it has not seen.
- **Step 4: data, not capacity.**  On the 600 preset teams, doubling the decisions is +4.50 [+1.43, +7.49], four times +6.47 [+3.65, +9.16]; mixture-of-experts and a wider scorer brought nothing.  So the line went on adding data.
- **Step 5: the curve.**  On the 600 preset teams it is flat from 4× on: 8× against 4× +1.83 [-0.60, +4.21], 16× against 8× +0.04 [-2.80, +2.87].  On the wide pool it still rises: 4× against 1× +5.51 [+2.61, +8.49], 16× against 1× +8.42 [+4.94, +12.13], 16× against 4× +2.91 [-0.38, +6.12].  At one budget the two distributions are not apart (4× +0.34 [-2.43, +2.96]; 16× +1.38 [-1.90, +4.63]).
- **Where the line stands.**  The default series `newx16` scores 49.5 [45.9, 53.1] on the primary block: the interval holds 50, the network is not apart from its teacher on teams it has not seen.  On the held-out games it chooses the teacher's action in 84.1% of the decisions.  The method, every number and what was not done are in PBE's `docs/ai/DNN_AI.md`.

## Using a network

In a clone of PBE:

```bash
git submodule update --init ai/models        # or clone with --recursive
```

Then in PBE:

- The computer level `net` plays a network of the default series `newx16`, one of its seeds drawn for every game (as `genius` draws a character); `net-<name>` plays that one, e.g. `net-newx16_s3`: `Game(mode='1p', ai_level='net-newx16_s3')`, or `AI_LEVEL` in `main/game.py`.
- The level is on offer in the set-up dialog, on the desktop and on the page, when the archived networks are checked out.
- A seat of a recorded game: `net:<name>` (`ai.neural.record.build_seat`).
- `NetPlayer` takes a name wherever it takes the path of a checkpoint, the variable `POKE_RL_MODEL` included.  A path stays a path.

```python
from ai.neural.model import Net
from ai.neural.player import NetPlayer

player = NetPlayer.load('newx16_s3')                                   # by name
net, meta = Net.load('ai/models/newx16_structured_s3.ep34.pt')       # by path; meta holds the training's record
```

## What is not here

- The networks of the ablations of steps 3 and 4 (the earlier architecture, mixture-of-experts, the feature ablations) and the series trained on 75 preset teams: this repository keeps the series of the data-size curve.
- Seeds 1 to 4 of every series but the default: one network stands for a point of the curve, and the series' figures are over all five.  They are kept on the machine the line ran on, like everything else in this list.
- The earlier checkpoints of every training and the states a training resumes from: the line evaluates the last epoch only.
- The recorded games the networks were trained on, and the value networks of the plan's step 6.

## models.json

- `format`, `built`, `architecture`, `epoch`, `loader`: what the files are.
- `default`: the series the level `net` plays and the seeds it draws from.  `kept`: which seeds of which series are here.
- `score`: how a score is read, and every block's name, pairs, opponent and teams.
- `series[]`: a series' teams, data budget, step of the plan, its games (and those held out), the decisions every seed was trained on, its agreement with the teacher, the primary score with its interval, its mean on every block, and `models`, the names of its networks that are here.
- `models[]`: name, file, series, seed, epoch, the name the training gave it (`trained_as`), `sha256`, `bytes`, `parameters`, what it was trained on, its agreement with the teacher, and its own score on every block.
