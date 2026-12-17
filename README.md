# PBE_models

The archived networks of the neural battle AI of [Pokemon_Battle_Env](https://github.com/Rinascere0/Pokemon_Battle_Env) (PBE): the checkpoints at which the imitation-learning line of its training plan arrived.  PBE mounts this repository as a submodule at `ai/models/` and offers the networks from there as computer opponents.

## What is here

22 networks of one architecture, PBE's structured policy (`ai/neural/model.py`).  Two kinds of series are here.

- **The data-size curve** (steps 3 to 5 of the plan): 8 series, each trained and evaluated with 5 seeds (0 to 4).  This repository keeps seed 0 of each series and all five seeds of `newx16`.  Each of these files is the checkpoint of the last epoch of one training (epoch 34), byte for byte the file that was evaluated.
- **Step 6**: `distill`, the five policies that began as the five `newx16` networks and were taught the decisions of a search player (three epochs on a mixed file); and `value`, five networks kept early in a training like `newx16`'s for the value their value head gives, which the search player reads its leaves with.

`models.json` names them and holds the SHA-256 of every file and what was read of every model -- its scores, or for `value` the error of its value head; nothing else is tracked.  Each checkpoint also carries what its training recorded (`meta`: the arguments, with the paths of the machine it ran on; the games and decisions it was trained on; the reading of every epoch).

## The series of the curve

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

## The two series of step 6

A search player (PBE's `SearchPlayer`, `ai/neural/search.py`) is not a third kind of network: it is two of these read together, a policy that proposes and a value network that judges.

| Series | What it is | Games it was trained on | Weights kept | Both teams unseen | Against Genius |
|---|---|---|---|---|---|
| `distill` | the five `newx16` networks, taught next the decisions of the search player: three epochs on 100,000 new games of that player against the strategy AI and the first 100,000 games of `newx16` | 200,000 (20,000 held out) | after epoch 3 | 52.73 [49.13, 56.12] | 48.13 [44.89, 51.45] |
| `value` | five networks trained like `newx16` and kept where their value head was best on held-out games; never played as opponents | 203,247 (20,325 held out) | after tenth 5 to 7 of the first epoch | — | — |

For comparison, the policy `distill` began as (`newx16`, epoch 34) on the same 500 pairs: 49.50 [45.91, 53.07] against the strategy AI, 44.94 [41.74, 48.17] against Genius.

**The reading of the distillation.**  The line was written before any of its evaluation games were played: distilled minus the policy it began from, against the strategy AI, +3.00 or more with the interval off zero; not clearly behind the search player (the interval's lower end above -1.00); not wholly below zero against Genius.

Distilled minus the policy it began as, against the strategy AI: **+3.23 [+0.08, +6.33]**; distilled minus the search player itself: **-14.69 [-19.01, -10.35]**; against Genius, distilled minus the policy it began as: **+3.19 [+0.65, +5.48]**.  The line is **not met**; the series is kept as the record of the step.

On the new games held out of the training file the distilled policies were asked what they would do wherever the search player had looked (a turn decision with a move to choose).  They choose what it chose in 25.0% of the decisions where the search overruled the first choice of its own policy (`newx16_s0`, the one that proposed the candidates), and in 91.0% of those where it kept it.

**The value networks.**  On held-out games the value head's answer has a squared error of 0.569 against how the game ended; a network that always answers 0 has 0.944.  The five were kept after tenth 5 to 7 of the first epoch, where this was lowest, and all five are reliable under the line written before they were read.

## The models

Every network of the curve that is here, with the score of its own on the primary block (100 games of its own: the figure moves a few points from seed to seed); the rest is in `models.json`.  The name is what PBE takes for the network; the file is what is here.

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

The ten of step 6 (the five of B′ have their own section below).  The five distilled policies (each score is the network's own over the 500 pairs):

| Name | File | SHA-256 | Began from | Both teams unseen | Against Genius | With the labels | With the search player: where it overruled / where it kept |
|---|---|---|---|---|---|---|---|
| `distill_s0` | `distill_structured_s0.ep3.pt` | `ae4c0bc485997736…` | `newx16_s0` | 52.90 | 49.30 | 81.2% | 23.2% / 93.6% |
| `distill_s1` | `distill_structured_s1.ep3.pt` | `1448bbb608bd35c4…` | `newx16_s1` | 51.25 | 47.10 | 80.6% | 24.8% / 90.3% |
| `distill_s2` | `distill_structured_s2.ep3.pt` | `ee46ad0be8af4e12…` | `newx16_s2` | 50.20 | 48.65 | 80.9% | 26.6% / 90.2% |
| `distill_s3` | `distill_structured_s3.ep3.pt` | `6d9ba4a5a6aee8c5…` | `newx16_s3` | 55.75 | 49.10 | 80.6% | 25.9% / 90.3% |
| `distill_s4` | `distill_structured_s4.ep3.pt` | `468f67f6423abbed…` | `newx16_s4` | 53.55 | 46.50 | 81.0% | 24.6% / 90.4% |

“With the labels” is on the games held out of the training file: the action the search player took (the new games) or the strategy AI took (the old ones).

The five value networks:

| Name | File | SHA-256 | Kept | Value error [95%] | Always answering 0 | Slope [95%] | Right | Its policy with the teacher |
|---|---|---|---|---|---|---|---|---|
| `value_s0` | `value_structured_s0.ep1.pt` | `266597d6f474e445…` | after tenth 6 of epoch 1 | 0.573 [0.559, 0.588] | 0.944 | 0.948 [0.933, 0.962] | 77.6% | 78.5% |
| `value_s1` | `value_structured_s1.ep1.pt` | `24751d24dc1661ec…` | after tenth 6 of epoch 1 | 0.551 [0.538, 0.564] | 0.942 | 0.975 [0.960, 0.988] | 78.6% | 78.4% |
| `value_s2` | `value_structured_s2.ep1.pt` | `2e8a8f726c1a522a…` | after tenth 7 of epoch 1 | 0.568 [0.554, 0.581] | 0.944 | 0.930 [0.915, 0.947] | 78.1% | 78.9% |
| `value_s3` | `value_structured_s3.ep1.pt` | `13946ca52cbde8ee…` | after tenth 5 of epoch 1 | 0.577 [0.563, 0.591] | 0.951 | 0.983 [0.968, 0.998] | 77.5% | 77.6% |
| `value_s4` | `value_structured_s4.ep1.pt` | `367c5fde485bd92d…` | after tenth 7 of epoch 1 | 0.573 [0.560, 0.588] | 0.941 | 0.972 [0.958, 0.987] | 77.5% | 78.9% |

## How to read the scores

- A score is the percentage of points the network took: a win is 1, a draw 0.5, a loss 0.  A pair is one pairing of two teams played with the seats swapped.
- In every block of the curve but the last two the opponent is the strategy AI (`SmartPlayer`), 8 samples a decision under a fixed time budget: the teacher the networks were trained to imitate.  So 50 is “as strong as its teacher”.
- The blocks say which teams the two sides held (the full wording is in `models.json`, `score.blocks`): the primary block has both teams new to the series; then both familiar, one side's new, a team of configurations the series never saw, the repository's preset teams; the last two are against `RandomPlayer` and `AlphaPlayer`.
- “Against Genius” is the reading AI (`GeniusPlayer`): the five characters of the level `genius` take turns by pair, on the pairs of the primary block.  Only `distill` was played there, and the `newx16` it began as.
- The interval is 95%, hierarchical paired bootstrap: seeds drawn first, then the pairs (2000 replicates).  The series' figure is the mean of its 5 seeds; a model's figure is its own.
- The value error is the squared error of the value head's answer (from -1 to 1) against how the game ended for that seat (+1 a win, -1 a loss), on held-out games; the next column is the same figure for a network that always answers 0.  The slope is that of the outcome on the answer (1.0 is calibrated), and “right” the share of games whose winner it called.

## The milestones they mark

The plan's steps, read under what was written before each of them ran:

- **Step 3: the architecture.**  The structured policy was chosen over the earlier network: with the same data it scores far higher against the strategy AI on teams it has not seen.
- **Step 4: data, not capacity.**  On the 600 preset teams, doubling the decisions is +4.50 [+1.43, +7.49], four times +6.47 [+3.65, +9.16]; mixture-of-experts and a wider scorer brought nothing.  So the line went on adding data.
- **Step 5: the curve.**  On the 600 preset teams it is flat from 4× on: 8× against 4× +1.83 [-0.60, +4.21], 16× against 8× +0.04 [-2.80, +2.87].  On the wide pool it still rises: 4× against 1× +5.51 [+2.61, +8.49], 16× against 1× +8.42 [+4.94, +12.13], 16× against 4× +2.91 [-0.38, +6.12].  At one budget the two distributions are not apart (4× +0.34 [-2.43, +2.96]; 16× +1.38 [-1.90, +4.63]).
- **Step 6a: a value network of its own.**  Trained to the end, the value head does not generalise (it has learnt its training games); stopped early in the first epoch it does.  The five `value` networks were kept after tenth 5 to 7 of the first epoch, where the error on held-out games was lowest: 0.569 on average against 0.944 for a network that always answers 0.
- **Step 6b: search.**  With the policy proposing its own candidates, the turn replayed in the strategy AI's hypothetical world and the leaves read by `value`, a search player scores 67.42 [64.13, 70.70] against the strategy AI on the pairs of the primary block: +17.92 [+14.81, +21.20] above the bare policy; with the strategy AI's own valuation at the leaves, +8.75 [+5.83, +11.85] above.
- **Step 6c: distillation.**  Taught the search player's decisions for three epochs, the policies score 52.73 [49.13, 56.12]: +3.23 [+0.08, +6.33] above the `newx16` they began as, -14.69 [-19.01, -10.35] against the search player itself.  Against `GeniusPlayer` they are +3.19 [+0.65, +5.48] above the bare policy; the search player is +12.51 [+9.13, +15.74].
- **Where the line stands.**  The default series was `newx16` through 2026-12-17 (its rule tied it to 6c's own three lines, which b2 does not meet: b2 minus the search player is -13.15).  On 2026-12-18 the user ruled the archive's best bare policy is what the level `net` plays: **the default series is `b2` now**, the strongest bare policy confirmed on this line (its own confirmation: +3.34 [+0.40, +6.23] over B0 against the strategy AI; the deployment tiers ride it).  `newx16` stays as the record of step 5, and the distilled series as the record of 6c.

## Using a network

In a clone of PBE:

```bash
git submodule update --init ai/models        # or clone with --recursive
```

Then in PBE:

- The computer level `net` plays a network of the default series (`b2` since 2026-12-18), one of its seeds drawn for every game (as `genius` draws a character); `net-<name>` plays that one, e.g. `net-newx16_s3`: `Game(mode='1p', ai_level='net-newx16_s3')`, or `AI_LEVEL` in `session/game.py`.
- Two more computer levels play the line's confirmed search tiers when the archive is checked out: `search` (the deployment default k4s2_b2) and `qsearch` (the selective 2-ply q2ply), each drawing one `b2_s<k>` + the `value_s<k>` of the same seed for every game (`session/game.py`'s `search_player`).
- The level is on offer in the set-up dialog, on the desktop and on the page, when the archived networks are checked out.
- A seat of a recorded game: `net:<name>` (`ai.neural.record.build_seat`).
- `NetPlayer` takes a name wherever it takes the path of a checkpoint, the variable `POKE_RL_MODEL` included.  A path stays a path.
- The search player takes two of them by name: the seat `search:newx16_s0+value_s0` is the policy `newx16_s0` with the value network `value_s0` (`ai.neural.record`, `ai.neural.collect`); with the arena, `POKE_RL_MODEL=newx16_s0 POKE_RL_VALUE=value_s0 python ai/arena.py --a ai.neural.search:SearchPlayer --b SmartPlayer --games 10`.

```python
from ai.neural.model import Net
from ai.neural.player import NetPlayer

player = NetPlayer.load('newx16_s3')                                   # by name
net, meta = Net.load('ai/models/newx16_structured_s3.ep34.pt')       # by path; meta holds the training's record
```

## What is not here

- The networks of the ablations of steps 3 and 4 (the earlier architecture, mixture-of-experts, the feature ablations) and the series trained on 75 preset teams: this repository keeps the series of the data-size curve.
- Seeds 1 to 4 of every series of the curve but the default one: one network stands for a point of the curve, and the series' figures are over all five.  They are kept on the machine the line ran on, like everything else in this list.
- The earlier checkpoints of every training, the states a training resumes from, and the weights after the first two epochs of the distillation (looked at only): the line reads the last epoch.
- The recorded games the networks were trained on.

## models.json

- `format` (2), `built`, `architecture`, `epoch`, `loader`: what the files are.  `epoch` is the curve's (34); the series of step 6 say their own.
- `default`: the series the level `net` plays and the seeds it draws from, and `why` it is that one.  `kept`: which seeds of which series are here.
- `score`: how a score is read, and every block's name, pairs, opponent and teams -- the curve's eight and `genius`.
- `series[]`: a series' teams, data budget, step of the plan, its games (and those held out), the decisions every seed was trained on, its agreement with the teacher, the primary score with its interval, its mean on every block, and `models`, the names of its networks that are here.  The two of step 6 add `role` (`policy` or `value`), `stage`, `epoch`; `distill` says `began_from`, its agreement with the labels and with the search player, and `reading` (the line, whether it was met, the differences with their intervals); `value` says `kept` and `value` (the error, the slope, the games).
- `models[]`: name, file, series, seed, epoch, the name the training gave it (`trained_as`), `sha256`, `bytes`, `parameters`, what it was trained on, its agreement with the teacher, and its own score on every block.  Those of step 6 add `role`; a distilled one `began_from`, `agreement_with_the_labels`, `agreement_with_the_search_player`; a value one `value`.
## The series of B′

With this series the archive holds 27 networks in all.

The recipe the round of B′ confirmed (the plan ``20261212_step6_summary/NEXT_TRAINING_PLAN.md``, section ``B``; the agreements in PLAN.md of the step, “6E 与 B′”): the data, the split, the order, the optimizer, the learning rate and the updates of `%s`, but the policy action loss weighs the confirmed overruled labels -- the decisions where the search player overruled the first choice of its own policy and the stored features cannot even in principle tell the two apart -- at four times the weight (a weighted mean; the other losses and every measure untouched).  The screening nominated it; B1, the search-seat-only labels, did not pass.

| Series | The change | Games | Weights kept | Against the strategy AI (the confirmation schedule) | Against Genius (the confirmation schedule) |
|---|---|---|---|---|---|
| `b2` | the confirmed overruled labels of the policy loss ×4 (6.9% of the decisions) | 200,000 (20,000 held out) | after epoch 3 | 55.23 [51.83, 58.56] | 49.19 [46.00, 52.10] |

**The screening** (the development pairs, five seeds × 1,000 games per opponent): b2 minus B0 against the strategy AI **+3.64 [+0.40, +6.67]**, against Genius +2.51 [+0.10, +4.99] -- the line is met and b2 was nominated (B1, the search-seat-only labels, was not: +1.26 [-0.53, +3.18]).

**The confirmation** (the frozen independent schedule, sha256 99ab5ddf0bee460b…, 500 pairs, 1,000 teams new to the line, seeds 20261299/20261300; B2, B0, the bare policy and the search player on the same games): b2 minus B0 against the strategy AI **+3.34 [+0.40, +6.23]** (the line: at least +2.0 with the lower bound above 0 -- met), against Genius **+1.65 [-0.90, +4.09]** (the line: not negative with the lower bound above -3.0 -- met).  **B2 is confirmed.**

For scale: on the same confirmation games the bare policy `newx16` scores 49.84 [46.24, 53.38] against the strategy AI and the search player 68.38 [65.02, 71.57]; b2 minus the search player is -13.15 [-17.06, -9.34] -- the original three lines of 6c are not met, and the default series stayed `newx16` at the time (it is `b2` since 2026-12-18: see "Where the line stands").

On the new games held out of the training file b2 chooses what the search player chose in 39.1% of the decisions where it overruled the first choice of its own policy (the same reading of `distill`: 25.0%) and in 86.0% of those where it kept it (91.0%).

The five networks of b2 (the screening and confirmation scores are the network's own seed over the 500 pairs):

| Name | File | SHA-256 | Began from | With the labels | Overruled / kept | Screening (strategy AI / Genius) | Confirmation (strategy AI / Genius) |
|---|---|---|---|---|---|---|---|
| `b2_s0` | `b2_structured_s0.ep3.pt` | `c3d5edf1fcd5b30b…` | `newx16_s0` | 78.8% | 38.7% / 87.5% | 58.30 / 50.60 | 54.25 / 48.95 |
| `b2_s1` | `b2_structured_s1.ep3.pt` | `aa2ede737139df45…` | `newx16_s1` | 78.4% | 38.7% / 85.5% | 54.05 / 50.55 | 55.40 / 49.55 |
| `b2_s2` | `b2_structured_s2.ep3.pt` | `a30ceb9fe25b754d…` | `newx16_s2` | 78.6% | 40.1% / 85.5% | 56.30 / 51.05 | 53.05 / 48.20 |
| `b2_s3` | `b2_structured_s3.ep3.pt` | `c1f27dbae91e66e9…` | `newx16_s3` | 78.5% | 39.5% / 85.8% | 55.50 / 51.30 | 56.55 / 49.15 |
| `b2_s4` | `b2_structured_s4.ep3.pt` | `badc7dd5368376d3…` | `newx16_s4` | 78.7% | 38.6% / 85.8% | 57.70 / 49.70 | 56.90 / 50.10 |

“With the labels” is on the games held out of the training file (the weighted training's own validation); “overruled / kept” is the diagnostic agreement on the same held-out new games, where the search player overruled the first choice of its own policy and where it kept it.

