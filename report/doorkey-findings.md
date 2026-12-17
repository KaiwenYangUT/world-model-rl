# MiniGrid DoorKey findings

DreamerV3 `size12m` learned DoorKey in all three training seeds. On held-out layouts, goal success reached **71/72 (98.6%) at 50k action steps** and **67/72 (93.1%) at 100k**. The largest change was in the steps after key pickup. At initialization, the policy picked up the key in 69/72 episodes, unlocked the door in 12/72 and reached the goal in 0/72. [Per-seed evaluation records](https://github.com/KaiwenYangUT/world-model-rl/tree/dd3bda3eb9208991655a4b4affa1a51bb3ba13bb/results/doorkey_overnight/dreamerv3_size12m)

## Protocol

The task was MiniGrid DoorKey 6×6 with partial 64×64 RGB observations, native sparse reward and a fixed split of 24 training and 12 held-out layouts. DreamerV3 trained for 100k action steps per seed at replay ratio 128. The shared harness sampled the policy every 10k steps, including at initialization. It scored 24 episodes per split per seed, playing each held-out layout twice. The 72 episodes at each checkpoint pool three independent training seeds and reuse the same layouts. [Training configuration](https://github.com/KaiwenYangUT/world-model-rl/blob/c89777c26068fd81cca23e8c2f5e52a9edccde3a/configs/doorkey_overnight.yaml)

## Learning curve and seed variation

Each aggregate cell is a count out of 72. The rightmost column reports individual held-out goal counts out of 24 in seed order 0, 1, 2.

| Action steps | Training goal | Held-out key pickup | Held-out door unlock | Held-out goal | Held-out goal by seed |
|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 69 | 12 | 0 | 0 / 0 / 0 |
| 10k | 4 | 68 | 7 | 0 | 0 / 0 / 0 |
| 20k | 6 | 67 | 8 | 1 | 0 / 1 / 0 |
| 30k | 21 | 62 | 30 | 18 | 5 / 13 / 0 |
| 40k | 47 | 69 | 52 | 49 | 23 / 24 / 2 |
| 50k | 68 | 72 | 72 | 71 | 24 / 24 / 23 |
| 60k | 72 | 69 | 69 | 69 | 24 / 22 / 23 |
| 70k | 72 | 65 | 65 | 65 | 24 / 22 / 19 |
| 80k | 72 | 66 | 66 | 66 | 23 / 22 / 21 |
| 90k | 72 | 71 | 71 | 71 | 24 / 23 / 24 |
| 100k | 72 | 67 | 67 | 67 | 23 / 22 / 22 |

- **Learning onset varied across seeds.** At 40k, two seeds reached the goal in 23/24 and 24/24 held-out episodes. The third reached it in 2/24 and rose to 23/24 at 50k. The pooled curve first passed 50% at 40k and stayed above 90% at every measured checkpoint from 50k through 100k.
- **Most of the success-rate improvement followed key pickup.** The initialization policy often picked up the key within the episode limit, but door unlock was uncommon and no held-out episode reached the goal. At 50k, all 72 held-out episodes unlocked the door and 71 finished. From 60k through 100k, all 338 held-out episodes that picked up the key also unlocked the door and reached the goal.
- **Milestones also happened sooner.** Among held-out episodes that picked up the key, the median first pickup fell from 80 in-episode steps at initialization to 6 at 50k and 4 at 100k. Among successful episodes, the median time to the goal fell from 18 steps at 50k to 15 at 100k. These medians use only episodes that reached the corresponding milestone.
- **The late curve fluctuated.** Held-out goal success ranged from 90.3% to 98.6% after 50k. At 100k, the observed train–held-out gap was 6.9 percentage points. The three final held-out seed scores were 95.8%, 91.7% and 91.7%.

## What the report can claim

This is evidence that DreamerV3 learned a second partially observed task with a sparse reward under the tested settings. The shared results at `dd3bda3` contain the Dreamer runs. Commit `8b0fcab` added the uniform-random reference and the PPO, PPO-LSTM and residual PPO runs (R35–R37); the README [DoorKey comparison](../README.md#doorkey-results) scores all methods at matched checkpoints. No DoorKey run of Dreamer `size1m` exists. Step 0 is the untrained Dreamer policy.

Use one DoorKey learning-curve panel in the main text, with the Crafter map-count sweep as supporting material. The most informative DoorKey panel shows key pickup, door unlock and goal success at matched checkpoints. State the three-seed design and describe the fixed held-out layouts in the caption.

**Suggested report text**

> On MiniGrid DoorKey-6×6, DreamerV3 `size12m` learned a second partially observed, sparse-reward task. Across three training seeds, held-out goal success rose from 0/72 at initialization to 71/72 at 50,000 action steps and ended at 67/72 at 100,000 steps. The agent already picked up the key in 69/72 episodes at initialization, but unlocked the door in only 12/72. At 50,000 steps it unlocked the door in all 72 held-out episodes. The largest improvement came in completing the steps after key pickup.

## Figure bank

[Preview all four figures](doorkey-figures/preview.png) · [Report captions](doorkey-figures/captions.md)

| Figure | Report use |
|---|---|
| [A. Milestone completion](doorkey-figures/01-heldout-milestones.pdf) | Main figure showing key pickup, door unlock, and goal success by training step. |
| [B. Goal success by seed](doorkey-figures/02-goal-success-by-seed.pdf) | Appendix figure showing variation in when each seed learned the task. |
| [C. Furthest stage reached](doorkey-figures/03-furthest-stage-reached.pdf) | Compact alternative to A showing where episodes stalled. |
| [D. Goal completion by action](doorkey-figures/04-goal-completion-by-action.pdf) | Shows completion speed within an episode alongside eventual success. |

## What the push added

Haozhe's [commit `dd3bda3`](https://github.com/KaiwenYangUT/world-model-rl/commit/dd3bda3eb9208991655a4b4affa1a51bb3ba13bb) added all 33 checkpoint evaluations, training and evaluation episode CSVs, and run metadata for the three seeds. It updated the README and plan and added a Colab notebook that pins the training commit, saves checkpoints and evaluation outputs to Drive during the run, and supports recovering saved checkpoints after a disconnect. The newest advertised shared remote tip was `dd3bda3` at this audit, and the changes since the queue launch concern DoorKey. [Colab notebook](https://github.com/KaiwenYangUT/world-model-rl/blob/dd3bda3eb9208991655a4b4affa1a51bb3ba13bb/notebooks/train_doorkey_colab.ipynb)

The audit recounted 1,584 evaluation episodes and matched the episode-derived percentages to all 198 summary rows. All three seeds used the same evaluation-layout order. Recorded Colab L4 training took 81.2–81.4 minutes per seed, with 104–141 seconds for shared evaluation. These durations describe the DoorKey runs on that hardware. [Run metadata](https://github.com/KaiwenYangUT/world-model-rl/tree/dd3bda3eb9208991655a4b4affa1a51bb3ba13bb/results/doorkey_overnight/dreamerv3_size12m)
