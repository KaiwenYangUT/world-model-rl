# T17 demo export verification

These are small manifests for locally generated videos, not new performance results. The
MP4s and raw records remain under `runs/`; no download location is configured yet.

- `gameplay_manifest.json`: 4 complete episodes, Dreamer and PPO seed 0 on the same worlds
  10042 and 10059. Actual MP4s are under `runs/demos/gameplay_500k/`.
- `imagination_manifest.json`: 3 Dreamer seed-0 windows, each with 16 observed pictures and
  16 open-loop predictions. Actual MP4s are under `runs/demos/imagination_500k/`.
  Predictions follow recorded actions. Each window initializes fresh model state; the observed
  half shows reconstructions, not future predictions. Future real pictures are withheld from
  the prediction path, verified by replacing them and checking identical model outputs.
- `validation.json`: 40 passing tests, full MP4 decode/frame-count verification, and an audit of
  all 1,910 transitions in the 8 PPO demo episodes. A separate harness evaluation produced the
  same episode summaries. Source checkpoint files are unchanged.

Source selection and rendering settings are in `configs/demo_gameplay.yaml` and
`configs/demo_imagination.yaml`. The eight-world PPO collection uses
`configs/collect_heldout_ppo_500k.yaml`; its small shared-harness tables and provenance are in
`results/demo_heldout_500k/ppo_cnn_500k/seed0/`. It is separate from the headline evaluation
protocol and from the 300-episode Dreamer dataset for T16.

See README **Demo videos** for dependencies and commands. Exporters refuse existing output
directories. No training, Git commits, pushes or branch changes were performed for these demos.
