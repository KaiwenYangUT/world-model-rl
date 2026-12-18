# Learning Sparse-Reward Tasks with DreamerV3

An ECE1508 project on worktable placement in Crafter and goal completion in
MiniGrid DoorKey. We compare DreamerV3 with DQN, PPO, and PPO-LSTM and test
reliability-gated self-imitation (RG-SI), an actor update that learns from
positive-advantage actions in real replay.

**[Read the report (PDF)](report/final-report.pdf)** ·
[Report reproduction notebook](notebooks/reproduce_final_report.ipynb) · [Results](#results) ·
[Reproduce the figures](#reproduce-the-figures)

## Results

### Crafter

Under standard rewards, PPO learns earlier. After 500k environment steps,
DreamerV3-12M and PPO reach **77.0%** and **75.0%** held-out worktable success,
with overlapping intervals. Under target-only rewards, DreamerV3-12M reaches
50% success for two consecutive checkpoints at a median of **50k steps**
across seeds and PPO at **90k**. PPO finishes higher (**94.7%** vs. **87.0%**). The target-only setting
also ends episodes at the first worktable. [Crafter results](results/ablation_sparse_sb3_cuda_500k/sparse_research_summary.md)

<a id="rgsi-results"></a>
<a id="p22"></a>

### Reliability-gated self-imitation

On standard Crafter, RG-SI raises DreamerV3-12M early success from **9.3% to
24.0%** over 20k–100k steps and DreamerV3-1M late success from **1.7% to 28.7%**
over 240k–250k. Fixed-weight self-imitation reaches **23.9%** early for 12M.
[Per-seed results](results/analysis/extension/per_seed_table.md) ·
[Method and ablations](report/rgsi/extension_research_doc_brief_en.md)

<a id="doorkey-results"></a>

### MiniGrid DoorKey

At 100k actions, DreamerV3-12M reaches **67/72** held-out goals, residual PPO
**14/72**, PPO **5/72**, and PPO-LSTM **2/72**. The models share an action
budget and run on different GPUs. [Learning curves](report/doorkey-figures/05-method-comparison.pdf) ·
[Per-seed results](results/analysis/doorkey_summary.csv)

<a id="p2"></a>
<a id="p3"></a>
<a id="resource-shift"></a>

**Supporting experiments.** At roughly three hours per seed on one RTX 3070,
PPO reaches **94.7%** held-out worktable success and DreamerV3 **75.3%**.
The report also covers [training-world count](results/analysis/setup_b/t39b_worlds.csv),
[paired tree relocation](results/analysis/setup_b/t45_resource_shift.csv), and
[the replay-value ablation](results/analysis/setup_b/t35a_summary.csv).
[Matched-time results](results/analysis/setup_b/t40_summary.csv)

## Reproduce the figures

Run the [report notebook](notebooks/reproduce_final_report.ipynb) to rebuild
all six report figures and seven tables on CPU.

Run from the repository root with Python 3.11. The scripts use committed
[per-seed evaluations](results/) and run on CPU.

**Demo.** [The Crafter comparison script](plots/compare_sparse_500k.py) reads
[episode-level evaluation data](results/ablation_sparse_size12m_cuda_500k/dreamerv3_size12m_r128/seed0/eval_episodes.csv)
and produces the [learning curves](figures/sparse_500k_learning_curves.png) and
[comparison table](results/ablation_sparse_sb3_cuda_500k/comparison_summary.csv).

```bash
python3.11 -m venv .venv-sb3
.venv-sb3/bin/python -m pip install -r requirements.txt
repro_dir=$(mktemp -d)
cp -R results plots rlproj "$repro_dir/"
mkdir "$repro_dir/figures"
.venv-sb3/bin/python "$repro_dir/plots/compare_sparse_500k.py"
.venv-sb3/bin/python "$repro_dir/plots/plot_setup_b_followup.py" --out "$repro_dir"
.venv-sb3/bin/python "$repro_dir/plots/ext_final_figures.py"
printf 'Outputs: %s\n' "$repro_dir"
```

<a id="experiment-map"></a>
<a id="run-inventory-and-experiment-map"></a>
<a id="problem-log"></a>
<a id="model-scope-start-broad-then-trim"></a>
<a id="plan-and-work-split"></a>

See the [report](report/final-report.pdf) for the evaluation protocol,
diagnostics, and limitations. For training, see the [experiment configs](configs/),
[Colab notebooks](notebooks/), [DreamerV3 patches](third_party/PATCHES.md), and
[run inventory and instructions](https://github.com/KaiwenYangUT/world-model-rl/blob/4776e26ce819fe2fd0cfb33fd5c260392a4c80a0/README.md#run-inventory-and-experiment-map).
DreamerV3 uses a separate Python environment with its
[CPU](requirements-dreamer.lock) or [NVIDIA](requirements-dreamer-nvidia.lock) lock file.
