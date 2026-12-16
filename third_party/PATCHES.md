# Third-party patches

Every local change to code under `third_party/` is listed here (CONTRIBUTING.md rule 3).

| Submodule | Pinned commit | Upstream |
|---|---|---|
| `third_party/dreamerv3` | `e01491fad6434b2245a3b8ca201dd7faedcc458c` (2026-10-03, "Pin Bazel 7 for the DMLab install script (#223)") | https://github.com/danijar/dreamerv3 |

## Patches
Apply after a fresh submodule checkout: `git -C third_party/dreamerv3 apply ../patches/dreamerv3-report-wm-horizon.patch`.

1. **`dreamerv3/agent.py`: open-loop world-model metrics in `Agent.report`** (2026-11-04, RQ3 / PLAN.md §8). File: `patches/dreamerv3-report-wm-horizon.patch`.
   - Adds `_wm_horizon_metrics()` (module level) and one call to it in `report()`.
   - On the full report batch (T = `report_length` = 32), it observes the first half with `dyn.observe` and imagines the second half with `dyn.imagine` using the recorded actions, as upstream's open-loop video does. It then compares `rew(feat, 2).pred()` with the reward and `con(feat, 2).prob(1)` with 1 − is_terminal.
   - Head semantics checked in `agent.py`: `imag_loss` consumes `rew(...).pred()` as rewards and `con(...).prob(1)` as continuation.
   - It emits scalars `wm/k{k:02d}/<sum or count>`: k = 0 is the posterior over the context, k = 1..16 is open loop; steps after a new episode starts are masked. They land in `metrics.jsonl` (prefix `report/`, or `eval/` for the eval buffer) during training, and `scripts/wm_eval.py` uses them post hoc.
   - It does not change training; it only adds outputs to `report()`. Not present in runs started before the patch (e.g. `main/dreamerv3/seed0`, whose metrics.jsonl has no `wm/` keys; `wm_eval.py` still works on its checkpoint).
   - Upstream note, not changed: `report()` does `mets.update(mets)`, so upstream's own report returns no loss scalars.

2. **`dreamerv3/agent.py` + `dreamerv3/configs.yaml`: real-experience actor branch (self-imitation) with a reward-model gate** (2026-12-16, extension study; design and results in `report/extension/extension_research_doc.md`; task T46, runs R39–R42, README P22/E11). Files: `patches/dreamerv3-sil-actor-branch-agent.patch`, `patches/dreamerv3-sil-actor-branch-configs.patch` (apply after patch 1).
   - New config keys: `agent.loss_scales.sil` (default 0.0 = off, upstream behaviour), `agent.sil_gate` (`none` | `reward_error`, default `none`), `agent.sil_event` (default 0.5).
   - In `Agent.loss`, after the replay-value (`repval`) branch: on the replay sequence, `losses['sil'] = -gate * mask * log pi(a_t|s_t) * max(R_t - V(s_t), 0) / retscale`, where `a_t` is the replayed action (`prevact[:, t+1]`), `R_t` the real lambda-return already computed by `repl_loss` (`reploss_out['ret']`), `V` the current critic (denormalised with `valnorm`), `retscale` the imagination return normaliser (`retnorm.stats()`). Features, advantages and the gate are stop-gradient; only the policy head receives this gradient.
   - `sil_gate=reward_error`: `gate` = mean over the batch's real reward events (|r| > `sil_event`) of `clip(|r_hat - r|, 0, 1)` from the reward head (1.0 if the batch has no event). `none`: gate = 1.
   - With `loss_scales.sil = 0` the branch is skipped and `losses['sil']` is zeros, so earlier configs train as before (one extra zero `loss/sil` metric).
   - Logs `train/sil/gate`, `train/sil/pos_frac` (share of replay steps with R > V), `train/sil/adv_mean`; configs using it add `train/sil/` to `logger.filter`.

## Behaviour overrides in our code (no third-party files edited)
- **crafter 1.8.3 (pip):** `rlproj/envs/crafter_task.py` subclasses `crafter.Env` as `_DeterministicCrafterEnv`. It overrides `_balance_object` to sort each chunk's objects by position before Crafter's `random.randint` picks one to despawn. Upstream iterates a `set` whose order follows memory addresses, so identical seeds and actions could diverge within one process (seen at steps 50–143 in T03). RNG draws are unchanged, so the distribution is the same. It also sets `_seed`/`_episode` before each reset to force the world seed.
- **crafter 1.8.3 (pip), world cache:** `_DeterministicCrafterEnv.reset` caches each freshly generated world per process, keyed by (world RNG seed, area). The cached copy is a deep copy of `world.__dict__` plus the player, which includes the shared `world.random`. Later resets restore a copy into the env's existing `World` object and repeat the non-generation lines of upstream `Env.reset`. Reset: ~490 ms → ~1 ms. Verified: trajectories identical to fresh generation (tests), and T04 episode CSVs byte-identical with and without the cache. **Re-check `reset()` if the crafter version changes.** Disable with `CrafterTask(cache_worlds=False)`.
