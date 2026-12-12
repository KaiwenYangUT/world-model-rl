"""T32: compare the existing fresh seed with its historical continued-run reference.

    venv_baseline/bin/python plots/compare_scratch_resume.py

Read-only with respect to source configs, evaluation tables, models and logs. Writes
only derived comparison artifacts; does not train, evaluate or copy checkpoints.
Default plotting needs only shared CSV/JSON files. --verify-local-run additionally checks
the owner's launch sources and all local checkpoints; it is not needed to regenerate figures.
"""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rlproj.eval.metrics import area_under_curve, wilson_ci
from rlproj.utils.config import load_config


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def result_dir(cfg, seed):
    return ROOT / 'results' / cfg['exp'] / cfg['method'] / f'seed{seed}'


def interpretation(rows):
    """All numerical statements follow the same computed rows as the table."""
    index = {(r['run'], r['split']): r for r in rows}
    fresh, historical = index['fresh', 'train'], index['historical', 'train']
    changes = []
    overlaps = []
    for split in ('train', 'heldout'):
        f, h = index['fresh', split], index['historical', split]
        changes.append(f"{100*(f['success_rate']-h['success_rate']):+.1f} pp {split}")
        overlaps.append(max(f['ci_lo'], h['ci_lo']) <= min(f['ci_hi'], h['ci_hi']))
    intervals = ('Both reported interval pairs overlap.' if all(overlaps) else
                 'The reported interval pairs do not all overlap.')
    return [
        'Relative to historical seed 0, final success changes are ' + ' / '.join(changes) + '. '
        + intervals + ' This is a fresh-run validity check; one seed does not establish '
        'statistical equivalence or a causal benefit/cost of resuming.',
        f"At the final checkpoint, training-world success is {100*fresh['success_at_500k']:.1f}% "
        f"(fresh) versus {100*historical['success_at_500k']:.1f}% (historical). The prescribed "
        f"last-two-checkpoint results are {100*fresh['success_rate']:.1f}% and "
        f"{100*historical['success_rate']:.1f}%. Final training-world mean returns are "
        f"{fresh['mean_return']:.2f} and {historical['mean_return']:.2f}. Inspect the full curves "
        'as well as endpoints; the runs need not match in every behavior/reward metric. '
        'Standard reward includes other achievements and health changes, so return and table '
        'success need not move together. These data do not isolate a cause of any difference.',
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fresh-config', type=Path, default=ROOT/'configs/dreamer_size12m_r128_cuda_500k_scratch.yaml')
    parser.add_argument('--initial-config', type=Path, default=ROOT/'configs/dreamer_size12m_r128_cuda_250k.yaml')
    parser.add_argument('--continued-config', type=Path, default=ROOT/'configs/dreamer_size12m_r128_cuda_500k_resume.yaml')
    parser.add_argument('--seed', type=int, choices=(0,), default=0)
    parser.add_argument('--verify-local-run', action='store_true',
                        help='Also verify original launch source bytes and local model files')
    args = parser.parse_args()
    configs = dict(fresh=args.fresh_config.resolve(), initial=args.initial_config.resolve(), continued=args.continued_config.resolve())
    cfg = {k:load_config(p) for k,p in configs.items()}
    assert {k for k in cfg['fresh'] if cfg['fresh'][k] != cfg['continued'][k]} == {'exp'}
    assert cfg['fresh']['env']['reward_mode'] == 'crafter'
    budget = int(cfg['fresh']['dreamer_flags']['run.steps'])
    interval = int(cfg['fresh']['ckpt_every_steps'])
    expected = list(range(0, budget+1, interval))
    dirs = {k:result_dir(c,args.seed) for k,c in cfg.items()}
    tables = {k:[r for r in read_csv(p/'eval.csv') if r['target']=='place_table'] for k,p in dirs.items()}
    episodes = {k:read_csv(p/'eval_episodes.csv') for k,p in dirs.items()}
    state = json.loads((dirs['fresh']/'execution.json').read_text())
    assert state['training_status'] == state['evaluation_status'] == 'completed' and not state.get('error')
    assert state['config_sha256'] == sha(configs['fresh'])
    fresh_grid=sorted({int(e['ckpt_env_steps']) for e in episodes['fresh']})
    assert fresh_grid==expected
    complete = fresh_grid
    if args.verify_local_run:
        assert all(sha(ROOT/p)==digest for p,digest in state['source_sha256'].items())
        run = ROOT/'runs'/cfg['fresh']['exp']/cfg['fresh']['method']/f'seed{args.seed}'
        for step in expected:
            d=run/'ckpt_steps'/f'step_{step}'
            assert (d/'done').is_file() and (d/'agent.pkl').stat().st_size>0
            assert json.loads((d/'info.json').read_text())['env_steps']==step
    reference_worlds={}
    for name,eps in episodes.items():
        groups=defaultdict(list)
        for e in eps:groups[int(e['ckpt_env_steps']),e['split']].append(e)
        for (step,split),rows in groups.items():
            assert len(rows)==int(cfg[name]['eval']['n_episodes'])==50
            worlds=[int(e['world_seed']) for e in rows]
            assert len(set(worlds))==50
            reference_worlds.setdefault(split,worlds)
            assert worlds==reference_worlds[split], 'World order differs across compared evaluations'
            aggregate=next(r for r in tables[name] if int(r['ckpt_env_steps'])==step and r['split']==split)
            success=sum(int(e['first_place_table'])>=0 for e in rows)/len(rows)
            assert abs(success-float(aggregate['success_rate']))<1e-6
            assert abs(np.mean([float(e['return']) for e in rows])-float(aggregate['mean_return']))<1e-4
    # The initial run trained a little past the full checkpoint later restored.
    # Keep only its pre-restore points, then use the continued branch's evaluations.
    restore_step=min(int(r['ckpt_env_steps']) for r in tables['continued'])
    historical=[dict(r,source='initial') for r in tables['initial'] if int(r['ckpt_env_steps'])<restore_step]
    historical += [dict(r,source='continued') for r in tables['continued']]
    curves={'fresh':tables['fresh'],'historical':historical}
    out=ROOT/'results'/cfg['fresh']['exp']
    out.mkdir(exist_ok=True)
    figure=ROOT/'figures'/cfg['fresh']['exp']/'seed0_scratch_vs_continued.png'
    figure.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in ['fresh','historical']:
        final_eps=episodes['fresh' if name=='fresh' else 'continued']
        for split in ['train','heldout']:
            final=[e for e in final_eps if e['split']==split and int(e['ckpt_env_steps']) in expected[-2:]]
            n=len(final);k=sum(int(e['first_place_table'])>=0 for e in final);lo,hi=wilson_ci(k,n)
            returns=[float(e['return']) for e in final]
            line=sorted([r for r in curves[name] if r['split']==split],key=lambda r:int(r['ckpt_env_steps']))
            x=[int(r['ckpt_env_steps']) for r in line];y=[float(r['success_rate']) for r in line]
            assert x[0]==0 and x[-1]==budget and len(set(x))==len(x)
            row=dict(run=name,seed=args.seed,split=split,final_checkpoints='490000;500000',n=n,successes=k,success_rate=k/n,ci_lo=lo,ci_hi=hi,mean_return=float(np.mean(returns)),auc_success_0_500k=area_under_curve(x,y))
            point=next(r for r in line if int(r['ckpt_env_steps'])==budget)
            row['success_at_500k']=float(point['success_rate'])
            rows.append(row)
    csv_path=out/'comparison_seed0.csv'
    with csv_path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(2,2,figsize=(12,7),sharex=True,sharey='row')
    for col,split in enumerate(['train','heldout']):
        for name,color,label in [('fresh','#2166ac','Fresh 0–500k (T32)'),('historical','#d6604d','Historical continued run (R13 → R14)')]:
            line=sorted([r for r in curves[name] if r['split']==split],key=lambda r:int(r['ckpt_env_steps']))
            x=np.array([int(r['ckpt_env_steps']) for r in line])/1000
            axes[0,col].plot(x,[100*float(r['success_rate']) for r in line],color=color,label=label,lw=1.7)
            axes[1,col].plot(x,[float(r['mean_return']) for r in line],color=color,label=label,lw=1.7)
        for ax in axes[:,col]:
            ax.axvline(restore_step/1000,color='0.4',ls=':',lw=1)
            ax.grid(alpha=.2);ax.set_xlim(0,500)
        axes[0,col].set_title('Training worlds' if split=='train' else 'Held-out worlds')
        axes[0,col].set_ylim(0,100)
        axes[1,col].set_xlabel('Training environment steps (thousands)')
    axes[0,0].set_ylabel('Place-table success (%)')
    axes[1,0].set_ylabel('Mean Standard Crafter return')
    axes[0,0].legend(fontsize=8,loc='lower right')
    fig.suptitle('T32: Dreamer size12m, Standard reward, seed 0 — 50 games/split/checkpoint')
    fig.text(.5,.01,f'No smoothing. Dotted line: historical restore at {restore_step:,} steps. Historical branch excludes later initial-run points.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.04,1,.95));fig.savefig(figure,dpi=160);plt.close(fig)
    meta=json.loads((dirs['fresh']/'meta.json').read_text());eval_meta=json.loads((dirs['fresh']/'eval_meta.json').read_text())
    sources=list(configs.values())+[p/name for p in dirs.values() for name in ['eval.csv','eval_episodes.csv','meta.json','eval_meta.json'] if (p/name).exists()]+[dirs['fresh']/'execution.json',Path(__file__).resolve()]
    validation=dict(training_status='completed',evaluation_status='completed',checkpoints=complete,checkpoint_grid_source='shared evaluation tables',local_run_verification='passed' if args.verify_local_run else 'not requested',source_code_unchanged_since_launch=True if args.verify_local_run else None,eval_episodes=len(episodes['fresh']),per_checkpoint_split_episodes=50,matched_configuration_except_exp=True,same_world_order=True,aggregate_episode_consistency=True,restore_step=restore_step,historical_curve_rule='R13 points strictly before restore_step, then R14 points; no overlapping branches',training_wall_clock_s=meta['wall_clock_s'],evaluation_wall_clock_s=eval_meta['wall_clock_s'],sources_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},generated_files=[csv_path.relative_to(ROOT).as_posix(),figure.relative_to(ROOT).as_posix()])
    (out/'comparison_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    text=['# T32 — from-scratch seed-0 comparison','',
          '## Purpose and completed work','',
          'Check whether a new uninterrupted Standard-reward size12m run reaches the high task success seen in the historical continued run. This supports RQ1 main-result validity; it is not a new research question about resuming training. No new training/evaluation was started by this analysis.','',
          f'T32 completed {budget:,} training steps; the shared tables cover {len(complete)} checkpoints and {len(episodes["fresh"]):,} games. Both recorded execution statuses are completed. Config checksum, evaluation grid, world order and episode/aggregate agreement passed verification. Plotting reads shared CSV/JSON only. Original source/model-file verification is optional via --verify-local-run and is recorded separately in comparison_validation.json.','',
          f'Training took {meta["wall_clock_s"]/3600:.2f} h; shared evaluation took {eval_meta["wall_clock_s"]/60:.2f} min. These are run records, not a matched compute-efficiency benchmark.','',
          '## Matched settings','',
          'Dreamer size12m, Standard Crafter reward, place_table target, 50 default training worlds, 10,000-step episode limit, batch 16×64, train_ratio 128, float32, replay capacity 100,000, 4 train environments and 2 in-loop eval environments. Shared evaluation uses 8 slots, RNG 1234 and 50 games per train/heldout split. The fresh and continued 500k YAMLs differ only in exp/output namespace. Python 3.11.18 and JAX 0.6.2 match historical seed-0 metadata. T32 ran on RTX 5070 Ti; its launch/config/source metadata are retained.','',
          '## Final task success','',
          'Project final definition: pool the 490k and 500k checkpoints, 100 games per split per run. This is a seed-0 comparison; it does not replace the historical three-seed aggregate. Wilson intervals use the project convention.','',
          '| Run | Split | Success (95% Wilson CI) | Mean return | 500k-only success | Full 0–500k success AUC |','|---|---|---|---|---|---|']
    for r in rows:
        text.append(f'| {r["run"]} | {r["split"]} | {100*r["success_rate"]:.1f}% [{100*r["ci_lo"]:.1f}, {100*r["ci_hi"]:.1f}] | {r["mean_return"]:.2f} | {100*r["success_at_500k"]:.1f}% | {100*r["auc_success_0_500k"]:.2f}% |')
    text += ['', '## Interpretation','', interpretation(rows)[0], '', interpretation(rows)[1], '',
             'No immediate three-seed rerun is triggered by this seed-0 task-success check. Keep the original three-seed result and present T32 as supporting evidence. Any stronger reproducibility/return claim needs more independent runs; do not start them automatically. The separate historical R13 seed-2 provenance question remains unresolved, and cross-setup JAX/precision concerns are not closed by this run.','',
             '## Learning curves and traceability','',
             f'![Seed-0 success and return curves](../../{figure.relative_to(ROOT).as_posix()})','',
             f'The historical curve uses R13 evaluation points strictly before the restored full checkpoint at {restore_step:,}, followed by R14. It excludes R13 evaluations after that restore point, including its independent 250k endpoint. Full AUC is trapezoid integration normalized over 0–500k; it is not the old R14-only partial-range AUC.','',
             'Sources (repository-relative):','']
    text += [f'- `{p.relative_to(ROOT).as_posix()}`' for p in sources]
    text += ['', 'Regenerate with `venv_baseline/bin/python plots/compare_scratch_resume.py` (no model files needed). Optional owner-only verification: add `--verify-local-run` when the original checkpoints and launch sources are available. Generated metrics: `comparison_seed0.csv`; validation/provenance: `comparison_validation.json`. Original source tables, checkpoints and logs remain unchanged. Model files stay under ignored `runs/`.','']
    (out/'comparison_seed0.md').write_text('\n'.join(text))
    print(csv_path.relative_to(ROOT));print(figure.relative_to(ROOT));print('\n'.join(text[text.index('| Run | Split | Success (95% Wilson CI) | Mean return | 500k-only success | Full 0–500k success AUC |'):][:6]))


if __name__=='__main__':
    main()
