"""Per-10k-step share of training episodes that collected wood / placed a table (extension, T44).

Run from the repository root; reads local runs/ episode logs (not committed):
    venv_baseline/bin/python scripts/ext_train_episode_signal.py
"""
import json,glob,sys,collections
runs={'12m R13 s0':'runs/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed0',
'12m R24 s0':'runs/standard_size12m_scratch_cuda_500k/dreamerv3_size12m_r128_crafter_500k/seed0',
'12m V2 s0':'runs/ext_sil_standard_250k/dreamerv3_size12m_r128_sil_v2/seed0',
'1m R15 s0':'runs/haozhe_stage2/dreamerv3_size1m_r128_crafter_500k/seed0',
'1m V2 s0':'runs/ext_sil_standard_250k/dreamerv3_size1m_r128_sil_v2/seed0'}
B=10000
for name,d in runs.items():
  eps=[]
  for f in glob.glob(d+'/episodes/train*_train.jsonl'):
    for l in open(f):
      try: eps.append(json.loads(l))
      except: pass
  # approximate global step: sum of lengths in time order
  eps.sort(key=lambda e:e['time'])
  step=0; bins=collections.defaultdict(lambda:[0,0,0,0])
  for e in eps:
    step+=e['length']; b=int(step//B)
    w=e.get('first_collect_wood',-1)!=-1; t=e.get('first_place_table',-1)!=-1
    bins[b][0]+=1; bins[b][1]+=w; bins[b][2]+=t; bins[b][3]+= (w and t)
  row=[]
  for b in range(0,26,2):
    if b in bins:
      n,w,t,wt=bins[b]; row.append(f"{b*10:3d}k t{t/n:.2f} t|w{(wt/w if w else float('nan')):.2f}")
  print(f"{name:11s}", ' | '.join(row))
