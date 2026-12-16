"""Step 0: does DreamerV3's reward head miss place_table rewards early in training?

Read-only diagnostic. For each step checkpoint of one run, it feeds fixed windows from the
run's own replay chunks through the patched Agent.report and reads the k=0 (posterior) and
k=4 (open-loop imagination) reward-prediction metrics at one target event per window.
Events are classified by the action that produced the reward (action at t-1):
place_table (8), place_plant (10), do (5: wood/sapling/drink/cow/zombie...).
Only the target event keeps its reward label; the model never sees rewards as input,
so relabeling changes the metric, not the prediction.
"""
import argparse, glob, json, os, sys
from collections import defaultdict, Counter
from functools import partial

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from wm_eval import build_config  # noqa: E402  (also sets up sys.path)
from train_dreamer import make_crafter_env  # noqa: E402
from rlproj.utils.config import load_config  # noqa: E402
import numpy as np  # noqa: E402

CATS = {8: "place_table", 10: "place_plant", 5: "do"}


class LazyChunk:
    def __init__(self, f):
        self.f = f
        with np.load(f) as z:
            self.small = {k: z[k] for k in ("reward", "action", "is_first", "is_last")}

    def __getitem__(self, k):
        return self.small[k]

    def full(self):
        with np.load(self.f) as z:
            return {k: z[k] for k in z.files}


def load_chunks(replay_dir):
    files = sorted(glob.glob(os.path.join(replay_dir, "*.npz")))
    chunks, step = [], 0
    for f in files:
        d = LazyChunk(f)
        n = len(d["reward"])
        chunks.append((step, d))  # env steps written before this chunk (approx., 4 envs interleaved)
        step += n
    return chunks, step


def find_events(chunks):
    events, align = [], Counter()
    for c, (start, d) in enumerate(chunks):
        r, a = d["reward"], d["action"]
        for t in np.nonzero(r > 0.5)[0]:
            if t < 1:
                continue
            align[("prev", int(a[t - 1]))] += 1
            align[("same", int(a[t]))] += 1
            events.append(dict(chunk=c, t=int(t), step=start + int(t),
                               cat=CATS.get(int(a[t - 1]), "other")))
    return events, align


def window(c, t, pos, L=33):
    """Window of L steps with the event at index pos (index 0 = replay-context prefix)."""
    s = t - pos
    if s < 0 or s + L > len(c["reward"]):
        return None
    if c["is_first"][s + 2:t + 1].any() or c["is_last"][s + 1:t].any():
        return None
    d = c.full()
    w = {k: v[s:s + L].copy() for k, v in d.items()}
    # Clean context: no genuine episode boundary between the first real step and the event.
    if w["is_first"][2:pos + 1].any() or w["is_last"][1:pos].any():
        return None
    w["is_first"][:] = False
    w["is_first"][1] = True          # reset the RSSM at the first real step
    keep = w["reward"][pos]
    w["reward"][:] = 0.0
    w["reward"][pos] = keep            # only the target event is scored
    w["is_last"][pos + 1:] = False
    w["is_terminal"][pos + 1:] = False
    w["consec"] = np.zeros(L, np.int32)
    return w


def to_device(agent, data):
    from embodied.jax import internal
    for k, space in agent.spaces.items():
        if k in data and data[k].shape[2:] != tuple(space.shape):
            # context latent from another model; unused because is_first resets at step 1
            data[k] = np.zeros(data[k].shape[:2] + tuple(space.shape), space.dtype)
    data = internal.device_put(data, agent.train_sharded)
    return {**data, 'seed': agent._seeds(0, agent.train_mirrored)}


def batches(ws, B):
    n = (len(ws) // B) * B
    for i in range(0, n, B):
        group = ws[i:i + B]
        yield {k: np.stack([g[k] for g in group]) for k in group[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run", required=True, help="run dir containing logdir/ and ckpt_steps/")
    p.add_argument("--ckpts", default="10000,20000,30000,40000,50000,60000,70000,80000,100000,150000,200000")
    p.add_argument("--event_range", default="100000,250000")
    p.add_argument("--per_cat", type=int, default=48)
    p.add_argument("--out", required=True)
    p.add_argument("--events_run", default=None, help="take event windows from another run's replay")
    args = p.parse_args()

    cfg = load_config(args.config)
    chunks, total = load_chunks(os.path.join(args.run, "logdir", "replay"))
    events, align = find_events(chunks)
    own_events = events
    if args.events_run:
        chunks, _ = load_chunks(os.path.join(args.events_run, "logdir", "replay"))
        events, _ = find_events(chunks)
    print(f"chunks={len(chunks)} total_steps~{total} unlock_events={len(events)}")
    print("action at t-1 for unlocks:", align.most_common(6) if False else
          sorted([(k[1], v) for k, v in align.items() if k[0] == "prev"], key=lambda x: -x[1])[:6])
    print("action at t   for unlocks:",
          sorted([(k[1], v) for k, v in align.items() if k[0] == "same"], key=lambda x: -x[1])[:6])

    # Data availability: cumulative unlock events per category in replay before each checkpoint.
    ckpts = [int(x) for x in args.ckpts.split(",")]
    avail = {}
    for s in ckpts:
        c = Counter(e["cat"] for e in own_events if e["step"] < s)
        avail[s] = dict(c)
    print("cumulative events in replay:", json.dumps(avail))

    lo, hi = [int(x) for x in args.event_range.split(",")]
    rng = np.random.default_rng(0)
    sets = {}
    for cat in ("place_table", "place_plant", "do"):
        pool = [e for e in events if e["cat"] == cat and lo <= e["step"] < hi]
        rng.shuffle(pool)
        for name, pos in (("post", 13), ("imag4", 20)):
            ws = []
            for e in pool:
                w = window(chunks[e["chunk"]][1], e["t"], pos)
                if w is not None:
                    ws.append(w)
                if len(ws) >= args.per_cat:
                    break
            sets[(cat, name)] = ws
            print(f"eval set {cat}/{name}: {len(ws)} windows from {len(pool)} events")

    logdir = os.path.join(os.path.dirname(args.out), "tmp_logdir")
    os.makedirs(logdir, exist_ok=True)
    dreamer_main, config = build_config(cfg, 0, logdir)
    dreamer_main.make_env = partial(make_crafter_env, cfg["env"], None, "train")
    import elements
    agent = dreamer_main.make_agent(config)
    B = config.batch_size

    rows = []
    for s in ckpts:
        d = os.path.join(args.run, "ckpt_steps", f"step_{s}")
        if not os.path.isdir(d):
            print("missing", d)
            continue
        elements.checkpoint.load(elements.Path(d), dict(agent=agent.load))
        for (cat, name), ws in sets.items():
            k = "k00" if name == "post" else "k04"
            sums = defaultdict(float)
            for batch in batches(ws, B):
                batch = to_device(agent, batch)
                carry = agent.init_report(B)
                _, mets = agent.report(carry, batch)
                for key in ("unlock_tp", "unlock_fn", "rew_abs_event", "n_event", "rew_abs", "n"):
                    sums[key] += float(np.asarray(mets[f"wm/{k}/{key}"]))
            tp, fn = sums["unlock_tp"], sums["unlock_fn"]
            row = dict(ckpt=s, cat=cat, where=name, n=int(tp + fn),
                       recall=round(tp / max(tp + fn, 1), 3),
                       mae=round(sums["rew_abs_event"] / max(sums["n_event"], 1), 3),
                       bg=round((sums["rew_abs"] - sums["rew_abs_event"]) / max(sums["n"] - sums["n_event"], 1), 4),
                       replay_events_before=avail[s].get(cat, 0))
            rows.append(row)
            print(row, flush=True)
    with open(args.out, "w") as f:
        json.dump(dict(rows=rows, availability=avail, run=args.run), f, indent=1)


if __name__ == "__main__":
    main()
