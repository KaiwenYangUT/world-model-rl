"""Mechanism probe: what does DreamerV3's imagination say about placing a table?

Read-only; uses existing step checkpoints. For real place_table events (from a run's replay),
it takes the posterior state s just before the agent pressed place_table and reports
  * pi(place_table | s), the actor's probability of the rewarded action;
  * the one-step imagined advantage A(s, a) = r_hat(s') + c_hat(s') V(s') - V(s) for every
    action a (s' imagined with action a), and how place_table ranks among the 17 actions.
This is the quantity that drives Dreamer's actor (imagined advantages), evaluated at one step.

    venv_dreamer/bin/python scripts/ext_imagined_advantage_probe.py \
        --config CONFIG --run RUN_DIR --events_run RUN_WITH_EVENTS --ckpts 20000,40000 --out OUT.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from functools import partial

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import ext_reward_head_check as rhc  # noqa: E402  (sets up repo/dreamer paths)
import numpy as np  # noqa: E402

PLACE_TABLE = 8
POS = 13          # window index of the reward step (index 0 = replay-context prefix)
E = POS - 2       # rhs index of the state where place_table was pressed


def probe_report(self, carry, data):
    import jax
    import jax.numpy as jnp
    f32 = jnp.float32
    in_carry = carry
    carry, obs, prevact, _ = self._apply_replay_context(carry, data)
    enc_carry, dyn_carry, dec_carry = carry
    reset = obs['is_first']
    enc_carry, _, tokens = self.enc(enc_carry, obs, reset, training=False)
    upto = lambda xs: jax.tree.map(lambda x: x[:, :E + 1], xs)
    dyn_carry, _, feat = self.dyn.observe(
        dyn_carry, upto(tokens), upto(prevact), upto(reset), training=False)
    last = jax.tree.map(lambda x: x[:, -1], feat)
    inp = self.feat2tensor(last)
    B = inp.shape[0]
    pol = self.pol(inp, 1)['action']
    v0 = f32(self.val(inp, 1).pred())
    n_act = pol.logits.shape[-1]
    adv, logps = [], []
    for a in range(n_act):
        act = {'action': jnp.full((B,), a, jnp.int32)}
        _, (f2, _) = self.dyn.imagine(dyn_carry, act, 1, training=False, single=True)
        i2 = self.feat2tensor(f2)
        r = f32(self.rew(i2, 1).pred())
        c = f32(self.con(i2, 1).prob(1))
        v2 = f32(self.val(i2, 1).pred())
        adv.append(r + c * v2 - v0)
        logps.append(f32(pol.logp(jnp.full((B,), a, jnp.int32))))
    adv = jnp.stack(adv, -1)            # (B, A)
    probs = jnp.exp(jnp.stack(logps, -1))
    a_t = adv[:, PLACE_TABLE]
    a_mean = adv.mean(-1)
    a_pol = (probs * adv).sum(-1)       # expected advantage under the policy
    rank = (adv < a_t[:, None]).sum(-1) / (n_act - 1)
    mets = {
        'probe/n': f32(B),
        'probe/p_table': probs[:, PLACE_TABLE].sum(),
        'probe/adv_table': a_t.sum(),
        'probe/adv_mean': a_mean.sum(),
        'probe/adv_table_minus_policy': (a_t - a_pol).sum(),
        'probe/table_below_policy': f32(a_t < a_pol).sum(),
        'probe/rank_table': rank.sum(),
        'probe/v_state': v0.sum(),
    }
    return in_carry, mets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--events_run", required=True)
    p.add_argument("--ckpts", required=True)
    p.add_argument("--event_range", default="100000,250000")
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from rlproj.utils.config import load_config
    cfg = load_config(args.config)
    chunks, _ = rhc.load_chunks(os.path.join(args.events_run, "logdir", "replay"))
    events, _ = rhc.find_events(chunks)
    lo, hi = [int(x) for x in args.event_range.split(",")]
    pool = [e for e in events if e["cat"] == "place_table" and lo <= e["step"] < hi]
    np.random.default_rng(0).shuffle(pool)
    ws = []
    for e in pool:
        w = rhc.window(chunks[e["chunk"]][1], e["t"], POS)
        if w is not None:
            ws.append(w)
        if len(ws) >= args.n:
            break
    print(f"windows: {len(ws)} place_table events", flush=True)

    from dreamerv3 import agent as agent_mod
    agent_mod.Agent.report = probe_report
    logdir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "tmp_probe_logdir")
    os.makedirs(logdir, exist_ok=True)
    dreamer_main, config = rhc.build_config(cfg, 0, logdir)
    dreamer_main.make_env = partial(rhc.make_crafter_env, cfg["env"], None, "train")
    import elements
    agent = dreamer_main.make_agent(config)
    B = config.batch_size
    rows = []
    for s in [int(x) for x in args.ckpts.split(",")]:
        d = os.path.join(args.run, "ckpt_steps", f"step_{s}")
        if not os.path.isdir(d):
            print("missing", d)
            continue
        elements.checkpoint.load(elements.Path(d), dict(agent=agent.load))
        sums = defaultdict(float)
        for batch in rhc.batches(ws, B):
            batch = rhc.to_device(agent, batch)
            _, mets = agent.report(agent.init_report(B), batch)
            for k, v in mets.items():
                if k.startswith("probe/"):
                    sums[k[6:]] += float(np.asarray(v))
        n = sums.pop("n")
        row = {"ckpt": s, "n": int(n), **{k: round(v / n, 4) for k, v in sums.items()}}
        rows.append(row)
        print(row, flush=True)
    json.dump({"rows": rows, "run": args.run, "events_run": args.events_run}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
