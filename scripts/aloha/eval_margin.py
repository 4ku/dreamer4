"""Held-out evaluation of Aloha policies with margin & stage stats.

    ALOHA_PYTHON=... PYTHONPATH=. python scripts/aloha/eval_margin.py --dyn <world model> --out out.json \
        [--n 512] [--seed 900000] [--gpus 0,1] name=<checkpoint> ...

Fast optimizations:
- bf16 autocast on policy.act + fast bf16/SDPA FrozenTokenizer (D4_FAST_TOK=1 default).
- Optional multi-GPU evaluation (--gpus 0,1) splits held-out seeds cleanly across GPUs in parallel.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dyn", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--decode", choices=["argmax", "expect"], default="argmax", help="continuous action decoding: argmax or expect (E[a]=sum p*v)")
    ap.add_argument("--data", default="",
                    help="dataset whose env spec to play (a reward-v2 re-labelling ends episodes at success)")
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids for parallel eval, e.g. 0,1")
    ap.add_argument("--_save_raw", default="", help=argparse.SUPPRESS)
    ap.add_argument("policies", nargs="+", help="name=checkpoint")
    return ap.parse_args()


def summarize(ck, succ, rets, last, lens):
    succ = np.asarray(succ, bool)
    rets = np.asarray(rets, np.float64)
    last = np.asarray(last, np.float64)
    lens = np.asarray(lens, np.int64)
    return {
        "ckpt": ck, "n": int(len(succ)), "success": float(succ.mean()), "return": float(rets.mean()),
        "held_9cm": float((last >= 0.99).mean()), "held_9_5cm": float((last >= 1.04).mean()),
        "fail_but_held_9cm": float(((~succ) & (last >= 0.99)).mean()),
        "fail_return": float(rets[~succ].mean()) if (~succ).any() else float("nan"),
        "steps": float(lens.mean()),
        "steps_success": float(lens[succ].mean()) if succ.any() else float("nan"),
    }


def run_multi_gpu(cfg, gpus):
    t0 = time.time()
    n_g = len(gpus)
    counts = [cfg.n // n_g + (1 if k < (cfg.n % n_g) else 0) for k in range(n_g)]
    offsets = np.cumsum([0] + counts[:-1]).tolist()
    with tempfile.TemporaryDirectory(prefix="eval_margin_") as tmpdir:
        procs, raw_paths = [], []
        for k, (gpu, cnt, off) in enumerate(zip(gpus, counts, offsets)):
            if cnt <= 0:
                continue
            rp = Path(tmpdir) / f"shard_{k}.json"
            op = Path(tmpdir) / f"out_{k}.json"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--dyn", cfg.dyn, "--out", str(op), "--n", str(cnt),
                "--envs", str(min(cfg.envs, cnt)), "--seed", str(cfg.seed + int(off)),
                "--decode", cfg.decode, "--_save_raw", str(rp),
            ]
            if cfg.sampled:
                cmd.append("--sampled")
            if cfg.data:
                cmd += ["--data", cfg.data]
            cmd += cfg.policies
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
            procs.append(subprocess.Popen(cmd, env=env))
            raw_paths.append(rp)
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"eval_margin shard failed with exit code {rc}")

        shards = [json.loads(rp.read_text()) for rp in raw_paths]
        results = {}
        for spec in cfg.policies:
            name, ck = spec.split("=", 1)
            succ = [x for sh in shards for x in sh[name]["succ"]]
            rets = [x for sh in shards for x in sh[name]["rets"]]
            last = [x for sh in shards for x in sh[name]["last"]]
            lens = [x for sh in shards for x in sh[name]["lens"]]
            res = summarize(ck, succ, rets, last, lens)
            results[name] = res
            print(f"{name:24s} success {res['success']:.4f} | grasped >= ~9 cm {res['held_9cm']:.3f} "
                  f"(>= ~9.5 cm {res['held_9_5cm']:.3f}) | return {res['return']:+.3f} | "
                  f"steps {res['steps']:.1f} (succ {res['steps_success']:.1f}) | "
                  f"n={res['n']} | {(time.time() - t0):.1f}s", flush=True)
        Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"n": cfg.n, "seed": cfg.seed, "greedy": not cfg.sampled, "results": results},
                  open(cfg.out, "w"), indent=1)


def run_single(cfg):
    from dreamer4.agent_eval import make_eval_envs
    from dreamer4.train.train_pmpo import load_agent

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    results, raw, env = {}, {}, None
    t0 = time.time()
    for spec in cfg.policies:
        name, ck = spec.split("=", 1)
        world, agent = load_agent(argparse.Namespace(init_from=ck, dyn=cfg.dyn, device="cuda", reward_decode="mode",
                                                     compact=0, data=cfg.data), dev)
        if env is None:
            env = make_eval_envs(world.env_spec, cfg.envs)
        policy = agent.eval_policy()
        tok, hist, T, B = world.tok, world.tok.history, env.max_steps, env.n
        succ, rets, last, lens = [], [], [], []
        torch.manual_seed(cfg.seed)
        with torch.no_grad():
            for start in range(0, cfg.n, B):
                m = min(B, cfg.n - start)
                frames, infos = env.reset([cfg.seed + start + i for i in range(B)])
                window = [[f] * hist for f in frames]
                policy.reset_rows(None)
                prev, ret, ln = None, np.zeros(B), np.zeros(B, np.int64)
                alive, ok, r_last = np.ones(B, bool), np.zeros(B, bool), np.zeros(B)
                for t in range(T):
                    z = tok.encode_last(np.stack([np.stack(w[-hist:]) for w in window])).float().to(dev)
                    pr = torch.as_tensor(np.stack([world.proprio_from_info(i) for i in infos]), dtype=torch.float32,
                                         device=dev)
                    with torch.autocast("cuda", torch.bfloat16):
                        if cfg.decode == "expect" and not cfg.sampled:
                            policy.observe(z, pr, prev)
                            logits = policy.heads.policy.at(policy.h(), 0)
                            a = policy.heads.policy.sample(logits, greedy=True)
                            env_a = policy.heads.policy.expected_action_vector(logits).cpu().numpy()
                        else:
                            a = policy.act(z, pr, greedy=not cfg.sampled, prev_action=prev)
                            env_a = policy.env_action(a)
                    prev = a
                    frames, r, term, infos = env.step(env_a)
                    r = np.asarray(r, np.float64)
                    ret += np.where(alive, r, 0.0)
                    ln += alive
                    ended = alive & (np.asarray(term, bool) | (t == T - 1))
                    ok |= ended & np.array([i["is_success"] for i in infos])
                    r_last = np.where(ended, r, r_last)
                    alive &= ~ended
                    for w, f in zip(window, frames):
                        w.append(f)
                    if not alive.any():
                        break
                succ += ok[:m].tolist()
                rets += ret[:m].tolist()
                last += r_last[:m].tolist()
                lens += ln[:m].tolist()
        res = summarize(ck, succ, rets, last, lens)
        results[name] = res
        raw[name] = {"succ": succ, "rets": rets, "last": last, "lens": lens}
        if not cfg._save_raw:
            print(f"{name:24s} success {res['success']:.4f} | grasped >= ~9 cm {res['held_9cm']:.3f} "
                  f"(>= ~9.5 cm {res['held_9_5cm']:.3f}) | return {res['return']:+.3f} | "
                  f"steps {res['steps']:.1f} (succ {res['steps_success']:.1f}) | "
                  f"n={res['n']} | {(time.time() - t0):.1f}s", flush=True)
        del world, agent, policy
        torch.cuda.empty_cache()
    if env is not None:
        env.close()
    if cfg._save_raw:
        json.dump(raw, open(cfg._save_raw, "w"))
    Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"n": cfg.n, "seed": cfg.seed, "greedy": not cfg.sampled, "results": results},
              open(cfg.out, "w"), indent=1)


def main():
    cfg = parse_args()
    gpus = [g.strip() for g in cfg.gpus.split(",") if g.strip()]
    if len(gpus) > 1 and cfg.n >= 2 and not cfg._save_raw:
        run_multi_gpu(cfg, gpus)
    else:
        if len(gpus) == 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
        run_single(cfg)


if __name__ == "__main__":
    main()
