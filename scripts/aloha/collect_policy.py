"""Collect Aloha episodes with a trained Dreamer4 policy, in the aloha-npy layout of a base dataset.

    ALOHA_PYTHON=... python collect_policy.py --ckpt <phase-3 ckpt> --dyn <world model> --base <base dataset dir> \
        --out <new dir> --n 128 [--envs 64] [--seed 500000] [--greedy | --temperature T] [--gpus 0,1]

Fast optimizations:
- bf16 autocast on policy.act + fast bf16/SDPA FrozenTokenizer (D4_FAST_TOK=1 default).
- Writes the tokenizer latent cache directly from the z_t latents already computed during rollout
  (--write_cache 1, default), eliminating ~2.6 min of redundant re-encoding in train_heads.
- Optional multi-GPU collection (--gpus 0,1) splits episodes across GPUs in parallel and merges cleanly.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dyn", required=True)
    ap.add_argument("--base", required=True, help="dataset whose manifest conventions are copied")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=500000)
    ap.add_argument("--greedy", action="store_true", help="argmax actions (default: sample the policy)")
    ap.add_argument("--collect_sigma", type=float, default=-1.0, help=">=0: continuous E[a] + N(0, sigma) exploration instead of discrete bin sampling")
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="sampling temperature (> 1: more varied episodes for the world model)")
    ap.add_argument("--gpus", default="", help="comma-separated GPU ids for parallel collection, e.g. 0,1")
    ap.add_argument("--write_cache", type=int, default=1,
                    help="1 = save tokenizer latent cache directly from rollout encodings")
    ap.add_argument("--_save_z_shard", default="", help=argparse.SUPPRESS)
    return ap.parse_args()


def run_multi_gpu(cfg, gpus):
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_g = len(gpus)
    counts = [cfg.n // n_g + (1 if k < (cfg.n % n_g) else 0) for k in range(n_g)]
    offsets = np.cumsum([0] + counts[:-1]).tolist()
    procs, shards = [], []
    for k, (gpu, cnt, off) in enumerate(zip(gpus, counts, offsets)):
        if cnt <= 0:
            continue
        sh_dir = out / f".shard_{k}"
        if sh_dir.exists():
            shutil.rmtree(sh_dir)
        z_path = sh_dir / "z_shard.pt"
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--ckpt", cfg.ckpt, "--dyn", cfg.dyn, "--base", cfg.base,
            "--out", str(sh_dir), "--n", str(cnt),
            "--envs", str(min(cfg.envs, cnt)),
            "--seed", str(cfg.seed + int(off)),
            "--temperature", str(cfg.temperature), "--collect_sigma", str(cfg.collect_sigma),
            "--write_cache", "0",
            "--_save_z_shard", str(z_path) if cfg.write_cache else "",
        ]
        if cfg.greedy:
            cmd.append("--greedy")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append(subprocess.Popen(cmd, env=env))
        shards.append((sh_dir, z_path, cnt))

    for p in procs:
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"collect_policy shard failed with exit code {rc}")

    base = json.loads((Path(cfg.base) / "manifest.json").read_text())
    cams = base["cameras"]
    N = cfg.n
    T = int(np.load(shards[0][0] / "action.npy", mmap_mode="r").shape[1])
    W = base["env"]["cam_res"][1]
    mm = np.lib.format.open_memmap
    state = mm(out / "state.npy", "w+", np.float32, (N, T + 1, 14))
    action = mm(out / "action.npy", "w+", np.float32, (N, T, 14))
    reward = mm(out / "reward.npy", "w+", np.float32, (N, T))
    pix = {c: mm(out / f"pixels_{c}.npy", "w+", np.uint8, (N, T + 1, 128, W, 3)) for c in cams}

    episodes = []
    cached = {}
    pos = 0
    for sh_dir, z_path, cnt in shards:
        ms = json.loads((sh_dir / "manifest.json").read_text())
        episodes.extend(ms["episodes"])
        state[pos:pos + cnt] = np.load(sh_dir / "state.npy", mmap_mode="r")
        action[pos:pos + cnt] = np.load(sh_dir / "action.npy", mmap_mode="r")
        reward[pos:pos + cnt] = np.load(sh_dir / "reward.npy", mmap_mode="r")
        for c in cams:
            pix[c][pos:pos + cnt] = np.load(sh_dir / f"pixels_{c}.npy", mmap_mode="r")
        if cfg.write_cache and z_path.exists():
            zd = torch.load(z_path, map_location="cpu", weights_only=False)
            for local_i, zt in zd.items():
                cached[pos + int(local_i)] = zt
        pos += cnt

    for a in (state, action, reward, *pix.values()):
        a.flush()
    manifest = {k: base[k] for k in ("format", "cameras", "downscale", "env", "state_mean", "state_std")}
    manifest.update({"n_episodes": N, "episodes": episodes,
                     "collector": {"policy": cfg.ckpt, "greedy": bool(cfg.greedy), "temperature": cfg.temperature,
                                   "seed": cfg.seed, "proprio_stats_from": str(cfg.base)}})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    if cfg.write_cache and len(cached) == N:
        from dreamer4.data import open_video_dataset
        from dreamer4.models.world_model import WorldModel
        from dreamer4.train.train_dynamics import latent_cache_file
        w = WorldModel(cfg.dyn, device="cpu", n_agent=0, data=str(out))
        ds_out = open_video_dataset(str(out), proprio=w.proprio_mode, actions=True)
        for i in range(N):
            assert ds_out.episode_frames(i) == cached[i].shape[0], (
                f"frame mismatch ep {i}: ds={ds_out.episode_frames(i)} vs z={cached[i].shape[0]}")
        cf = latent_cache_file(w.tok, ds_out)
        if cf is not None:
            cf.parent.mkdir(exist_ok=True)
            tmp = cf.with_name(f"{cf.name}.{os.getpid()}.tmp")
            torch.save(cached, tmp)
            tmp.replace(cf)
            print(f"latent cache written directly: {cf} ({N} episodes)", flush=True)

    for sh_dir, _, _ in shards:
        shutil.rmtree(sh_dir, ignore_errors=True)

    succ = np.mean([e["success"] for e in episodes])
    rets = np.array([e["return"] for e in episodes])
    print(json.dumps({"out": str(out), "n": N, "success": round(float(succ), 3),
                      "return_mean": round(float(rets.mean()), 2),
                      "return_max": round(float(rets.max()), 2),
                      "minutes": round((time.time() - t0) / 60, 2)}))


def run_single(cfg):
    from dreamer4.agent_eval import make_eval_envs
    from dreamer4.data import open_video_dataset
    from dreamer4.models.agent_heads import build_agent_heads
    from dreamer4.models.world_model import AgentPolicy, WorldModel
    from dreamer4.train.train_dynamics import latent_cache_file

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    base = json.loads((Path(cfg.base) / "manifest.json").read_text())
    ckpt = torch.load(cfg.ckpt, map_location="cpu", weights_only=False)
    world = WorldModel(cfg.dyn, device=dev, n_agent=int(ckpt["n_agent"]), data=cfg.base)
    world.load_dynamics_weights(ckpt["dyn"])
    v2 = base.get("env", {}).get("reward") == "v2"
    heads = build_agent_heads(ckpt["agent_cfg"]).to(dev)
    heads.load_state_dict(ckpt["agent"])
    policy = AgentPolicy(world.dyn.eval(), heads.eval(), window=int(ckpt["clip_T"]),
                         tau_ctx=world.tau_ctx, k_max=world.k_max).eval()
    env = make_eval_envs(world.env_spec, cfg.envs)
    tok, hist, T = world.tok, world.tok.history, env.max_steps
    cams = base["cameras"]
    W = base["env"]["cam_res"][1]

    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    N = cfg.n
    mm = np.lib.format.open_memmap
    state = mm(out / "state.npy", "w+", np.float32, (N, T + 1, 14))
    action = mm(out / "action.npy", "w+", np.float32, (N, T, 14))
    reward = mm(out / "reward.npy", "w+", np.float32, (N, T))
    pix = {c: mm(out / f"pixels_{c}.npy", "w+", np.uint8, (N, T + 1, 128, W, 3)) for c in cams}
    episodes = []
    cached = {}
    keep_z = bool(cfg.write_cache or cfg._save_z_shard)
    t0 = time.time()
    done = 0
    torch.manual_seed(cfg.seed)
    with torch.no_grad():
        while done < N:
            B = env.n
            m = min(B, N - done)
            frames, infos = env.reset([cfg.seed + done + i for i in range(B)])
            window = [[f] * hist for f in frames]
            policy.reset_rows(None)
            prev = None
            ret = np.zeros(B)

            def record(t, frames, infos):
                for k, c in enumerate(cams):
                    pix[c][done:done + m, t] = np.asarray(frames)[:m, :, k * W:(k + 1) * W]
                state[done:done + m, t] = np.stack([i["state"] for i in infos])[:m]

            record(0, frames, infos)
            length = np.full(B, T)
            ended = np.zeros(B, bool)
            ok = np.zeros(B, bool)
            z_round = torch.empty((m, T + 1, tok.n_spatial, tok.d_spatial), dtype=torch.float16) if keep_z else None
            last_encoded = -1
            for t in range(T):
                vid = np.stack([np.stack(w[-hist:]) for w in window])
                z = tok.encode_last(vid).float().to(dev)
                if z_round is not None:
                    z_round[:, t] = z[:m].to(torch.float16).cpu()
                    last_encoded = t
                pr = torch.as_tensor(np.stack([world.proprio_from_info(i) for i in infos]), dtype=torch.float32,
                                     device=dev)
                with torch.autocast("cuda", torch.bfloat16):
                    if cfg.collect_sigma >= 0.0:
                        policy.observe(z, pr, prev)
                        logits = policy.heads.policy.at(policy.h(), 0)
                        vec = policy.heads.policy.expected_action_vector(logits)
                        if cfg.collect_sigma > 0.0:
                            vec = (vec + cfg.collect_sigma * torch.randn_like(vec)).clamp(-1.0, 1.0)
                        a = policy.heads.policy.encode(vec)
                        env_a = vec.cpu().numpy().astype(np.float32)
                    else:
                        a = policy.act(z, pr, greedy=cfg.greedy, temperature=cfg.temperature, prev_action=prev)
                        env_a = np.asarray(policy.env_action(a), np.float32)
                prev = a
                frames, r, term, infos = env.step(env_a)
                action[done:done + m, t] = env_a[:m]
                reward[done:done + m, t] = np.asarray(r)[:m]
                ret += np.asarray(r)
                for w, f in zip(window, frames):
                    w.append(f)
                record(t + 1, frames, infos)
                if v2:
                    now = np.asarray(term, bool) & ~ended
                    length = np.where(now, t + 1, length)
                    ok |= np.array([i["is_success"] for i in infos])
                    ended |= now
                    if ended[:m].all() and (t + 1) > int(length[:m].max()):
                        break
            if z_round is not None:
                need_max = int(length[:m].max()) if v2 else T
                if need_max > last_encoded:
                    vid = np.stack([np.stack(w[-hist:]) for w in window])
                    z_last = tok.encode_last(vid).to(torch.float16).cpu()
                    z_round[:, last_encoded + 1] = z_last[:m]
                for i in range(m):
                    nf = (int(length[i]) + 1) if v2 else (T + 1)
                    cached[done + i] = z_round[i, :nf].clone()

            if not v2:
                ok = np.array([i["is_success"] for i in infos])
            for i in range(m):
                rec = {"source": "policy", "ckpt": cfg.ckpt, "greedy": bool(cfg.greedy),
                       "temperature": cfg.temperature, "seed": cfg.seed + done + i, "speed": 1.0, "noise": 1.0,
                       "success": bool(ok[i]), "return": round(float(ret[i]), 3)}
                if v2:
                    rec.update(length=int(length[i]), end="success" if ok[i] else ("drop" if ended[i] else "time"))
                episodes.append(rec)
            done += m
            print(f"{done}/{N}: round success {ok[:m].mean():.2f} return {ret[:m].mean():.1f} | "
                  f"{(time.time() - t0) / 60:.2f} min", flush=True)
    env.close()
    for a in (state, action, reward, *pix.values()):
        a.flush()
    manifest = {k: base[k] for k in ("format", "cameras", "downscale", "env", "state_mean", "state_std")}
    manifest.update({"n_episodes": N, "episodes": episodes,
                     "collector": {"policy": cfg.ckpt, "greedy": bool(cfg.greedy), "temperature": cfg.temperature,
                                   "seed": cfg.seed, "proprio_stats_from": str(cfg.base)}})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    if cfg._save_z_shard:
        torch.save(cached, cfg._save_z_shard)
    elif cfg.write_cache and len(cached) == N:
        ds_out = open_video_dataset(str(out), proprio=world.proprio_mode, actions=True)
        for i in range(N):
            assert ds_out.episode_frames(i) == cached[i].shape[0], (
                f"frame mismatch ep {i}: ds={ds_out.episode_frames(i)} vs z={cached[i].shape[0]}")
        cf = latent_cache_file(tok, ds_out)
        if cf is not None:
            cf.parent.mkdir(exist_ok=True)
            tmp = cf.with_name(f"{cf.name}.{os.getpid()}.tmp")
            torch.save(cached, tmp)
            tmp.replace(cf)
            print(f"latent cache written directly: {cf} ({N} episodes)", flush=True)

    succ = np.mean([e["success"] for e in episodes])
    rets = np.array([e["return"] for e in episodes])
    print(json.dumps({"out": str(out), "n": N, "success": round(float(succ), 3),
                      "return_mean": round(float(rets.mean()), 2),
                      "return_max": round(float(rets.max()), 2),
                      "minutes": round((time.time() - t0) / 60, 2)}))


def main():
    cfg = parse_args()
    gpus = [g.strip() for g in cfg.gpus.split(",") if g.strip()]
    if len(gpus) > 1 and cfg.n >= 2 and not cfg._save_z_shard:
        run_multi_gpu(cfg, gpus)
    else:
        if len(gpus) == 1:
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]
        run_single(cfg)


if __name__ == "__main__":
    main()
