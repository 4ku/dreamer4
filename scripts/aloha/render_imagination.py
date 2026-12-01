"""Render decoded Dreamer 4 imagination rollouts (and Real vs Imagination side-by-side) to MP4.

Uses the frozen tokenizer decoder (world.tok.decode_latents) on imagined latent trajectories z_dream
rolled out strictly inside the world model (no real env stepping during imagination).
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from dreamer4.models.world_model import dream_context, dream_step
from dreamer4.train.train_dynamics import encode_episodes
from dreamer4.train.train_pmpo import DemoStarts, load_agent


@torch.no_grad()
def dream_with_latents(agent, starts_batch, *, horizon: int, K: int, term_prob: float, greedy: bool = True):
    """Roll out inside the world model, keeping every imagined latent frame z_t and reward."""
    world, heads, dev = agent.world, agent.heads, agent.device
    B = len(starts_batch["z"])
    D = world.action_vec_dim

    z = starts_batch["z"].float().to(dev)
    prop = torch.as_tensor(starts_batch["proprio"], device=dev)
    act_hist = torch.as_tensor(starts_batch["actions"], device=dev)
    task = torch.as_tensor(starts_batch["task"], device=dev)

    cache = world.dyn.transformer.make_kv_cache()
    cache.max_T = max(1, agent.clip_T - 1)

    z_seq = [z[:, -1].clone()]
    rews = torch.zeros(B, horizon, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    term_at = torch.full((B,), -1, dtype=torch.long, device=dev)

    with torch.autocast("cuda", torch.bfloat16):
        for t in range(horizon):
            new = z.shape[1] if t == 0 else 1
            h = dream_context(world, heads, z_hist=z[:, -new:], prop_hist=prop[:, -new:],
                              act_hist=act_hist[:, -new:], tau_ctx=world.tau_ctx,
                              task_ids=task, cache=cache, commit=True)
            if t > 0:
                probs = heads.reward.at(h, 0).float().softmax(-1)
                r_t = agent.decode_reward(probs)
                rews[:, t - 1] = torch.where(done, 0.0, r_t)
                is_term = (probs * agent.term_bin).sum(-1) > term_prob
                newly = (~done) & is_term
                term_at = torch.where(newly, t, term_at)
                done = done | newly
            a = heads.policy.sample(heads.policy.at(h, 0).float(), greedy=greedy)
            av = torch.zeros(B, 1, D + 1, device=dev)
            av[:, 0, :D] = heads.policy.action_vector(a)
            act_hist = torch.cat([act_hist, av], 1)
            z_new, prop_new = dream_step(world, z_hist=z, prop_hist=prop,
                                         act_hist=act_hist[:, -(z.shape[1] + 1):], K=K, cache=cache)
            z = torch.cat([z, z_new[:, None]], 1)
            prop = torch.cat([prop, prop_new[:, None]], 1)
            z_seq.append(z_new.float().clone())
            if done.all():
                break
        # Score final frame
        h_end = dream_context(world, heads, z_hist=z[:, -1:], prop_hist=prop[:, -1:],
                              act_hist=act_hist[:, -1:], tau_ctx=world.tau_ctx,
                              task_ids=task, cache=cache, commit=True)
        probs = heads.reward.at(h_end, 0).float().softmax(-1)
        r_last = agent.decode_reward(probs)
        t_last = len(z_seq) - 1
        if t_last - 1 < horizon:
            rews[:, t_last - 1] = torch.where(done, 0.0, r_last)
            is_term = (probs * agent.term_bin).sum(-1) > term_prob
            newly = (~done) & is_term
            term_at = torch.where(newly, t_last, term_at)
            done = done | newly

    return torch.stack(z_seq, dim=1), rews.cpu().numpy(), term_at.cpu().numpy()


def decode_video(tok, z_one: torch.Tensor) -> np.ndarray:
    """Decode (T, Nz, Dz) -> (T, H, W, 3) uint8 in chunks."""
    # decode_latents expects (B, T, Nz, Dz) -> (B, T, C, H, W) in [0, 1]
    img = tok.decode_latents(z_one.unsqueeze(0))[0]  # (T, C, H, W)
    return (img.permute(0, 2, 3, 1).clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)


def write_mp4(frames: list, out_mp4: Path, fps: int = 20):
    tmp = out_mp4.parent / f"_tmp_{out_mp4.stem}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for t, im in enumerate(frames):
        im.save(tmp / f"{t:04d}.png")
    for extra in range(15):
        shutil.copy2(tmp / f"{len(frames) - 1:04d}.png", tmp / f"{len(frames) + extra:04d}.png")
    subprocess.run([
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error",
        "-framerate", str(fps), "-i", str(tmp / "%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)
    shutil.rmtree(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dyn", required=True)
    ap.add_argument("--data", required=True, help="dataset dir with recorded real episodes (pixels + manifest)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--horizon", type=int, default=130)
    ap.add_argument("--n_rollouts", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    world, agent = load_agent(argparse.Namespace(
        init_from=args.ckpt, dyn=args.dyn, device="cuda",
        reward_decode="mode", compact=0, data=args.data), dev)
    eps = encode_episodes(world.tok, world.dataset, range(len(world.dataset)))
    starts = DemoStarts(eps, window=agent.clip_T, rng=np.random.default_rng(args.seed))
    firsts = np.flatnonzero(starts.index == starts.base)
    pick = firsts[:min(args.n_rollouts, len(firsts))]
    sb = starts.sample(len(pick), pick=pick)

    z_dream, rews, term_at = dream_with_latents(
        agent, sb, horizon=args.horizon, K=args.K, term_prob=0.5, greedy=True)

    # Load real pixels of those episodes so we can show Real (top) vs Imagination (bottom)!
    ds_dir = Path(args.data)
    man = json.loads((ds_dir / "manifest.json").read_text())
    cams = man["cameras"]
    pix = {c: np.load(ds_dir / f"pixels_{c}.npy", mmap_mode="r") for c in cams}
    real_rew = np.load(ds_dir / "reward.npy", mmap_mode="r")

    succ_ids = [i for i in range(len(pick)) if term_at[i] > 0]
    fail_ids = [i for i in range(len(pick)) if term_at[i] < 0]
    print(f"Imagined {len(pick)} greedy rollouts (K={args.K}): {len(succ_ids)} dreamed successes, {len(fail_ids)} dreamed timeouts")
    font = ImageFont.load_default()

    # Render 2 crisp decoded imagination videos:
    # 1) Pure decoded imagination (2 dreamed successes side-by-side or stacked, or 1 clean Real vs Imagination!)
    # 2) Stacked Real vs Imagination comparison for a success episode + a second dreamed rollout!
    chosen = []
    if succ_ids:
        # Prefer one where BOTH real and dream succeeded for clean visual comparison
        both_ok = [i for i in succ_ids if man["episodes"][i]["success"]]
        i1 = both_ok[0] if both_ok else succ_ids[0]
        chosen.append(("imagination_vs_real_1", i1))
        other_succ = [i for i in succ_ids if i != i1]
        if other_succ:
            chosen.append(("imagination_dream_2", other_succ[0]))
    if fail_ids:
        chosen.append(("imagination_fail", fail_ids[0]))

    for name, idx in chosen[:2]:
        t_end = int(term_at[idx]) if term_at[idx] > 0 else args.horizon
        n_f = min(t_end + 1, z_dream.shape[1])
        dec = decode_video(world.tok, z_dream[idx, :n_f])  # (n_f, 128, 384, 3)
        real_ep = man["episodes"][idx]
        real_len = int(real_ep.get("length", 250))

        frames = []
        cum_d, cum_r = 0.0, 0.0
        for t in range(n_f):
            # Dreamed frame (2x upscale: 768x256)
            im_d = Image.fromarray(dec[t]).resize((768, 256), Image.Resampling.BILINEAR)
            # Real frame at same step (clamped to real_len)
            tr = min(t, real_len)
            rf = np.concatenate([pix[c][idx, tr] for c in cams], axis=1)
            im_r = Image.fromarray(rf).resize((768, 256), Image.Resampling.BILINEAR)

            if t > 0:
                cum_d += float(rews[idx, t - 1])
                if t - 1 < real_len:
                    cum_r += float(real_rew[idx, t - 1])

            # Stacked layout: Header (34) + Real (256) + Divider/Header (30) + Dreamer 4 Imagination (256) = 768x576
            canvas = Image.new("RGB", (768, 576), (15, 23, 42))
            draw = ImageDraw.Draw(canvas)
            r_col = (74, 222, 128) if real_ep["success"] else (251, 113, 133)
            d_col = (56, 189, 248) if term_at[idx] > 0 else (251, 191, 36)
            draw.text((12, 10), f"REAL MuJoCo (ep #{idx}) | step {tr:3d}/{real_len} | ret {cum_r:+.2f}",
                      fill=(241, 245, 249), font=font)
            draw.text((620, 10), "REAL SUCCESS" if real_ep["success"] else "REAL FAIL", fill=r_col, font=font)
            canvas.paste(im_r, (0, 34))

            draw.text((12, 298), f"DREAMER 4 IMAGINATION (K={args.K}, wm_8) | step {t:3d}/{t_end} | dream ret {cum_d:+.2f}",
                      fill=(56, 189, 248), font=font)
            draw.text((605, 298), "DREAM SUCCESS" if term_at[idx] > 0 else "DREAM TIMEOUT", fill=d_col, font=font)
            canvas.paste(im_d, (0, 320))

            for ci, lbl in enumerate(["Overhead", "Left Wrist", "Right Wrist"]):
                draw.rectangle([ci * 256 + 6, 552, ci * 256 + 96, 570], fill=(15, 23, 42))
                draw.text((ci * 256 + 12, 555), lbl, fill=(203, 213, 225), font=font)
            frames.append(canvas)

        out_mp4 = out_dir / f"{name}.mp4"
        write_mp4(frames, out_mp4, fps=20)
        print(f"SAVED_IMAGINATION_MP4: {out_mp4} (dream_end={term_at[idx]}, dream_ret={cum_d:+.2f}, real_succ={real_ep['success']})")


if __name__ == "__main__":
    main()
