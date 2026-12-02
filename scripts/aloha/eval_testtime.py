"""Evaluate real-robot-valid test-time inference improvements for Dreamer 4 policies.

Every mode uses ONLY real camera latents, proprioception, and the learned world model /
agent heads (zero simulator resets, zero privileged state, 100% real-robot deployable):

  - greedy             : standard argmax decoding with tau_ctx observation noise
  - clean_ctx          : argmax with tau_ctx=0 (deterministic context)
  - noise_avg          : average policy logits across K_noise tau_ctx draws
  - local_expect       : mode-local continuous expectation within +-w bins around argmax
  - local_expect_clean : clean_ctx + local_expect
  - mtp_ens            : ACT-style temporal ensembling over MTP horizons 0..mtp_k
  - logit_ens          : multi-checkpoint policy log-prob ensemble (pass --ckpts a,b,...)
  - wm_mpc             : batched world-model lookahead reranking (Dreamer-MPC) via _FastBackbone
"""
from __future__ import annotations

import argparse
import json
import math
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
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True, help="primary checkpoint path")
    ap.add_argument("--ckpts", default="", help="comma-separated checkpoints for logit_ens")
    ap.add_argument("--mode", required=True,
                    choices=["greedy", "clean_ctx", "noise_avg", "local_expect",
                             "local_expect_clean", "mtp_ens", "logit_ens", "wm_mpc"])
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=900000)
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--out", required=True)
    # Decoding knobs
    ap.add_argument("--k_noise", type=int, default=4)
    ap.add_argument("--local_w", type=int, default=2)
    ap.add_argument("--decode_temp", type=float, default=1.0)
    ap.add_argument("--clean_ctx", type=int, default=0)
    ap.add_argument("--mtp_k", type=int, default=2)
    ap.add_argument("--mtp_decay", type=float, default=0.7)
    # Dreamer-MPC knobs
    ap.add_argument("--mpc_n", type=int, default=8, help="total candidates (incl. candidate 0 = greedy)")
    ap.add_argument("--mpc_horizon", type=int, default=8, help="imagined lookahead steps L")
    ap.add_argument("--mpc_K", type=int, default=1, help="shortcut denoising steps K")
    ap.add_argument("--mpc_temp", type=float, default=0.8, help="sampling temp for candidate actions")
    ap.add_argument("--mpc_sample_steps", type=int, default=2, help="initial steps sampled at mpc_temp (rest greedy)")
    ap.add_argument("--mpc_until", type=int, default=55, help="use MPC for t < mpc_until (0 = all steps)")
    ap.add_argument("--mpc_stride", type=int, default=1, help="replan every stride steps (open-loop in between)")
    ap.add_argument("--mpc_margin", type=float, default=0.0, help="only override greedy if J_best - J_0 > margin")
    ap.add_argument("--mpc_gamma", type=float, default=0.997)
    ap.add_argument("--mpc_term_prob", type=float, default=0.5)
    ap.add_argument("--mpc_compile", type=int, default=1)
    ap.add_argument("--mpc_cont_sigma", type=float, default=0.0, help=">0: continuous E[a] candidate 0 + N(0,sigma) candidates 1..N-1")
    # Internal shard worker flag
    ap.add_argument("--_save_raw", default="", help=argparse.SUPPRESS)
    return ap.parse_args()


def summarize(ck, succ, rets, last, lens):
    succ_a = np.asarray(succ, bool)
    last_a = np.asarray(last, float)
    lens_a = np.asarray(lens, float)
    rets_a = np.asarray(rets, float)
    return {
        "ckpt": ck,
        "n": int(len(succ)),
        "success": float(succ_a.mean()),
        "held_9cm": float((last_a >= -0.008).mean()),
        "held_9_5cm": float((last_a >= -0.004).mean()),
        "return": float(rets_a.mean()),
        "steps": float(lens_a.mean()),
        "steps_success": float(lens_a[succ_a].mean()) if succ_a.any() else float("nan"),
    }


def decode_action(policy_head, logits, *, local_w: int = 0, decode_temp: float = 1.0):
    """Return (codes_for_prev_action, env_action_float_np)."""
    sp = policy_head._split(logits.float())  # (B, A, K)
    codes = sp.argmax(-1)
    if not policy_head.bins or local_w <= 0:
        return codes, policy_head.action_vector(codes).cpu().numpy()
    B, A, K = sp.shape
    offs = torch.arange(-local_w, local_w + 1, device=sp.device)  # (2w+1,)
    idx = (codes.unsqueeze(-1) + offs).clamp(0, K - 1)            # (B, A, 2w+1)
    # Mask duplicate clamped indices so boundary bins aren't double-counted
    raw_idx = codes.unsqueeze(-1) + offs
    valid = (raw_idx >= 0) & (raw_idx < K)
    local_logits = sp.gather(-1, idx) / max(1e-4, decode_temp)
    local_logits = local_logits.masked_fill(~valid, -1e9)
    probs = local_logits.softmax(-1)
    vals = policy_head.bin_values[idx]
    cont = (probs * vals).sum(-1)  # (B, A) continuous in [-1, 1]
    return codes, cont.cpu().numpy()


def policy_h_custom(policy, *, tau_ctx_override=None, k_noise: int = 1):
    """Forward pass through AgentPolicy with optional clean context or K-draw averaging."""
    B, T = policy.Z.shape[:2]
    dev = policy.Z.device
    noise = policy.tau_ctx if tau_ctx_override is None else float(tau_ctx_override)
    step = torch.full((B, T), policy.emax, device=dev, dtype=torch.long)
    sig = torch.full((B, T), policy.ctx_signal, device=dev, dtype=torch.long)
    ag = policy.agent_tokens(B, T, dev)
    if noise == 0.0 or k_noise <= 1:
        if noise == 0.0:
            z_in, p_in = policy.Z.float(), policy.P
        else:
            z_in = (1.0 - noise) * policy.Z.float() + noise * torch.randn_like(policy.Z.float())
            p_in = (1.0 - noise) * policy.P + noise * torch.randn_like(policy.P)
        out = policy.dyn(policy.A, step, sig, z_in, agent_tokens=ag, proprio_noisy=p_in)
        return out[-1][:, -1].reshape(B, -1)
    # K noise draws batched in one forward pass
    Z_rep = policy.Z.float().unsqueeze(1).expand(B, k_noise, T, *policy.Z.shape[2:]).reshape(B * k_noise, T, *policy.Z.shape[2:])
    P_rep = policy.P.unsqueeze(1).expand(B, k_noise, T, policy.P.shape[-1]).reshape(B * k_noise, T, policy.P.shape[-1])
    A_rep = policy.A.unsqueeze(1).expand(B, k_noise, T, policy.A.shape[-1]).reshape(B * k_noise, T, policy.A.shape[-1])
    z_in = (1.0 - noise) * Z_rep + noise * torch.randn_like(Z_rep)
    p_in = (1.0 - noise) * P_rep + noise * torch.randn_like(P_rep)
    step_r = step.unsqueeze(1).expand(B, k_noise, T).reshape(B * k_noise, T)
    sig_r = sig.unsqueeze(1).expand(B, k_noise, T).reshape(B * k_noise, T)
    ag_r = ag.unsqueeze(1).expand(B, k_noise, T, *ag.shape[2:]).reshape(B * k_noise, T, *ag.shape[2:])
    out = policy.dyn(A_rep, step_r, sig_r, z_in, agent_tokens=ag_r, proprio_noisy=p_in)
    return out[-1][:, -1].reshape(B, k_noise, -1)


class DreamerMPC:
    """Real-robot-valid batched world-model lookahead reranking over policy candidates."""

    def __init__(self, world, agent, cfg, dev):
        from dreamer4.train.fast_rollout import _FastBackbone, _log2_int

        self.world = world
        self.agent = agent
        self.heads = agent.heads
        self.cfg = cfg
        self.dev = dev
        self.clip_T = int(agent.clip_T)
        self.tau_ctx = 0.0 if cfg.clean_ctx else float(world.tau_ctx)
        self.k_max = int(world.k_max)
        self.emax = _log2_int(self.k_max)
        self.ctx_sig = min(int(round((1.0 - float(world.tau_ctx)) * self.k_max)), self.k_max)
        self.n_spatial = int(world.dyn.n_spatial)
        self.d_spatial = int(world.dyn.d_spatial)
        self.d_proprio = int(world.dyn.d_proprio)
        self.D = int(world.action_vec_dim)
        dyn_raw = getattr(world.dyn, "_orig_mod", world.dyn)
        self.backbone = _FastBackbone(dyn_raw, clip_T=self.clip_T).to(dev).eval()
        self._fn_init = self.backbone.init_ctx
        self._fn_commit = self.backbone.step_commit
        self._fn_denoise = self.backbone.step_denoise
        if cfg.mpc_compile and dev.type == "cuda":
            torch._dynamo.config.cache_size_limit = 32
            self._fn_init = torch.compile(self.backbone.init_ctx)
            self._fn_commit = torch.compile(self.backbone.step_commit)
            self._fn_denoise = torch.compile(self.backbone.step_denoise)
        self.K = int(cfg.mpc_K)
        self.d_new = 1.0 / self.K
        self.step_e = int(round(math.log2(self.K)))
        self.denoms = [max(1e-4, 1.0 - i * self.d_new) for i in range(self.K)]
        self.sig_vals = [min(int(round(i * self.d_new * self.k_max)), self.k_max) for i in range(self.K)]

    @torch.no_grad()
    def plan(self, policy):
        """Given policy's rolling context (Z, P, A) for B envs, return chosen action sequence (B, stride, A)."""
        B, T = policy.Z.shape[:2]
        N = int(self.cfg.mpc_n)
        L = int(self.cfg.mpc_horizon)
        dev = self.dev
        heads = self.heads
        D = self.D

        # 1) Encode real 4-frame context ONCE for B envs
        z_ctx = policy.Z.float()
        p_ctx = policy.P.float()
        a_ctx = policy.A.float()
        if self.tau_ctx > 0:
            z_in0 = (1.0 - self.tau_ctx) * z_ctx + self.tau_ctx * torch.randn_like(z_ctx)
            p_in0 = (1.0 - self.tau_ctx) * p_ctx + self.tau_ctx * torch.randn_like(p_ctx)
        else:
            z_in0, p_in0 = z_ctx, p_ctx
        step_ctx = torch.full((B, T), self.emax, device=dev, dtype=torch.long)
        sig_ctx = torch.full((B, T), self.ctx_sig, device=dev, dtype=torch.long)
        ag_ctx = policy.agent_tokens(B, T, dev)

        with torch.autocast("cuda", torch.bfloat16):
            h0, ks0, vs0 = self._fn_init(a_ctx, step_ctx, sig_ctx, z_in0, p_in0, ag_ctx)

        logits0 = heads.policy.at(h0.float(), 0)
        use_cont = (float(self.cfg.mpc_cont_sigma) > 0.0)
        if use_cont:
            v_greedy0 = heads.policy.expected_action_vector(logits0)  # (B, A)
        else:
            a_greedy0 = heads.policy.sample(logits0, greedy=True)     # (B, A)

        # 2) Tile h0 and KV cache to (B * N)
        BN = B * N
        ks = tuple(k.unsqueeze(1).expand(B, N, *k.shape[1:]).reshape(BN, *k.shape[1:]).contiguous() for k in ks0)
        vs = tuple(v.unsqueeze(1).expand(B, N, *v.shape[1:]).reshape(BN, *v.shape[1:]).contiguous() for v in vs0)
        h = h0.unsqueeze(1).expand(B, N, -1).reshape(BN, -1)

        plan_steps = max(1, min(int(self.cfg.mpc_stride), L))
        if use_cont:
            sig = float(self.cfg.mpc_cont_sigma)
            v_samp0 = (v_greedy0.unsqueeze(1) + sig * torch.randn(B, N - 1, heads.policy.n_actions, device=dev)).clamp(-1.0, 1.0)
            v_all0 = torch.cat([v_greedy0.unsqueeze(1), v_samp0], dim=1)  # (B, N, A)
            first_acts = torch.zeros(B, N, plan_steps, heads.policy.n_actions, dtype=torch.float32, device=dev)
            first_acts[:, :, 0] = v_all0
        else:
            a_samp0 = heads.policy.sample(
                logits0.unsqueeze(1).expand(B, N - 1, -1).reshape(B * (N - 1), -1),
                greedy=False, temperature=self.cfg.mpc_temp
            ).reshape(B, N - 1, -1)
            a_all0 = torch.cat([a_greedy0.unsqueeze(1), a_samp0], dim=1)  # (B, N, A)
            first_acts = torch.zeros(B, N, plan_steps, heads.policy.n_actions, dtype=torch.long, device=dev)
            first_acts[:, :, 0] = a_all0

        step_1c = torch.full((BN, 1), self.emax, device=dev, dtype=torch.long)
        sig_1c = torch.full((BN, 1), self.ctx_sig, device=dev, dtype=torch.long)
        step_den = torch.full((BN, 1), self.step_e, device=dev, dtype=torch.long)
        sig_dens = [torch.full((BN, 1), sv, device=dev, dtype=torch.long) for sv in self.sig_vals]
        ag_1 = ag_ctx[:, :1].unsqueeze(1).expand(B, N, 1, *ag_ctx.shape[2:]).reshape(BN, 1, *ag_ctx.shape[2:])
        act_1 = torch.zeros(BN, 1, D + 1, device=dev, dtype=torch.float32)

        disc = torch.ones(BN, device=dev, dtype=torch.float32)
        score = torch.zeros(BN, device=dev, dtype=torch.float32)
        alive = torch.ones(BN, device=dev, dtype=torch.float32)
        gamma = float(self.cfg.mpc_gamma)

        with torch.autocast("cuda", torch.bfloat16):
            for k in range(L):
                if use_cont:
                    if k == 0:
                        v_k = v_all0.reshape(BN, -1)
                    else:
                        lg_k = heads.policy.at(h.float(), 0)
                        v_g = heads.policy.expected_action_vector(lg_k).reshape(B, N, -1)
                        if k < int(self.cfg.mpc_sample_steps):
                            v_s = (v_g[:, 1:] + float(self.cfg.mpc_cont_sigma) * torch.randn_like(v_g[:, 1:])).clamp(-1.0, 1.0)
                            v_k = torch.cat([v_g[:, :1], v_s], dim=1).reshape(BN, -1)
                        else:
                            v_k = v_g.reshape(BN, -1)
                        if k < plan_steps:
                            first_acts[:, :, k] = v_k.reshape(B, N, -1)
                    act_1[:, 0, :D] = v_k
                else:
                    if k == 0:
                        a_k = a_all0.reshape(BN, -1)
                    else:
                        lg_k = heads.policy.at(h.float(), 0)
                        a_g = heads.policy.sample(lg_k, greedy=True).reshape(B, N, -1)
                        if k < int(self.cfg.mpc_sample_steps):
                            a_s = heads.policy.sample(lg_k, greedy=False, temperature=self.cfg.mpc_temp).reshape(B, N, -1)
                            a_k = torch.cat([a_g[:, :1], a_s[:, 1:]], dim=1).reshape(BN, -1)
                        else:
                            a_k = a_g.reshape(BN, -1)
                        if k < plan_steps:
                            first_acts[:, :, k] = a_k.reshape(B, N, -1)
                    act_1[:, 0, :D] = heads.policy.action_vector(a_k)
                act_1[:, 0, D] = 0.0

                # K-step shortcut denoising (share initial noise across N candidates per env for variance reduction!)
                z = torch.randn(B, 1, 1, self.n_spatial, self.d_spatial, device=dev, dtype=torch.float32).expand(
                    B, N, 1, self.n_spatial, self.d_spatial).reshape(BN, 1, self.n_spatial, self.d_spatial)
                prop = torch.randn(B, 1, 1, self.d_proprio, device=dev, dtype=torch.float32).expand(
                    B, N, 1, self.d_proprio).reshape(BN, 1, self.d_proprio)
                for i in range(self.K):
                    z1_hat, prop_hat = self._fn_denoise(act_1, step_den, sig_dens[i], z, prop, ks, vs)
                    inv_d = self.d_new / self.denoms[i]
                    z = z + (z1_hat.float() - z) * inv_d
                    prop = prop + (prop_hat.float() - prop) * inv_d

                if self.tau_ctx > 0:
                    z_c = (1.0 - self.tau_ctx) * z + self.tau_ctx * torch.randn_like(z)
                    p_c = (1.0 - self.tau_ctx) * prop + self.tau_ctx * torch.randn_like(prop)
                else:
                    z_c, p_c = z, prop
                h, ks, vs = self._fn_commit(act_1, step_1c, sig_1c, z_c, p_c, ag_1, ks, vs)

                probs = heads.reward.at(h.float(), 0).softmax(-1)
                rew = self.agent.decode_reward(probs)
                score = score + disc * alive * rew
                p_term = (probs * self.agent.term_bin).sum(-1)
                alive = alive * (p_term <= float(self.cfg.mpc_term_prob)).float()
                disc = disc * gamma

            # Bootstrap value at horizon L
            v_L = heads.value.mean(heads.value.at(h.float(), 0))
            score = score + disc * alive * v_L

        J = score.reshape(B, N)
        best_val, best_idx = J.max(dim=1)  # (B,)
        if self.cfg.mpc_margin > 0.0:
            override = (best_val - J[:, 0]) > float(self.cfg.mpc_margin)
            best_idx = torch.where(override, best_idx, torch.zeros_like(best_idx))
        # Gather chosen plan (B, plan_steps, A)
        idx_exp = best_idx.view(B, 1, 1, 1).expand(B, 1, plan_steps, heads.policy.n_actions)
        chosen = first_acts.gather(1, idx_exp).squeeze(1)
        override_frac = float((best_idx > 0).float().mean().item())
        return chosen, logits0, override_frac


def run_multi_gpu(cfg, gpus):
    n_gpu = len(gpus)
    per = (cfg.n + n_gpu - 1) // n_gpu
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="eval_tt_") as td:
        procs, raw_paths = [], []
        done = 0
        for g in gpus:
            m = min(per, cfg.n - done)
            if m <= 0:
                break
            rp = os.path.join(td, f"shard_{g}.json")
            out_s = os.path.join(td, f"out_{g}.json")
            cmd = [
                sys.executable, __file__,
                "--dyn", cfg.dyn, "--data", cfg.data, "--ckpt", cfg.ckpt, "--ckpts", cfg.ckpts,
                "--mode", cfg.mode, "--n", str(m), "--envs", str(min(cfg.envs, m)),
                "--seed", str(cfg.seed + done), "--gpus", g, "--out", out_s,
                "--k_noise", str(cfg.k_noise), "--local_w", str(cfg.local_w),
                "--decode_temp", str(cfg.decode_temp), "--clean_ctx", str(cfg.clean_ctx),
                "--mtp_k", str(cfg.mtp_k), "--mtp_decay", str(cfg.mtp_decay),
                "--mpc_n", str(cfg.mpc_n), "--mpc_horizon", str(cfg.mpc_horizon),
                "--mpc_K", str(cfg.mpc_K), "--mpc_temp", str(cfg.mpc_temp),
                "--mpc_sample_steps", str(cfg.mpc_sample_steps), "--mpc_until", str(cfg.mpc_until),
                "--mpc_stride", str(cfg.mpc_stride), "--mpc_margin", str(cfg.mpc_margin),
                "--mpc_gamma", str(cfg.mpc_gamma), "--mpc_term_prob", str(cfg.mpc_term_prob),
                "--mpc_compile", str(cfg.mpc_compile), "--mpc_cont_sigma", str(cfg.mpc_cont_sigma), "--_save_raw", rp,
            ]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = g
            procs.append(subprocess.Popen(cmd, env=env))
            raw_paths.append(rp)
            done += m
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise SystemExit(rc)
        shards = [json.loads(Path(rp).read_text()) for rp in raw_paths]
        succ = [x for sh in shards for x in sh["succ"]]
        rets = [x for sh in shards for x in sh["rets"]]
        last = [x for sh in shards for x in sh["last"]]
        lens = [x for sh in shards for x in sh["lens"]]
        ms_step = float(np.mean([sh["ms_per_step"] for sh in shards]))
        ov_frac = float(np.mean([sh["override_frac"] for sh in shards]))
        res = summarize(cfg.ckpt, succ, rets, last, lens)
        res["mode"] = cfg.mode
        res["ms_per_step"] = round(ms_step, 2)
        res["override_frac"] = round(ov_frac, 3)
        res["wall_s"] = round(time.time() - t0, 1)
        print(f"{cfg.mode:20s} success {res['success']:.4f} | held9 {res['held_9cm']:.3f} | "
              f"return {res['return']:+.3f} | steps {res['steps']:.1f} (succ {res['steps_success']:.1f}) | "
              f"ms/step {res['ms_per_step']:.1f} | ov {res['override_frac']:.2f} | n={res['n']} | {res['wall_s']:.1f}s",
              flush=True)
        Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(cfg.out, "w"), indent=1)


def run_single(cfg):
    from dreamer4.agent_eval import make_eval_envs
    from dreamer4.train.train_pmpo import load_agent

    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    t0 = time.time()

    ck_list = [c.strip() for c in cfg.ckpts.split(",") if c.strip()] if cfg.mode == "logit_ens" and cfg.ckpts else [cfg.ckpt]
    worlds, agents, policies = [], [], []
    for ck in ck_list:
        w, ag = load_agent(argparse.Namespace(init_from=ck, dyn=cfg.dyn, device="cuda",
                                              reward_decode="mode", compact=0, data=cfg.data), dev)
        worlds.append(w)
        agents.append(ag)
        policies.append(ag.eval_policy())
    world, agent, policy = worlds[0], agents[0], policies[0]
    env = make_eval_envs(world.env_spec, cfg.envs)
    tok, hist, T, B = world.tok, world.tok.history, env.max_steps, env.n

    mpc = DreamerMPC(world, agent, cfg, dev) if cfg.mode == "wm_mpc" else None
    succ, rets, last, lens = [], [], [], []
    step_times, ov_list = [], []
    torch.manual_seed(cfg.seed)

    with torch.no_grad():
        for start in range(0, cfg.n, B):
            m = min(B, cfg.n - start)
            frames, infos = env.reset([cfg.seed + start + i for i in range(B)])
            window = [[f] * hist for f in frames]
            for pol in policies:
                pol.reset_rows(None)
            prev = None
            ret, ln = np.zeros(B), np.zeros(B, np.int64)
            alive, ok, r_last = np.ones(B, bool), np.zeros(B, bool), np.zeros(B)
            # Buffers for MTP temporal ensembling or MPC multi-step plan
            mtp_buf = {}  # t_target -> list of (weight, log_probs (B, A, K))
            mpc_plan = None
            mpc_plan_idx = 0

            for t in range(T):
                z = tok.encode_last(np.stack([np.stack(w[-hist:]) for w in window])).float().to(dev)
                pr = torch.as_tensor(np.stack([world.proprio_from_info(i) for i in infos]),
                                     dtype=torch.float32, device=dev)
                t_act0 = time.perf_counter()
                with torch.autocast("cuda", torch.bfloat16):
                    if cfg.mode == "greedy":
                        a = policy.act(z, pr, greedy=True, prev_action=prev)
                        env_a = policy.env_action(a)
                    elif cfg.mode == "clean_ctx":
                        policy.observe(z, pr, prev)
                        h = policy_h_custom(policy, tau_ctx_override=0.0)
                        logits = policy.heads.policy.at(h, 0)
                        a, env_a = decode_action(policy.heads.policy, logits, local_w=0)
                    elif cfg.mode == "noise_avg":
                        policy.observe(z, pr, prev)
                        hk = policy_h_custom(policy, k_noise=cfg.k_noise)  # (B, K, d)
                        lg_k = policy.heads.policy.at(hk, 0).float()       # (B, K, A*bins)
                        lp_k = policy.heads.policy.dist(lg_k).logits       # (B, K, A, bins)
                        logits = lp_k.mean(dim=1).reshape(B, -1)
                        a, env_a = decode_action(policy.heads.policy, logits, local_w=cfg.local_w,
                                                 decode_temp=cfg.decode_temp)
                    elif cfg.mode in ("local_expect", "local_expect_clean"):
                        policy.observe(z, pr, prev)
                        tau = 0.0 if cfg.mode == "local_expect_clean" else None
                        h = policy_h_custom(policy, tau_ctx_override=tau)
                        logits = policy.heads.policy.at(h, 0)
                        a, env_a = decode_action(policy.heads.policy, logits, local_w=cfg.local_w,
                                                 decode_temp=cfg.decode_temp)
                    elif cfg.mode == "mtp_ens":
                        policy.observe(z, pr, prev)
                        tau = 0.0 if cfg.clean_ctx else None
                        h = policy_h_custom(policy, tau_ctx_override=tau)
                        all_lg = policy.heads.policy(h).float()  # (B, mtp+1, A*bins)
                        max_k = min(cfg.mtp_k, all_lg.shape[1] - 1)
                        for k in range(max_k + 1):
                            lp = policy.heads.policy.dist(all_lg[:, k]).logits  # (B, A, bins)
                            w_k = math.exp(-float(cfg.mtp_decay) * k)
                            mtp_buf.setdefault(t + k, []).append((w_k, lp))
                        items = mtp_buf.pop(t)
                        w_sum = sum(w for w, _ in items)
                        lp_avg = sum(w * lp for w, lp in items) / w_sum
                        logits = lp_avg.reshape(B, -1)
                        a, env_a = decode_action(policy.heads.policy, logits, local_w=cfg.local_w,
                                                 decode_temp=cfg.decode_temp)
                    elif cfg.mode == "logit_ens":
                        lp_sum = None
                        tau = 0.0 if cfg.clean_ctx else None
                        for pol in policies:
                            pol.observe(z, pr, prev)
                            h = policy_h_custom(pol, tau_ctx_override=tau)
                            lp = pol.heads.policy.dist(pol.heads.policy.at(h, 0).float()).logits
                            lp_sum = lp if lp_sum is None else (lp_sum + lp)
                        logits = (lp_sum / len(policies)).reshape(B, -1)
                        a, env_a = decode_action(policy.heads.policy, logits, local_w=cfg.local_w,
                                                 decode_temp=cfg.decode_temp)
                    elif cfg.mode == "wm_mpc":
                        policy.observe(z, pr, prev)
                        use_mpc = (cfg.mpc_until <= 0) or (t < cfg.mpc_until)
                        if use_mpc:
                            if mpc_plan is None or mpc_plan_idx >= mpc_plan.shape[1]:
                                mpc_plan, _, ov = mpc.plan(policy)
                                ov_list.append(ov)
                                mpc_plan_idx = 0
                            step_act = mpc_plan[:, mpc_plan_idx]
                            mpc_plan_idx += 1
                            if float(cfg.mpc_cont_sigma) > 0.0:
                                a = policy.heads.policy.encode(step_act)
                                env_a = step_act.cpu().numpy()
                            else:
                                a = step_act
                                env_a = policy.env_action(a)
                        else:
                            mpc_plan = None
                            tau = 0.0 if cfg.clean_ctx else None
                            h = policy_h_custom(policy, tau_ctx_override=tau)
                            logits = policy.heads.policy.at(h, 0)
                            a, env_a = decode_action(policy.heads.policy, logits, local_w=cfg.local_w,
                                                     decode_temp=cfg.decode_temp)
                torch.cuda.synchronize()
                step_times.append((time.perf_counter() - t_act0) * 1000.0)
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

    env.close()
    ms_per_step = float(np.median(step_times)) if step_times else 0.0
    ov_frac = float(np.mean(ov_list)) if ov_list else 0.0
    if cfg._save_raw:
        json.dump({"succ": succ, "rets": rets, "last": last, "lens": lens,
                   "ms_per_step": ms_per_step, "override_frac": ov_frac}, open(cfg._save_raw, "w"))
    else:
        res = summarize(cfg.ckpt, succ, rets, last, lens)
        res["mode"] = cfg.mode
        res["ms_per_step"] = round(ms_per_step, 2)
        res["override_frac"] = round(ov_frac, 3)
        res["wall_s"] = round(time.time() - t0, 1)
        print(f"{cfg.mode:20s} success {res['success']:.4f} | held9 {res['held_9cm']:.3f} | "
              f"return {res['return']:+.3f} | steps {res['steps']:.1f} (succ {res['steps_success']:.1f}) | "
              f"ms/step {res['ms_per_step']:.1f} | ov {res['override_frac']:.2f} | n={res['n']} | {res['wall_s']:.1f}s",
              flush=True)
        Path(cfg.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(cfg.out, "w"), indent=1)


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
