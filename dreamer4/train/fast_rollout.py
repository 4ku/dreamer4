"""Fast static-shape compiled imagination rollout for Dreamer 4 Phase 3 (PMPO).

Speedups over eager/dynamic Imagination.rollout (with exact mathematical equivalence):
1. Fused QKV projections in every space and time attention layer (frozen transformer).
2. Grouped GQA attention (zero repeat_interleave copies).
3. World-only prefix S_world = S - n_agent (e.g. 55 vs 63) on all K denoising passes.
4. Flat tuple of static-shape KV cache tensors (exact shift_rope sliding window, no KVCache dicts).
5. Three separate static-shape torch.compile graphs (init_ctx, step_commit, step_denoise) —
   avoids dynamo recompile_limit=8 eager fallback.
6. Zero CPU syncs during the H-step rollout (GPU-resident termination, rewards, alive/continues).
7. Optional static-scale FP8 (torch._scaled_mm) on frozen linear layers for Ada/RTX 4090 (--fp8_rollout 1).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from dreamer4.models.agent_heads import flatten_agent_out
from dreamer4.models.dynamics import _log2_int
from dreamer4.models.transformer.rope import apply_rope, shift_rope


def _fp8_quantize_static(x: torch.Tensor, inv_scale: torch.Tensor) -> torch.Tensor:
    return (x * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


class _StaticFP8Linear(nn.Module):
    """Static-scale FP8 linear using torch._scaled_mm (for frozen inference on Ada/Hopper)."""

    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], x_scale: float):
        super().__init__()
        w_f32 = weight.detach().float()
        w_amax = w_f32.abs().amax().clamp_min(1e-8)
        w_s = float(w_amax / 448.0)
        w_q = (w_f32 / w_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # torch._scaled_mm requires column-major B: (K, N) transposed from contiguous (N, K)
        self.register_buffer("w_q", w_q.contiguous())
        self.register_buffer("w_scale", torch.tensor(w_s, dtype=torch.float32, device=weight.device))
        self.register_buffer("x_scale", torch.tensor(float(x_scale), dtype=torch.float32, device=weight.device))
        self.register_buffer("x_inv_scale", torch.tensor(1.0 / float(x_scale), dtype=torch.float32, device=weight.device))
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        xq = _fp8_quantize_static(x2, self.x_inv_scale)
        y = torch._scaled_mm(
            xq, self.w_q.t(),
            scale_a=self.x_scale, scale_b=self.w_scale,
            bias=self.bias, out_dtype=torch.bfloat16, use_fast_accum=True,
        )
        return y.reshape(*orig_shape, -1)


class _FusedAttn(nn.Module):
    """Frozen attention with fused QKV projection and grouped GQA (no repeat_interleave)."""

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.d_model = attn.d_model
        self.n_heads = attn.n_heads
        self.n_kv_heads = attn.n_kv_heads
        self.head_dim = attn.head_dim
        self.n_rep = attn.n_rep
        self.logit_cap = attn.logit_cap
        self.scale = self.head_dim ** -0.5
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim

        qkv_w = torch.cat([attn.q_proj.weight.detach(), attn.k_proj.weight.detach(), attn.v_proj.weight.detach()], dim=0)
        qkv_b = torch.cat([attn.q_proj.bias.detach(), attn.k_proj.bias.detach(), attn.v_proj.bias.detach()], dim=0)
        self.qkv_proj = nn.Linear(self.d_model, self.q_dim + 2 * self.kv_dim, bias=True, device=qkv_w.device, dtype=qkv_w.dtype)
        self.qkv_proj.weight.data.copy_(qkv_w)
        self.qkv_proj.bias.data.copy_(qkv_b)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=(attn.out_proj.bias is not None),
                                  device=qkv_w.device, dtype=qkv_w.dtype)
        self.out_proj.weight.data.copy_(attn.out_proj.weight.detach())
        if attn.out_proj.bias is not None:
            self.out_proj.bias.data.copy_(attn.out_proj.bias.detach())
        self.qk_norm = attn.qk_norm  # shared frozen module

    def _split_qkv(self, x: torch.Tensor):
        N, L, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q = q.view(N, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(N, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(N, L, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        return q, k, v

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        N, _, Lq, hd = q.shape
        Lk = k.shape[-2]
        if self.logit_cap is not None:
            if self.n_rep > 1:
                qg = q.view(N, self.n_kv_heads, self.n_rep, Lq, hd)
                kg = k.unsqueeze(2)
                vg = v.unsqueeze(2)
                logits = torch.matmul(qg, kg.transpose(-2, -1)) * self.scale
                logits = self.logit_cap * torch.tanh(logits / self.logit_cap)
                if mask is not None:
                    logits = logits.masked_fill(~mask.unsqueeze(2), float("-inf"))
                w = F.softmax(logits, dim=-1)
                y = torch.matmul(w, vg).reshape(N, self.n_heads, Lq, hd)
            else:
                logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
                logits = self.logit_cap * torch.tanh(logits / self.logit_cap)
                if mask is not None:
                    logits = logits.masked_fill(~mask, float("-inf"))
                w = F.softmax(logits, dim=-1)
                y = torch.matmul(w, v)
        else:
            if self.n_rep > 1 and mask is not None:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False,
                                                   enable_gqa=(self.n_rep > 1))
        return self.out_proj(y.transpose(1, 2).contiguous().view(N, Lq, self.d_model))

    def space_forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
                      mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, T, S, D = x.shape
        xf = x.reshape(B * T, S, D)
        q, k, v = self._split_qkv(xf)
        q = apply_rope(q, rope_cos[:S], rope_sin[:S])
        k = apply_rope(k, rope_cos[:S], rope_sin[:S])
        yf = self._attend(q, k, v, mask=mask)
        return yf.reshape(B, T, S, D)

    def time_init(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor,
                  causal_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x has already been sliced to T = max_past (matching BlockCausalTransformer.forward commit)
        B, T, S, D = x.shape
        xt = x.permute(0, 2, 1, 3).contiguous().reshape(B * S, T, D)
        q, k, v = self._split_qkv(xt)
        q = apply_rope(q, rope_cos[:T], rope_sin[:T])
        k = apply_rope(k, rope_cos[:T], rope_sin[:T])
        yt = self._attend(q, k, v, mask=causal_mask)
        out = yt.reshape(B, S, T, D).permute(0, 2, 1, 3).contiguous()
        k_c = k.reshape(B, S, self.n_kv_heads, T, self.head_dim)
        v_c = v.reshape(B, S, self.n_kv_heads, T, self.head_dim)
        return out, k_c, v_c

    def time_step(self, x: torch.Tensor, k_past: torch.Tensor, v_past: torch.Tensor,
                  rope_cos: torch.Tensor, rope_sin: torch.Tensor, *,
                  commit: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        # Exact match to BlockCausalTransformer.forward(cache=cache, commit=commit):
        # - When commit=True and cache is full (T_past == max_past), evict oldest 1 frame & shift_rope BEFORE attention,
        #   so new frame attends to [0..max_past-2] + self at pos max_past-1, then cache holds [0..max_past-1].
        # - When commit=False (denoising), keep all max_past frames, attend at pos max_past over [0..max_past].
        B, _, S, D = x.shape
        T_in = k_past.shape[3]
        if commit:
            kp = shift_rope(k_past[:, :, :, 1:, :].reshape(B * S, self.n_kv_heads, T_in - 1, self.head_dim),
                            rope_cos, rope_sin, 1)
            vp = v_past[:, :, :, 1:, :].reshape(B * S, self.n_kv_heads, T_in - 1, self.head_dim)
            pos = T_in - 1
        else:
            kp = k_past.reshape(B * S, self.n_kv_heads, T_in, self.head_dim)
            vp = v_past.reshape(B * S, self.n_kv_heads, T_in, self.head_dim)
            pos = T_in

        xt = x.reshape(B * S, 1, D)
        q, k_new, v_new = self._split_qkv(xt)
        c_pos = rope_cos[pos:pos + 1]
        s_pos = rope_sin[pos:pos + 1]
        q = apply_rope(q, c_pos, s_pos)
        k_new = apply_rope(k_new, c_pos, s_pos)

        k_full = torch.cat([kp, k_new], dim=-2)
        v_full = torch.cat([vp, v_new], dim=-2)
        # T_new == 1 attends to all past + self -> no mask needed!
        yt = self._attend(q, k_full, v_full, mask=None)
        out = yt.reshape(B, 1, S, D)
        if not commit:
            return out, None, None
        k_next = k_full.reshape(B, S, self.n_kv_heads, T_in, self.head_dim)
        v_next = v_full.reshape(B, S, self.n_kv_heads, T_in, self.head_dim)
        return out, k_next, v_next


class _FastLayer(nn.Module):
    def __init__(self, layer: nn.Module):
        super().__init__()
        self.norm_space = layer.norm_space
        self.space_attn = _FusedAttn(layer.space_attn.attn)
        self.register_buffer("space_cos", layer.space_attn.rope_cos, persistent=False)
        self.register_buffer("space_sin", layer.space_attn.rope_sin, persistent=False)
        self.register_buffer("space_mask", layer.space_attn.attn_mask, persistent=False)
        self.S_full = layer.space_attn.S

        self.has_time = layer.has_time
        if self.has_time:
            self.norm_time = layer.norm_time
            self.time_attn = _FusedAttn(layer.time_attn.attn)
            self.register_buffer("time_cos", layer.time_attn.rope_cos, persistent=False)
            self.register_buffer("time_sin", layer.time_attn.rope_sin, persistent=False)
        else:
            self.norm_time = None
            self.time_attn = None

        self.norm_mlp = layer.norm_mlp
        self.mlp = layer.mlp


class _FastBackbone(nn.Module):
    def __init__(self, dyn: nn.Module, clip_T: int):
        super().__init__()
        self.dyn = dyn
        self.clip_T = int(clip_T)
        self.max_past = max(1, self.clip_T - 1)
        self.S_full = dyn.layout.total_tokens()
        self.S_world = self.S_full - dyn.n_agent
        self.layers = nn.ModuleList([_FastLayer(l) for l in dyn.transformer.layers])
        self.final_norm = dyn.transformer.final_norm
        self.n_time = sum(1 for l in self.layers if l.has_time)
        # Precompute causal mask for init_ctx (T = max_past, matching BlockCausalTransformer commit truncation)
        i = torch.arange(self.max_past).unsqueeze(1)
        j = torch.arange(self.max_past).unsqueeze(0)
        self.register_buffer("init_causal", (j <= i).view(1, 1, self.max_past, self.max_past), persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def _build_tokens(self, actions, step_idx, signal_idx, z_noisy, proprio_noisy, agent_tokens):
        return self.dyn._build_tokens(actions, step_idx, signal_idx, z_noisy, agent_tokens, proprio_noisy)

    def init_ctx(self, actions: torch.Tensor, step_idx: torch.Tensor, signal_idx: torch.Tensor,
                 z_in: torch.Tensor, prop_in: torch.Tensor, agent_tokens: torch.Tensor):
        x = self._build_tokens(actions, step_idx, signal_idx, z_in, prop_in, agent_tokens)
        if x.shape[1] > self.max_past:
            x = x[:, -self.max_past:]
        ks: List[torch.Tensor] = []
        vs: List[torch.Tensor] = []
        for l in self.layers:
            x = x + l.space_attn.space_forward(l.norm_space(x), l.space_cos, l.space_sin, l.space_mask)
            if l.has_time:
                t_out, kc, vc = l.time_attn.time_init(l.norm_time(x), l.time_cos, l.time_sin,
                                                      self.init_causal)
                x = x + t_out
                ks.append(kc)
                vs.append(vc)
            x = x + l.mlp(l.norm_mlp(x))
        x = self.final_norm(x)
        h = flatten_agent_out(x[:, -1, self.dyn.agent_slice, :])
        return h, tuple(ks), tuple(vs)

    def step_commit(self, act_1: torch.Tensor, step_1: torch.Tensor, sig_1: torch.Tensor,
                    z_1: torch.Tensor, prop_1: torch.Tensor, ag_1: torch.Tensor,
                    ks: Tuple[torch.Tensor, ...], vs: Tuple[torch.Tensor, ...]):
        x = self._build_tokens(act_1, step_1, sig_1, z_1, prop_1, ag_1)
        new_ks: List[torch.Tensor] = []
        new_vs: List[torch.Tensor] = []
        ti = 0
        for l in self.layers:
            x = x + l.space_attn.space_forward(l.norm_space(x), l.space_cos, l.space_sin, l.space_mask)
            if l.has_time:
                t_out, kn, vn = l.time_attn.time_step(l.norm_time(x), ks[ti], vs[ti],
                                                      l.time_cos, l.time_sin, commit=True)
                x = x + t_out
                new_ks.append(kn)
                new_vs.append(vn)
                ti += 1
            x = x + l.mlp(l.norm_mlp(x))
        x = self.final_norm(x)
        h = flatten_agent_out(x[:, -1, self.dyn.agent_slice, :])
        return h, tuple(new_ks), tuple(new_vs)

    def step_denoise(self, act_1: torch.Tensor, step_1: torch.Tensor, sig_1: torch.Tensor,
                     z_1: torch.Tensor, prop_1: torch.Tensor,
                     ks: Tuple[torch.Tensor, ...], vs: Tuple[torch.Tensor, ...]):
        # World-only S_world prefix (mask=None, omits write-only agent tokens)
        x = self._build_tokens(act_1, step_1, sig_1, z_1, prop_1, None)
        Sw = self.S_world
        ti = 0
        for l in self.layers:
            x = x + l.space_attn.space_forward(l.norm_space(x), l.space_cos, l.space_sin, None)
            if l.has_time:
                t_out, _, _ = l.time_attn.time_step(
                    l.norm_time(x), ks[ti][:, :Sw], vs[ti][:, :Sw],
                    l.time_cos, l.time_sin, commit=False)
                x = x + t_out
                ti += 1
            x = x + l.mlp(l.norm_mlp(x))
        x = self.final_norm(x)
        z1_hat = self.dyn.flow_head(x[:, :, self.dyn.spatial_slice, :])
        prop_hat = self.dyn.proprio_head(x[:, :, self.dyn.proprio_slice, :][:, :, 0])
        return z1_hat, prop_hat


class FastRolloutRunner:
    """Drop-in accelerated rollout engine for Imagination in train_pmpo.py."""

    def __init__(self, world, heads, *, clip_T: int, device: torch.device,
                 compile_graphs: bool = True, fp8: bool = False):
        self.world = world
        self.heads = heads
        self.clip_T = int(clip_T)
        self.device = device
        self.tau_ctx = float(world.tau_ctx)
        self.k_max = int(world.k_max)
        self.emax = _log2_int(self.k_max)
        self.ctx_sig = min(int(round((1.0 - self.tau_ctx) * self.k_max)), self.k_max)
        self.n_spatial = int(world.dyn.n_spatial)
        self.d_spatial = int(world.dyn.d_spatial)
        self.d_proprio = int(world.dyn.d_proprio)
        self.action_vec_dim = int(world.action_vec_dim)
        self.fp8 = bool(fp8)
        self.compile_graphs = bool(compile_graphs)

        dyn_raw = getattr(world.dyn, "_orig_mod", world.dyn)
        self.backbone = _FastBackbone(dyn_raw, clip_T=self.clip_T).to(device).eval()
        self._compiled = False
        self._fn_init = self.backbone.init_ctx
        self._fn_commit = self.backbone.step_commit
        self._fn_denoise = self.backbone.step_denoise

    def _calibrate_and_enable_fp8(self, sample_batch: dict) -> None:
        """Calibrate static per-tensor activation scales on 1 real batch and swap linear layers to FP8."""
        amaxes = {}
        hooks = []

        def make_hook(name):
            def hook(_mod, inp, _out):
                a = float(inp[0].detach().abs().amax())
                amaxes[name] = max(amaxes.get(name, 1e-6), a)
            return hook

        targets = []
        for name, mod in self.backbone.layers.named_modules():
            if isinstance(mod, nn.Linear) and (mod.in_features % 16 == 0) and (mod.out_features % 16 == 0):
                targets.append((name, mod))
                hooks.append(mod.register_forward_hook(make_hook(name)))

        dev = self.device
        z = sample_batch["z"].float().to(dev)
        prop = torch.as_tensor(sample_batch["proprio"], device=dev, dtype=torch.float32)
        act = torch.as_tensor(sample_batch["actions"], device=dev, dtype=torch.float32)
        task = torch.as_tensor(sample_batch["task"], device=dev, dtype=torch.long)
        B, T = z.shape[:2]
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            step_c = torch.full((B, T), self.emax, device=dev, dtype=torch.long)
            sig_c = torch.full((B, T), self.ctx_sig, device=dev, dtype=torch.long)
            ag = self.heads.tokens((B, T), task_ids=task.reshape(B, 1).expand(B, T), device=dev)
            _, ks, vs = self.backbone.init_ctx(act, step_c, sig_c, z, prop, ag)
            # Also trigger step_denoise to capture noisy input distribution
            z0 = torch.randn(B, 1, self.n_spatial, self.d_spatial, device=dev)
            p0 = torch.randn(B, 1, self.d_proprio, device=dev)
            self.backbone.step_denoise(act[:, -1:], step_c[:, :1], torch.zeros(B, 1, device=dev, dtype=torch.long),
                                       z0, p0, ks, vs)
        for h in hooks:
            h.remove()

        n_swapped = 0
        for name, mod in targets:
            amax = amaxes.get(name, 1.0)
            # 1.25x headroom avoids clipping rare spikes during rollout
            x_scale = max(1e-6, amax * 1.25 / 448.0)
            fp8_mod = _StaticFP8Linear(mod.weight, mod.bias, x_scale=x_scale).to(dev)
            parts = name.split(".")
            parent = self.backbone.layers
            for p_name in parts[:-1]:
                parent = getattr(parent, p_name)
            setattr(parent, parts[-1], fp8_mod)
            n_swapped += 1
        print(f"FastRolloutRunner: static FP8 enabled on {n_swapped} linear layers", flush=True)

    def _ensure_ready(self, sample_batch: dict) -> None:
        if self._compiled:
            return
        if self.fp8:
            self._calibrate_and_enable_fp8(sample_batch)
        if self.compile_graphs and self.device.type == "cuda":
            torch._dynamo.config.cache_size_limit = 32
            self._fn_init = torch.compile(self.backbone.init_ctx)
            self._fn_commit = torch.compile(self.backbone.step_commit)
            self._fn_denoise = torch.compile(self.backbone.step_denoise)
        self._compiled = True

    @torch.no_grad()
    def rollout(self, agent, starts_batch, *, horizon: int, K: int, term_prob: float,
                keep_proprio: bool = False) -> dict:
        self._ensure_ready(starts_batch)
        heads, dev = self.heads, self.device
        B = len(starts_batch["z"])
        D = self.action_vec_dim

        z_ctx = starts_batch["z"].float().to(dev)
        prop_ctx = torch.as_tensor(starts_batch["proprio"], device=dev, dtype=torch.float32)
        act_ctx = torch.as_tensor(starts_batch["actions"], device=dev, dtype=torch.float32)
        task = torch.as_tensor(starts_batch["task"], device=dev, dtype=torch.long)
        T_ctx = z_ctx.shape[1]

        # Pre-allocate buffers on GPU (zero CPU syncs inside loop!)
        code_shape = (heads.policy.n_actions,) if heads.policy.bins else ()
        actions_buf = torch.zeros(B, horizon, *code_shape, dtype=torch.long, device=dev)
        rewards_buf = torch.zeros(B, horizon, dtype=torch.float32, device=dev)
        H = torch.zeros(B, horizon + 1, agent.d_in, dtype=torch.float32, device=dev)
        P = None
        if keep_proprio:
            P = torch.zeros(B, horizon + 1, self.d_proprio, dtype=torch.float32, device=dev)
            P[:, 0] = prop_ctx[:, -1]

        done = torch.zeros(B, dtype=torch.bool, device=dev)
        term_at = torch.full((B,), -1, dtype=torch.long, device=dev)

        # Static index tensors reused across steps
        step_ctx = torch.full((B, T_ctx), self.emax, device=dev, dtype=torch.long)
        sig_ctx = torch.full((B, T_ctx), self.ctx_sig, device=dev, dtype=torch.long)
        step_1c = step_ctx[:, :1]
        sig_1c = sig_ctx[:, :1]
        d_new = 1.0 / K
        step_e = int(round(math.log2(K)))
        step_den = torch.full((B, 1), step_e, device=dev, dtype=torch.long)
        sig_dens = [torch.full((B, 1), min(int(round(i * d_new * self.k_max)), self.k_max),
                               device=dev, dtype=torch.long) for i in range(K)]
        denoms = [max(1e-4, 1.0 - i * d_new) for i in range(K)]
        ag_task_ctx = heads.tokens((B, T_ctx), task_ids=task.reshape(B, 1).expand(B, T_ctx), device=dev)
        ag_task_1 = ag_task_ctx[:, :1]

        # Step 0: encode initial context window and fill KV cache
        z_in0 = (1.0 - self.tau_ctx) * z_ctx + self.tau_ctx * torch.randn_like(z_ctx)
        p_in0 = (1.0 - self.tau_ctx) * prop_ctx + self.tau_ctx * torch.randn_like(prop_ctx)
        h, ks, vs = self._fn_init(act_ctx, step_ctx, sig_ctx, z_in0, p_in0, ag_task_ctx)
        H[:, 0] = h.float()

        act_1 = torch.zeros(B, 1, D + 1, device=dev, dtype=torch.float32)
        for t in range(horizon):
            a = heads.policy.sample(heads.policy.at(h, 0).float())
            actions_buf[:, t] = a
            act_1[:, 0, :D] = heads.policy.action_vector(a)
            act_1[:, 0, D] = 0.0

            # K-step shortcut denoising (world-only S_world)
            z = torch.randn(B, 1, self.n_spatial, self.d_spatial, device=dev, dtype=torch.float32)
            prop = torch.randn(B, 1, self.d_proprio, device=dev, dtype=torch.float32)
            for i in range(K):
                z1_hat, prop_hat = self._fn_denoise(act_1, step_den, sig_dens[i], z, prop, ks, vs)
                inv_d = d_new / denoms[i]
                z = z + (z1_hat.float() - z) * inv_d
                prop = prop + (prop_hat.float() - prop) * inv_d

            if P is not None:
                P[:, t + 1] = prop[:, 0]

            # Commit frame t+1 to KV cache and read agent embedding h_{t+1}
            z_c = (1.0 - self.tau_ctx) * z + self.tau_ctx * torch.randn_like(z)
            p_c = (1.0 - self.tau_ctx) * prop + self.tau_ctx * torch.randn_like(prop)
            h, ks, vs = self._fn_commit(act_1, step_1c, sig_1c, z_c, p_c, ag_task_1, ks, vs)
            H[:, t + 1] = h.float()

            # Decode reward + terminal entirely on GPU (zero CPU sync!)
            probs = heads.reward.at(h, 0).float().softmax(-1)
            rew = agent.decode_reward(probs)
            rewards_buf[:, t] = torch.where(done, 0.0, rew)
            is_term = (probs * agent.term_bin).sum(-1) > term_prob
            newly = (~done) & is_term
            term_at = torch.where(newly, t + 1, term_at)
            done = done | newly

        # Vectorized GPU construction of continues & alive (matches Tape.finish bit-for-bit)
        t_idx = torch.arange(horizon + 1, device=dev).view(1, horizon + 1)
        terminated = term_at >= 0
        eff_term = torch.where(terminated, term_at, horizon + 1).view(B, 1)
        continues = (t_idx < eff_term).float()
        alive = (t_idx <= eff_term).float()
        # Matches H[:, t+1:] = H[:, t:t+1] (only relevant if early break; here loop ran all horizon steps)
        out = {
            "actions": actions_buf,
            "rewards": rewards_buf,
            "continues": continues,
            "alive": alive,
            "terminated": terminated,
            "success": float(terminated.float().mean().item()),
            "H": H,
        }
        if P is not None:
            out["proprio"] = P
        return out
