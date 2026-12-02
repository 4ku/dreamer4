"""Shared speed and 2-GPU DDP helpers for Dreamer 4 phase 2 (train_heads) and phase 3 (train_pmpo)."""
from __future__ import annotations

import datetime
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist


def unwrap_model(m: torch.nn.Module) -> torch.nn.Module:
    """Strip torch.compile (_orig_mod) and DDP (module) wrappers before saving checkpoints."""
    while hasattr(m, "module") or hasattr(m, "_orig_mod"):
        m = getattr(m, "module", getattr(m, "_orig_mod", m))
    return m


def init_dist(timeout_minutes: int = 60) -> Tuple[int, int, int]:
    """Initialize NCCL process group when launched under torchrun (WORLD_SIZE > 1)."""
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    if ws <= 1:
        return 0, 0, 1
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=timeout_minutes))
    return rank, local_rank, ws


def cleanup_dist() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


@torch.no_grad()
def broadcast_modules(modules: Sequence[torch.nn.Module], src: int = 0) -> None:
    if not dist.is_initialized():
        return
    for m in modules:
        u = unwrap_model(m)
        for p in u.parameters():
            dist.broadcast(p.data, src=src)
        for b in u.buffers():
            dist.broadcast(b.data, src=src)


@torch.no_grad()
def allreduce_grads(params: Sequence[torch.nn.Parameter], world_size: int) -> None:
    """Single coalesced NCCL all-reduce averaging parameter gradients across ranks.

    Uses bf16 transport on CUDA by default (D4_BF16_ALLREDUCE=0 for fp32) to halve PCIe traffic.
    """
    if world_size <= 1 or not dist.is_initialized():
        return
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    use_bf16 = (grads[0].is_cuda and os.environ.get("D4_BF16_ALLREDUCE", "1") != "0")
    flat = torch.cat([g.reshape(-1) for g in grads])
    if use_bf16:
        buf = flat.to(torch.bfloat16)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        buf.mul_(1.0 / world_size)
        flat = buf.to(flat.dtype)
    else:
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.mul_(1.0 / world_size)
    off = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[off:off + n].view_as(g))
        off += n


@torch.no_grad()
def sync_combiner(combiner, world_size: int) -> None:
    """Keep LossCombiner RMS normalizer buffers aligned across DDP ranks (zero CPU sync)."""
    if world_size <= 1 or not dist.is_initialized() or combiner.normalizer is None:
        return
    n = combiner.normalizer
    dist.all_reduce(n.rms_ema, op=dist.ReduceOp.SUM)
    n.rms_ema.mul_(1.0 / world_size)
    dist.all_reduce(n.rms_peak, op=dist.ReduceOp.MAX)


class FastEpisodeStore:
    """Contiguous GPU-resident store of encoded episodes for ~20x faster clip & window sampling.

    Matches ``sample_clips`` and ``sample_windows`` semantics exactly (same left-padding, action
    alignment with start flag, valid masks, rewards, returns, d_prop, task ids, and terminal rule).
    """

    def __init__(self, episodes: List[dict], n_train: int, device: torch.device,
                 *, drop_source_z: bool = False):
        self.device = device
        self.n_train = int(n_train)
        self.n_total = len(episodes)
        z_l, prop_l, act_l, rew_l, ret_l = [], [], [], [], []
        ep_len, ep_n_act, ep_off, ep_task, ep_term = [], [], [], [], []
        off = 0
        for e in episodes:
            n = int(e["z"].shape[0])
            z_l.append(e["z"].to(device, non_blocking=True))
            prop_l.append(np.asarray(e["proprio"][:n], np.float32))
            d_act = int(e["actions"].shape[-1])
            n_act = int(len(e["actions"]))
            a = np.zeros((n, d_act), np.float32)
            a[:min(n_act, n)] = e["actions"][:min(n_act, n)]
            act_l.append(a)
            r = np.zeros(n, np.float32)
            if "rewards" in e:
                nr = min(len(e["rewards"]), n)
                r[:nr] = e["rewards"][:nr]
            rew_l.append(r)
            if "ret" in e:
                ret_l.append(np.asarray(e["ret"][:n], np.float32))
            else:
                ret_l.append(np.zeros(n, np.float32))
            ep_len.append(n)
            ep_n_act.append(n_act)
            ep_off.append(off)
            ep_task.append(int(e.get("meta", {}).get("task", 0)))
            ended = bool("terminals" in e and len(e["terminals"]) and e["terminals"][-1])
            ep_term.append(ended)
            off += n

        self.z = torch.cat(z_l, dim=0)  # (N_frames, Nz, Dz) fp16 on GPU
        del z_l
        if drop_source_z:
            for e in episodes:
                e["z"] = None
        self.prop = torch.as_tensor(np.concatenate(prop_l, 0), device=device)
        self.act = torch.as_tensor(np.concatenate(act_l, 0), device=device)
        self.rew = torch.as_tensor(np.concatenate(rew_l, 0), device=device)
        self.ret = torch.as_tensor(np.concatenate(ret_l, 0), device=device)
        self.ep_len = torch.as_tensor(ep_len, device=device, dtype=torch.long)
        self.ep_n_act = torch.as_tensor(ep_n_act, device=device, dtype=torch.long)
        self.ep_off = torch.as_tensor(ep_off, device=device, dtype=torch.long)
        self.ep_task = torch.as_tensor(ep_task, device=device, dtype=torch.long)
        self.ep_term = torch.as_tensor(ep_term, device=device, dtype=torch.bool)
        self.d_act = int(self.act.shape[-1])
        self._win_cache: Dict[Tuple[int, bool], Tuple[torch.Tensor, Optional[torch.Tensor]]] = {}

        # Per-frame activity score (proprio velocity + |reward|) for motion-biased window sampling.
        # 100% real-robot applicable: avoids wasting 60% of failed-episode updates on frozen idle arms.
        N_all = int(self.prop.shape[0])
        dp = torch.zeros(N_all, device=device, dtype=torch.float32)
        if N_all > 1:
            dp[:-1] = (self.prop[1:] - self.prop[:-1]).norm(dim=-1)
            # Zero out cross-episode boundary deltas
            ep_ends = (self.ep_off + self.ep_len - 1).clamp(max=N_all - 1)
            dp[ep_ends] = 0.0
        mean_dp = dp[dp > 1e-6].mean().clamp_min(1e-6) if (dp > 1e-6).any() else torch.tensor(1.0, device=device)
        frame_act = 0.2 + (dp / mean_dp).clamp(max=5.0) + 3.0 * self.rew.abs().clamp(max=2.0)
        # Global 1D prefix sum (float64 for numerical precision over >1M frames)
        self.act_cdf = torch.zeros(N_all + 1, device=device, dtype=torch.float64)
        self.act_cdf[1:] = torch.cumsum(frame_act.double(), dim=0)

    def prepare_ids(self, ids: Sequence[int], p: Optional[np.ndarray] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        ids_t = torch.as_tensor(np.asarray(ids, np.int64), device=self.device, dtype=torch.long)
        p_t = None
        if p is not None:
            pw = torch.as_tensor(np.asarray(p, np.float64), device=self.device, dtype=torch.float32)
            p_t = pw / pw.sum().clamp_min(1e-12)
        return ids_t, p_t

    def sample_clips_from_idx_ends(self, idx: torch.Tensor, ends: torch.Tensor, T: int) -> Dict[str, torch.Tensor]:
        B = int(idx.shape[0])
        nf = self.ep_len[idx]                                              # (B,)
        n_act = self.ep_n_act[idx].view(B, 1)                              # (B, 1)
        off = self.ep_off[idx]                                             # (B,)
        offs = torch.arange(-(T - 1), 1, device=self.device).view(1, T)
        s = (ends.view(B, 1) + offs).clamp(min=0)                          # (B, T) local
        g = off.view(B, 1) + s                                             # (B, T) global
        fresh = torch.ones((B, T), dtype=torch.bool, device=self.device)
        fresh[:, 1:] = s[:, 1:] != s[:, :-1]

        z = self.z[g].float()
        prop = self.prop[g]
        D = self.d_act
        actions = torch.zeros(B, T, D + 1, device=self.device)
        actions[:, 0, D] = 1.0
        g_prev = (g - 1).clamp(min=0)
        f1 = fresh[:, 1:]
        actions[:, 1:, :D] = torch.where(f1.unsqueeze(-1), self.act[g_prev[:, 1:]], 0.0)
        actions[:, 1:, D] = (~f1).float()

        act_here = s < n_act
        valid_a = (act_here & fresh).float()
        s_clamped = torch.minimum(s, (n_act - 1).clamp(min=0))
        g_act = off.view(B, 1) + s_clamped
        a_vec = torch.where(act_here.unsqueeze(-1), self.act[g_act], 0.0)
        s_nxt = torch.minimum(s + 1, torch.minimum(n_act, nf.view(B, 1) - 1))
        g_nxt = off.view(B, 1) + s_nxt
        d_prop = torch.where(act_here.unsqueeze(-1), self.prop[g_nxt] - prop, 0.0)

        rew_here = (s >= 1) & ((s - 1) < n_act)
        s_rew = (s - 1).clamp(min=0)
        g_rew = off.view(B, 1) + s_rew
        reward = torch.where(rew_here, self.rew[g_rew], 0.0)
        valid_r = (rew_here & fresh).float()
        ret = self.ret[g]
        return {
            "z": z, "proprio": prop, "actions": actions,
            "valid_a": valid_a, "reward": reward, "valid_r": valid_r,
            "task": self.ep_task[idx], "ret": ret, "valid_v": fresh.float(),
            "a_vec": a_vec, "d_prop": d_prop,
        }

    def sample_clips(self, ids_t: torch.Tensor, B: int, T: int, p_t: Optional[torch.Tensor] = None,
                     max_t: int = 0, early_frac: float = 0.0) -> Dict[str, torch.Tensor]:
        if p_t is not None:
            sel = torch.multinomial(p_t, B, replacement=True)
            idx = ids_t[sel]
        else:
            idx = ids_t[torch.randint(0, len(ids_t), (B,), device=self.device)]
        nf = self.ep_len[idx]
        if max_t > 0 and early_frac > 0.0:
            hi_e = nf.clamp(max=int(max_t) + 1)
            ends_e = (torch.rand(B, device=self.device) * hi_e.float()).long().clamp(max=nf - 1)
            if early_frac >= 1.0:
                ends = ends_e
            else:
                ends_u = (torch.rand(B, device=self.device) * nf.float()).long().clamp(max=nf - 1)
                use_e = torch.rand(B, device=self.device) < float(early_frac)
                ends = torch.where(use_e, ends_e, ends_u)
        elif max_t > 0:
            hi = nf.clamp(max=int(max_t) + 1)
            ends = (torch.rand(B, device=self.device) * hi.float()).long().clamp(max=nf - 1)
        else:
            ends = (torch.rand(B, device=self.device) * nf.float()).long().clamp(max=nf - 1)
        return self.sample_clips_from_idx_ends(idx, ends, T)

    def prepare_windows(self, T: int, skip_terminal: bool, weights: Optional[np.ndarray]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        key = (int(T), bool(skip_terminal))
        if key not in self._win_cache:
            len_tr = self.ep_len[:self.n_train]
            term_tr = self.ep_term[:self.n_train]
            eff_len = len_tr - (term_tr.long() if skip_terminal else 0)
            keep = torch.nonzero(eff_len >= T, as_tuple=False).reshape(-1)
            if len(keep) == 0:
                raise ValueError(f"no episode has >= {T} frames")
            p_t = None
            if weights is not None:
                w_all = torch.as_tensor(np.asarray(weights, np.float64), device=self.device, dtype=torch.float32)
                p_t = w_all[keep]
                p_t = p_t / p_t.sum().clamp_min(1e-12)
            self._win_cache[key] = (keep, p_t)
        return self._win_cache[key]

    def sample_windows(self, B: int, T: int, *, skip_terminal: bool = False,
                       weights: Optional[np.ndarray] = None,
                       motion_bias: float = 0.0) -> Dict[str, torch.Tensor]:
        keep, p_t = self.prepare_windows(T, skip_terminal, weights)
        if p_t is not None:
            idx = keep[torch.multinomial(p_t, B, replacement=True)]
        else:
            idx = keep[torch.randint(0, len(keep), (B,), device=self.device)]
        eff_len = self.ep_len[idx] - (self.ep_term[idx].long() if skip_terminal else 0)
        off = self.ep_off[idx]
        max_s = (eff_len - T + 1).clamp(min=1)
        if motion_bias > 0.0:
            # Sample window target frame proportional to proprio motion + |reward| with probability motion_bias
            lo_g = off + (T - 1)
            hi_g = off + eff_len
            c_lo = self.act_cdf[lo_g]
            c_hi = self.act_cdf[hi_g]
            u = c_lo + torch.rand(B, device=self.device, dtype=torch.float64) * (c_hi - c_lo).clamp_min(1e-9)
            g_tgt = torch.searchsorted(self.act_cdf, u, right=True) - 1
            s0_act = (g_tgt - lo_g).clamp(min=0)
            s0_act = torch.minimum(s0_act, max_s - 1)
            if motion_bias >= 1.0:
                s0 = s0_act
            else:
                s0_uni = (torch.rand(B, device=self.device) * max_s.float()).long()
                use_act = torch.rand(B, device=self.device) < float(motion_bias)
                s0 = torch.where(use_act, s0_act, s0_uni)
        else:
            s0 = (torch.rand(B, device=self.device) * max_s.float()).long()
        g = off.view(B, 1) + s0.view(B, 1) + torch.arange(T, device=self.device).view(1, T)
        out = {"z": self.z[g].float(), "proprio": self.prop[g]}
        if T > 1:
            out["actions"] = self.act[g[:, :-1]]
        else:
            out["actions"] = torch.zeros(B, 0, self.d_act, device=self.device)
        return out
