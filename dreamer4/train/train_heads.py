"""Phase 2 -- turn the pretrained world model into an agent.

    Phase 2: Agent Finetuning -- Finetune world model with task inputs for policy and reward heads
    using (7) and (9).                                               (paper Algorithm 1)

This is the paper's Section 3.3. AGENT tokens are interleaved into the
dynamics transformer, carry a task embedding as input, attend to every other modality while nothing
attends back, and the policy and reward heads are small MLPs on their output embeddings ``h_t``
with one output layer per multi-token-prediction distance (``--mtp``, the paper's L = 8). The whole
transformer is finetuned: the video-prediction loss (Eq. 7) keeps running on noisy representations
so the world model does not forget what it is, and the agent loss (Eq. 9) is added to it, with
every term RMS-normalised as the paper's Section 3 prescribes. Because attention is block-causal in
time, ``h_t`` is a function of the whole context window -- so phase 2 samples CLIPS, not frames.

The data mixture follows Section 4.1: half of each agent batch is drawn from the episodes the
DATASET calls demonstrations and half from all episodes, the behavioral-cloning term is applied
only to the demonstration half, and the video-prediction term only to windows drawn from the whole
collection, so imagination is never trained to be optimistic about states it reached by accident.

Model selection is by REAL-ENV success: every ``--eval_every`` steps the policy plays ``--eval_n``
held-out layouts greedy and sampled, and the best greedy success rate (ties: shorter paths) is kept
as ``best.pt``. Clone accuracy is logged and decides nothing. A dataset with no live environment
(``env_spec() is None``) trains fine and simply skips that evaluation.

Writes to ``--out``: ``config.json``, ``checkpoints/{latest,best}.pt``, ``final.json`` and
TensorBoard scalars under ``tb/`` (``bc/*``, ``reward/*``, ``dyn/*``, ``eval/*``). The checkpoint
carries the finetuned dynamics weights as well as the heads, because after phase 2 the policy and
the world model are the same network.

    python -m dreamer4.train.train_heads --dyn <phase-1 ckpt> --out runs/heads
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter

from dreamer4.agent_eval import evaluate, make_eval_envs
from dreamer4.train.fast_utils import (
    FastEpisodeStore, allreduce_grads, broadcast_modules, cleanup_dist,
    init_dist, sync_combiner, unwrap_model,
)
from dreamer4.models.agent_heads import (agent_tokens_are_write_only, build_agent_heads,
                                         flatten_agent_out, mtp_targets, pretty_agent_summary,
                                         terminal_bins)
from dreamer4.models.dynamics import _log2_int, align_actions
from dreamer4.train.common import LossCombiner
from dreamer4.train.dynamics_objectives import clean_context_loss
from dreamer4.train.train_dynamics import encode_episodes, sample_windows
from dreamer4.models.world_model import AgentPolicy, WorldModel, window_frames


def param_count(module):
    return sum(p.numel() for p in module.parameters())


def check_memory_budget(dataset, tokenizer, device, log=print):
    """Log how much GPU memory the encoded dataset will hold, and refuse to start if it will not fit.

    The whole dataset is kept resident -- every frame's latents and proprio -- which is what makes
    tens of thousands of steps take minutes instead of hours. It is also the one assumption in this
    trainer that does not scale: past a few tens of gigabytes the right answer is a sampler over CPU
    tensors, and the failure should say so rather than arrive as a CUDA OOM in the middle of
    encoding.
    """
    frames = sum(dataset.episode_frames(i) for i in range(len(dataset)))
    per_frame = tokenizer.n_spatial * tokenizer.d_spatial * 2          # latents, fp16
    per_frame += (dataset.proprio_dim or 0) * 4                        # proprio, fp32
    need = frames * per_frame
    log(f"encoded dataset: {frames} frames, {need / 2**30:.2f} GiB on {device}", flush=True)
    if device.type != "cuda":
        return
    free = torch.cuda.mem_get_info(device)[0]
    if need > 0.8 * free:
        raise RuntimeError(
            f"the encoded dataset needs {need / 2**30:.2f} GiB but only {free / 2**30:.2f} GiB is "
            f"free on {device}: train on a subset of the episodes, or stream clips from CPU")


def demonstration_ids(episodes, n_train, bc_frac, bc_seed, log=print, min_return=None):
    """Which episodes may be imitated -- the DATASET's criterion, optionally thinned by ``bc_frac``.

    ``bc_weight(i) > 0`` is the dataset's own judgement of what a demonstration is. The seeded
    subset exists because cloning every demonstration can already solve an easy task outright and
    leave phase 3 nothing to improve. ``min_return`` (NOT in the paper) keeps only demonstrations
    whose recorded return reaches it -- on a dense-reward task, where every success counts as a
    demonstration, this is what lets a collection round clone its FAST successes rather than all.
    """
    demos = [i for i in range(n_train) if episodes[i]["bc_weight"] > 0]
    if min_return is not None:
        demos = [i for i in demos
                 if episodes[i].get("meta", {}).get("return", float("inf")) >= min_return]
    if bc_frac < 1.0:
        rng = np.random.default_rng(bc_seed)
        pick = rng.choice(len(demos), int(round(bc_frac * len(demos))), replace=False)
        demos = sorted(demos[j] for j in pick)
    if not demos:
        raise ValueError("no training episode passes the dataset's bc_weight criterion, so there "
                         "is nothing to clone (see EpisodeVideoDataset.bc_weight)")
    ratios = [len(episodes[i]["rewards"]) / episodes[i]["meta"]["optimal_steps"]
              for i in demos
              if episodes[i].get("meta", {}).get("optimal_steps", 0) > 0]
    quality = f" | their path / shortest: mean {np.mean(ratios):.3f}" if ratios else ""
    returns = [episodes[i]["meta"]["return"] for i in demos if "return" in episodes[i].get("meta", {})]
    if returns:
        quality += f" | their return: mean {np.mean(returns):.1f}, min {np.min(returns):.1f}"
    log(f"demonstrations {len(demos)} of {n_train} training episodes (bc_frac {bc_frac}"
        f"{'' if min_return is None else f', min return {min_return:g}'}){quality}", flush=True)
    return demos


def demonstration_weights(episodes, demos, temp, log=print):
    """How often each demonstration is drawn for cloning: uniform, or -- with ``temp`` > 0 (NOT in the
    paper) -- in proportion to ``exp((return - best) / temp)`` of its recorded episode return, so the fast
    successes dominate the cloning target while every demonstration still contributes (filtering by
    return alone leaves too few of them to clone reliably). Returns ``None`` for uniform sampling."""
    if not temp or temp <= 0:
        return None
    ret = np.array([episodes[i].get("meta", {}).get("return", np.nan) for i in demos], np.float64)
    if np.isnan(ret).any():
        raise ValueError("--bc_return_temp needs a recorded return for every demonstration")
    w = np.exp((ret - ret.max()) / temp)
    p = w / w.sum()
    log(f"demonstration weights: exp(return / {temp:g}) -> effective {1.0 / (p ** 2).sum():.0f} of "
        f"{len(demos)} demonstrations, weighted mean return {float((p * ret).sum()):.1f}", flush=True)
    return p


def add_returns(episodes, gamma):
    """Attach ``ret``: the discounted return-to-go the RECORDED behaviour collected from each frame.

    ``ret[t] = r_t + gamma * ret[t+1]`` with ``r_t`` the reward of the ``t -> t+1`` transition and
    zero after the last frame. It is the value of the behaviour that produced the episode, not of
    the policy being trained -- which is why it is only a pretraining target for the critic
    (``--value_weight``): phase 3 starts from a value head, and from agent features, that already
    know how far the reward is, instead of from uniform logits.
    """
    for ep in episodes:
        r = np.asarray(ep["rewards"], np.float32)
        g = np.zeros(len(r) + 1, np.float32)
        for t in range(len(r) - 1, -1, -1):
            g[t] = r[t] + gamma * g[t + 1]
        ep["ret"] = g[:ep["z"].shape[0]] if len(g) >= ep["z"].shape[0] else np.pad(g, (0, ep["z"].shape[0] - len(g)))


def sample_clips(episodes, ids, B, T, rng, device, p=None):
    """``B`` context windows of ``T`` slots, each ending at a uniformly chosen frame.

    The window convention is :mod:`dreamer4.models.world_model`'s, and it is the same one imagination and
    the live evaluator use: slot ``j`` holds frame ``end - (T-1) + j``, clamped at the episode
    start so an early window is left-padded by repeating frame 0, and the aligned action of a slot
    is the action that LED INTO it (the start flag at slot 0 and at every padded slot).

    Ending the window at a uniformly drawn frame -- rather than starting it at one -- is what makes
    the training distribution of contexts identical to the evaluation one, short windows at the
    beginning of an episode included, and at the same frequency.

    Returns a dict of device tensors:
        ``z`` (B,T,Nz,Dz), ``proprio`` (B,T,Dp), ``actions`` (B,T,Da+1) aligned,
        ``valid_a`` (B,T), ``reward`` (B,T) -- the reward that ARRIVED WITH the slot's frame,
        ``valid_r`` (B,T), ``task`` (B,) long -- the episode's task indicator,
        ``ret`` (B,T) -- the recorded discounted return-to-go from the slot's frame (zeros unless
        :func:`add_returns` ran), ``valid_v`` (B,T) -- 0 on a padded slot,
        ``a_vec`` (B,T,Da) -- the recorded action taken FROM the slot's frame (the policy target,
        through ``PolicyHead.encode``), ``d_prop`` (B,T,Dp) -- how the proprio vector changed over
        that transition (both zero where ``valid_a`` is 0): the auxiliary forward model's input and
        target.
    """
    pick = rng.choice(np.asarray(ids), size=B, replace=True, p=p)
    n_frames = np.array([episodes[int(i)]["z"].shape[0] for i in pick])
    ends = (rng.random(B) * n_frames).astype(np.int64).clip(max=n_frames - 1)
    slots = window_frames(ends, T)                                        # (B, T)
    fresh = np.ones((B, T), bool)
    fresh[:, 1:] = slots[:, 1:] != slots[:, :-1]                          # False on a padded slot

    n_lat, d_lat = episodes[int(pick[0])]["z"].shape[1:]
    d_prop = episodes[int(pick[0])]["proprio"].shape[-1]
    d_act = episodes[int(pick[0])]["actions"].shape[-1]
    z = torch.empty(B, T, n_lat, d_lat, dtype=torch.float32, device=device)
    proprio = np.zeros((B, T, d_prop), np.float32)
    actions = np.zeros((B, T, d_act + 1), np.float32)
    valid_a = np.zeros((B, T), np.float32)
    reward = np.zeros((B, T), np.float32)
    valid_r = np.zeros((B, T), np.float32)
    ret = np.zeros((B, T), np.float32)
    a_vec = np.zeros((B, T, d_act), np.float32)
    d_prop_next = np.zeros((B, T, d_prop), np.float32)
    # The paper's one-hot task indicator. A collector that records one puts it in the episode's
    # metadata (``EpisodeVideoDataset.episode_meta``); a single-task dataset records none and every
    # clip is task 0.
    task = np.array([int(episodes[int(i)].get("meta", {}).get("task", 0)) for i in pick], np.int64)
    for b in range(B):
        ep = episodes[int(pick[b])]
        s = slots[b]
        z[b] = ep["z"][torch.as_tensor(s, device=ep["z"].device)].float()
        proprio[b] = ep["proprio"][s]
        n_act = len(ep["actions"])
        actions[b, 0, d_act] = 1.0
        for j in range(1, T):
            if fresh[b, j]:
                actions[b, j, :d_act] = ep["actions"][s[j] - 1]
            else:
                actions[b, j, d_act] = 1.0
        act_here = s < n_act
        valid_a[b] = (act_here & fresh[b]).astype(np.float32)
        nxt = np.minimum(s + 1, n_act)                 # a recorded action always has a next frame
        a_vec[b] = np.where(act_here[:, None], ep["actions"][np.minimum(s, n_act - 1)], 0.0)
        d_prop_next[b] = np.where(act_here[:, None], ep["proprio"][nxt] - ep["proprio"][s], 0.0)
        rew_here = (s >= 1) & (s - 1 < n_act)
        reward[b] = np.where(rew_here, ep["rewards"][np.maximum(s - 1, 0)], 0.0)
        valid_r[b] = (rew_here & fresh[b]).astype(np.float32)
        if "ret" in ep:
            ret[b] = ep["ret"][s]
    as_t = (lambda x: torch.as_tensor(x, device=device))
    return {"z": z, "proprio": as_t(proprio), "actions": as_t(actions),
            "valid_a": as_t(valid_a), "reward": as_t(reward), "valid_r": as_t(valid_r),
            "task": as_t(task), "ret": as_t(ret), "valid_v": as_t(fresh.astype(np.float32)),
            "a_vec": as_t(a_vec), "d_prop": as_t(d_prop_next)}


class ForwardModel(torch.nn.Module):
    """Auxiliary forward model on the agent features -- NOT in the paper.

    From ``h_t`` and the recorded action ``a_t`` a small MLP predicts how the proprio vector changes
    over the transition. The label is free -- every recorded transition of every episode has one --
    and it depends on what surrounds the agent, which the cloning target reveals only in the few
    states where the demonstrator had to go around something. On the obstacle maze the agent
    features are blind to the walls without it (a probe on the frozen ``h_t`` recalls 30-46 % of the
    blocked moves, and the cloned policy pushes into a wall forever in ~50 % of the episodes); with
    it the recall is 98 %. The module is a training aid: it is not saved and nothing reads it later.
    """

    def __init__(self, d_in, d_act, d_prop, d_hidden=512, scale=7.5):
        super().__init__()
        # ``scale`` only keeps the regression target O(1) before the RMS normaliser has a history.
        self.scale = scale
        self.body = torch.nn.Linear(d_in, d_hidden)
        self.act = torch.nn.Linear(d_act, d_hidden, bias=False)
        self.out = torch.nn.Linear(d_hidden, d_prop)

    def loss(self, h, clip):
        pred = self.out(torch.nn.functional.silu(self.body(h) + self.act(clip["a_vec"])))
        err = ((pred - clip["d_prop"] * self.scale) ** 2).sum(-1)
        return (err * clip["valid_a"]).sum() / clip["valid_a"].sum().clamp_min(1.0)


def agent_forward(world, heads, clip, *, tau_ctx, ctx_signal, emax, noise=None):
    """One transformer pass over a clip batch, returning ``h_t`` for every slot. ``noise`` (the
    latent and proprio draws) lets a second model see exactly the same noisy context.

    "To preserve existing capabilities, we reuse the pretraining setting with this additional loss
    function, so the representations are noisy and we continue to apply the video prediction loss."
    (paper Section 3.3) -- here the representations sit at the pretraining CONTEXT noise level,
    which is the level every frame the policy will ever act on has: an imagined frame once it is
    committed, and a real frame at evaluation.
    """
    z, prop = clip["z"], clip["proprio"]
    B, T = z.shape[:2]
    dev = z.device
    eps_z, eps_p = noise if noise is not None else (torch.randn_like(z), torch.randn_like(prop))
    z_in = (1 - tau_ctx) * z + tau_ctx * eps_z
    p_in = (1 - tau_ctx) * prop + tau_ctx * eps_p
    step = torch.full((B, T), emax, device=dev, dtype=torch.long)
    sig = torch.full((B, T), ctx_signal, device=dev, dtype=torch.long)
    ag = heads.tokens((B, T), task_ids=clip["task"], device=dev)
    out = world.dyn(clip["actions"], step, sig, z_in, agent_tokens=ag, proprio_noisy=p_in)
    return flatten_agent_out(out[-1])


def agent_losses(heads, h, clip, *, mtp, demo_mask, teacher_logits=None):
    """Paper Eq. 9 -- ``- sum_n ln p(a_{t+n} | h_t) - sum_n ln p(r_{t+n} | h_t)``.

    The two sums are returned separately so the RMS normaliser can hold one running scale per term.
    ``demo_mask`` (B,) restricts the behavioral-cloning sum to the relevant half of the mixture
    (Section 4.1); the reward sum runs over the whole batch, because a state that pays nothing is
    exactly what the failures teach. ``teacher_logits`` (``--distill``) replaces the recorded
    actions by a teacher policy's distribution, on the whole batch.
    """
    a_tgt, a_msk = mtp_targets(heads.policy.encode(clip["a_vec"]), clip["valid_a"], mtp)
    r_tgt, r_msk = mtp_targets(clip["reward"], clip["valid_r"], mtp)
    if teacher_logits is not None:
        pol = heads.policy.soft_clone_loss(heads.policy(h), teacher_logits, a_msk)
    else:
        pol = heads.policy.clone_loss(heads.policy(h), a_tgt, a_msk * demo_mask.reshape(-1, 1, 1))
    return pol, heads.reward.loss(heads.reward(h), r_tgt, r_msk)


@torch.no_grad()
def paper_metrics(world, heads, episodes, ids, *, T, batch, n_batches, rng, device,
                  term_bin, term_prob, tau_ctx, ctx_signal, emax,
                  continues_from_reward, store=None, ids_t=None):
    """Held-out clone accuracy, reward MAE and the terminal precision / recall / F1.

    The F1 is the gate on phase 3: a dream ends when the reward head's own distribution says the
    episode ended, so a rule that misses terminal states -- or invents them -- is phase 3
    optimising the wrong task.
    """
    dyn_eval = unwrap_model(world.dyn)
    eval_world = SimpleNamespace(dyn=dyn_eval)
    was_heads, was_dyn = heads.training, dyn_eval.training
    heads.eval()
    dyn_eval.eval()
    hits = seen = 0
    mae, wr, tp, fp, fn = 0.0, 0, 0, 0, 0
    bins = heads.reward.twohot.bin_values
    for _ in range(n_batches):
        if store is not None and ids_t is not None:
            clip = store.sample_clips(ids_t, batch, T)
        else:
            clip = sample_clips(episodes, ids, batch, T, rng, device)
        h = agent_forward(eval_world, heads, clip, tau_ctx=tau_ctx,
                          ctx_signal=ctx_signal, emax=emax)
        va = clip["valid_a"] > 0
        pred = heads.policy.sample(heads.policy.at(h, 0), greedy=True)
        match = (pred == heads.policy.encode(clip["a_vec"])).float()
        if heads.policy.bins:
            match = match.mean(-1)                  # the share of dimensions in the right bin
        hits += float((match * va).sum())
        seen += int(va.sum())
        vr = clip["valid_r"] > 0
        pr = heads.reward.at(h, 0).float().softmax(-1)
        mae += float((((pr * bins).sum(-1) - clip["reward"]).abs() * vr).sum())
        wr += int(vr.sum())
        is_term = (pr * term_bin).sum(-1) > term_prob
        true = (continues_from_reward(clip["reward"].reshape(1, -1).cpu()).reshape(
            clip["reward"].shape).to(device) < 0.5)
        tp += int((is_term & true & vr).sum())
        fp += int((is_term & ~true & vr).sum())
        fn += int((~is_term & true & vr).sum())
    heads.train(was_heads)
    dyn_eval.train(was_dyn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {"acc": hits / max(1, seen), "mae": mae / max(1, wr), "term_precision": prec,
            "term_recall": rec, "term_f1": 2 * prec * rec / max(1e-9, prec + rec)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    ap = argparse.ArgumentParser(description="Dreamer 4 phase 2: agent finetuning")
    ap.add_argument("--dyn", required=True,
                    help="phase-1 dynamics checkpoint: tokenizer, dataset and env spec come from it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=96,
                    help="clips per agent step; 96 rather than 32 is what lets the agent features "
                         "learn the obstacles within 4 000 steps")
    ap.add_argument("--lr", type=float, default=5e-4, help="learning rate of the agent heads")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--reward_weight", type=float, default=1.0)
    ap.add_argument("--value_weight", type=float, default=1.0,
                    help="NOT in the paper (there the value head is born in phase 3): weight of a "
                         "critic-pretraining term, the value head regressed on the recorded "
                         "return-to-go of ALL training episodes. It makes the agent features carry "
                         "the distance to the reward and hands phase 3 a critic that is not blank; "
                         "without it a fast phase 3 can collapse. 0 = the paper's objective")
    ap.add_argument("--fwd_weight", type=float, default=1.0,
                    help="NOT in the paper: weight of an auxiliary forward model on the agent "
                         "features (h_t, a_t -> change of the proprio vector, every recorded "
                         "transition). It is what makes the agent tokens see obstacles; 0 disables it")
    ap.add_argument("--gamma", type=float, default=0.997,
                    help="discount of the recorded returns for --value_weight; use phase 3's")
    ap.add_argument("--val_frac", type=float, default=0.05,
                    help="last fraction of the episodes, held out for the agent metrics")
    ap.add_argument("--bc_loss_weight", type=float, default=1.0,
                    help="weight of the cloning loss among the RMS-normalised terms (an online loop's refresh only "
                         "needs the policy to follow the finetuned transformer; heavy cloning sharpens it). NOT in "
                         "the paper")
    ap.add_argument("--distill", type=int, default=0,
                    help="1 = keep the --init_from policy instead of cloning recorded actions: the "
                         "policy matches that policy's whole action distribution (computed on its "
                         "own, frozen transformer) on every clip, while the world model and the "
                         "reward and value heads learn from the data")
    ap.add_argument("--bc_anchor", type=float, default=0.0,
                    help="with --distill: weight of an extra cloning loss on the demonstrations of the --base_parts "
                         "data dirs (the expert's recorded actions), next to the distillation of the current policy. "
                         "It holds the policy near the expert where the dreams give RL no signal (HandOver: which "
                         "grasps hold). NOT in the paper (whose phase 2 clones and whose phase 3 keeps a BC prior)")
    ap.add_argument("--bc_anchor_online", type=int, default=0,
                    help="with --bc_anchor > 0: 1 = mix 50% base demos + 50% own online successful episodes "
                         "(self-imitation of working real rollouts alongside the expert grasp anchor)")
    ap.add_argument("--bc_anchor_temp", type=float, default=0.0,
                    help="with --bc_anchor_online 1: > 0 weights online successes by exp((return - max)/temp)")
    ap.add_argument("--bc_anchor_online_frac", type=float, default=0.5,
                    help="with --bc_anchor_online 1: share of anchor clips from online successes; < 0 = adaptive "
                         "min(0.75, n_online / (n_online + 250))")
    ap.add_argument("--bc_anchor_batch", type=int, default=0,
                    help="with --bc_anchor > 0: clips/step for cloning anchor (0 = batch // 4)")
    ap.add_argument("--bc_anchor_early_frac", type=float, default=0.0,
                    help="with --bc_anchor > 0: fraction of anchor clips drawn from early frames [0, bc_anchor_early_t] "
                         "(concentrates imitation capacity on precision initial grasp/approach)")
    ap.add_argument("--bc_anchor_early_t", type=int, default=45,
                    help="end-frame cap for early anchor clips when --bc_anchor_early_frac > 0")
    ap.add_argument("--bc_anchor_recent_parts", type=int, default=0,
                    help="with --bc_anchor_online 1: > 0 restricts online successes to the newest N online data dirs")
    ap.add_argument("--dyn_motion_bias", type=float, default=0.0,
                    help="> 0 (e.g. 0.8 or 1.0): probability of sampling video-prediction windows proportional "
                         "to proprio velocity + |reward| instead of uniformly (focuses WM on active contacts)")
    ap.add_argument("--bc_frac", type=float, default=1.0,
                    help="fraction of the dataset's demonstrations to clone")
    ap.add_argument("--bc_seed", type=int, default=0)
    ap.add_argument("--bc_min_return", type=float, default=None,
                    help="clone only demonstrations whose recorded episode return reaches this "
                         "(episodes without a recorded return are kept). NOT in the paper")
    ap.add_argument("--bc_return_temp", type=float, default=0.0,
                    help="draw demonstrations in proportion to exp(return / T) instead of uniformly "
                         "(0 = uniform). NOT in the paper")
    ap.add_argument("--data", default="",
                    help="dataset dir(s), comma-separated, instead of the world model's own -- e.g. "
                         "its data plus episodes the policy collected since. NOT in the paper")
    ap.add_argument("--init_from", default="",
                    help="continue from a phase-2 or phase-3 checkpoint: its finetuned transformer "
                         "and its heads replace the fresh ones (head-shape flags are ignored) -- the "
                         "world-model refresh of an online loop. NOT in the paper")
    ap.add_argument("--bc_online_top", type=float, default=0.0,
                    help="> 0: the demonstrations are the online episodes (data dirs after the base) in "
                         "the top fraction by recorded return -- self-imitation of the policies' best "
                         "real episodes, with no task-specific threshold. NOT in the paper")
    ap.add_argument("--dyn_online_frac", type=float, default=0.0,
                    help="> 0: that fraction of the video-prediction windows comes from the episodes "
                         "collected online (every data dir after the base) -- uniform sampling over a "
                         "small new collection next to a large pretraining set replays each new "
                         "transition ~0.1 times per refresh. NOT in the paper")
    ap.add_argument("--base_parts", type=int, default=1,
                    help="the first N --data dirs are the offline base; the dirs after them were "
                         "collected online")
    ap.add_argument("--bc_last_part", type=int, default=0,
                    help="1: the demonstrations are ALL training episodes of the last data dir (the "
                         "newest collection, failures included), so the policy is distilled on its "
                         "own behaviour while the transformer moves. NOT in the paper")
    ap.add_argument("--bc_last_parts", type=int, default=0,
                    help="> 0: demonstrations are ALL training episodes of the last N online data dirs "
                         "(prevents overfitting to a single small 64-ep collection while staying on-policy)")
    ap.add_argument("--reward_bins", type=int, default=255)
    ap.add_argument("--reward_bin_low", type=float, default=-1.0,
                    help="two-hot range in symlog space; must cover the environment's rewards")
    ap.add_argument("--reward_bin_high", type=float, default=1.0)
    ap.add_argument("--value_bin_high", type=float, default=0.0,
                    help="upper end of the value bins in symlog space; 0 = the reward's. A value is a "
                         "discounted SUM of rewards, so a dense-reward task needs the room "
                         "(symexp(6) = 402)")
    ap.add_argument("--term_prob", type=float, default=0.5,
                    help="terminal-rule threshold used by the held-out terminal metrics")
    ap.add_argument("--n_agent", type=int, default=8,
                    help="agent tokens per time step, concatenated into h_t (the paper gives no "
                         "number). With ONE the critic of phase 3 resolves the distance to the "
                         "reward only to +-1 cell on the gridworld and PMPO, which reads the sign of "
                         "the advantage, stalls at path/shortest 1.15; 4-8 remove that")
    ap.add_argument("--n_tasks", type=int, default=1,
                    help="minimum size of the task-embedding table; the trainer widens it to cover "
                         "every task id the dataset's episode metadata records")
    ap.add_argument("--mtp", type=int, default=8,
                    help="multi-token-prediction length L (paper Eq. 9); 1 makes phase 2 cheap")
    ap.add_argument("--clip_T", type=int, default=0,
                    help="context slots the agent token sees; 0 = the window the dynamics model "
                         "was trained on (its data.seq_len), the longest context phase 3 can "
                         "dream with")
    ap.add_argument("--d_hidden", type=int, default=256, help="width of the head MLPs")
    ap.add_argument("--action_bins", type=int, default=0,
                    help="0: a categorical over discrete (one-hot) actions; K > 0: continuous actions "
                         "in [-1, 1], one categorical over K evenly spaced values per dimension")
    ap.add_argument("--dyn_lr", type=float, default=2e-4,
                    help="learning rate of the transformer being finetuned; 0 freezes it. At 5e-5 "
                         "the agent tokens do not learn to see obstacles in 4 000 steps; 2e-4 needs "
                         "--boot_frac 0 (the bootstrap term breaks the world model at that rate)")
    ap.add_argument("--dyn_warmup", type=int, default=0,
                    help="steps over which the TRANSFORMER's learning rate ramps up from 0 (the "
                         "heads train at their full rate from step 1)")
    ap.add_argument("--dyn_batch", type=int, default=64,
                    help="windows per video-prediction step (paper Eq. 7); phase 1b's batch")
    ap.add_argument("--dyn_weight", type=float, default=3.0,
                    help="weight of the video-prediction term in the RMS-normalised sum; 0 drops it "
                         "(and the paper's 'preserve existing capabilities' with it). The agent "
                         "losses reshape the world tokens' features, and at weight 1 that erodes "
                         "the rarest physics: a dreamed player then walks through a wall after ONE "
                         "push in 2.5-4 %% of wall bumps (phase 1b: 0.4 %%); at 3 it stays at 1 %% "
                         "with the cloning result unchanged, at 10 cloning suffers")
    ap.add_argument("--reward_offset", type=float, default=0.0,
                    help="added to every recorded reward the reward head learns: training-time shaping that the "
                         "dreams (and so RL) inherit, while evaluation keeps the env's own reward. +0.007 turns "
                         "HandOver reward v2's -0.01 per-step time cost into -0.003: a rushed grasp the world model "
                         "cannot judge then saves 0.09 per 30 steps instead of 0.3. NOT in the paper")
    ap.add_argument("--dyn_recent_parts", type=int, default=0,
                    help="with --dyn_recent_frac: how many of the LAST data dirs count as recent (an online loop's "
                         "newest collections)")
    ap.add_argument("--dyn_recent_frac", type=float, default=0.0,
                    help="> 0: that fraction of the video-prediction windows comes from the last "
                         "--dyn_recent_parts data dirs (failures keep their weight inside each group). Without it "
                         "the current policy's 128 new episodes are ~5 %% of an online set of near-miss expert "
                         "data and older policies' episodes, and the refreshed model dreams the policy at 0.99 "
                         "success against a real 0.56 (HandOver). NOT in the paper")
    ap.add_argument("--dyn_fail_weight", type=float, default=1.0,
                    help="sampling weight of FAILED episodes (manifest success false) in the video-"
                         "prediction windows; > 1 oversamples them. On AlohaPick (~10 %% failures per "
                         "policy round) a dream started before the grasp drifts to the common outcome "
                         "and turns half of the real failures into successes")
    ap.add_argument("--boot_frac", type=float, default=0.0,
                    help="bootstrap fraction of each video-prediction batch (0.5 at the end of "
                         "phase 1b). 0: at --dyn_lr 2e-4 the self-distillation term destroys the "
                         "wall physics of the obstacle world model (94 %% of wall pushes go "
                         "through). Single-step (K=1) dreams stay as good as K=4 ones without it "
                         "over a 4 000-step phase 2")
    ap.add_argument("--image_batch_prob", type=float, default=0.15,
                    help="share of video-prediction steps with no context at all")
    ap.add_argument("--loss_norm", type=int, default=1,
                    help="RMS-normalise every loss term (paper Section 3)")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--eval_n", type=int, default=500)
    ap.add_argument("--final_eval_n", type=int, default=1000)
    ap.add_argument("--eval_seed", type=int, default=31337,
                    help="episode seeds for the real-env evaluation: held-out layouts")
    ap.add_argument("--eval_envs", type=int, default=64, help="envs played in parallel")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--amp", type=int, default=1, help="bf16 autocast (no grad scaler needed)")
    ap.add_argument("--compile", type=int, default=1, help="1 = torch.compile the dynamics transformer")
    ap.add_argument("--gpu_sampler", type=int, default=1, help="1 = GPU-resident vectorized clip/window sampler")
    ap.add_argument("--sched_K", type=int, default=0,
                    help="denoising steps for scheduled sampling in clean_context_loss (0 = model K)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


class Run:
    """Run bookkeeping: TensorBoard, best-checkpoint selection, ``final.json``."""

    def __init__(self, cfg, world, out, writer):
        self.cfg, self.world, self.out, self.writer = cfg, world, out, writer
        # --final_eval_n 0 with no evaluation before the last step: no env workers at all (they hold GPU memory for
        # the whole run, and a big world model's refresh leaves them too little)
        plays = cfg.final_eval_n > 0 or cfg.eval_every < cfg.steps
        self.envs = make_eval_envs(world.env_spec, cfg.eval_envs) if world.env_spec and plays else []
        if not self.envs:
            print("no env_spec in this dataset or no evaluation asked for: real-env evaluation is skipped and no "
                  "best.pt is written (offline metrics only)", flush=True)
        self.best = (-1.0, float("nan"))
        self.last_eval, self.best_eval = {}, {}
        self.t0 = time.time()

    def play(self, policy, n, device):
        """Greedy and sampled real-environment success over ``n`` held-out layouts."""
        kw = dict(tok=self.world.tok, proprio_from_info=self.world.proprio_from_info,
                  seed=self.cfg.eval_seed, device=device)
        g = evaluate(policy, self.envs, n=n, greedy=True, **kw)
        s = evaluate(policy, self.envs, n=n, greedy=False, **kw)
        return {"greedy": g[0], "greedy_opt": g[2], "greedy_return": g[3],
                "sampled": s[0], "sampled_opt": s[2], "sampled_return": s[3], "eval_n": n}

    def record(self, step, metrics, save):
        """Log one evaluation, write ``latest.pt``, and keep ``best.pt`` by greedy success."""
        self.last_eval = {"step": step, **metrics}
        for key, value in metrics.items():
            if isinstance(value, dict):
                for k, x in value.items():
                    self.writer.add_scalar(f"reward/{k}_heldout", x, step)
            elif isinstance(value, (int, float)):
                self.writer.add_scalar(f"eval/{key}", value, step)
        self.writer.flush()
        save(self.out / "checkpoints" / "latest.pt", self.last_eval)
        if self.envs and (metrics["greedy"], -metrics["greedy_opt"]) > (self.best[0], -self.best[1]):
            self.best = (metrics["greedy"], metrics["greedy_opt"])
            self.best_eval = self.last_eval
            save(self.out / "checkpoints" / "best.pt", self.last_eval)

    def finish(self, extra):
        wall = time.time() - self.t0
        json.dump({"steps": self.cfg.steps, "wall_s": round(wall, 1), **extra,
                   "best_greedy_sr": self.best[0], "best_greedy_opt": self.best[1],
                   "best": self.best_eval, "final": self.last_eval},
                  open(self.out / "final.json", "w"), indent=1)
        print(f"HEADS-DONE best greedy SR {self.best[0]:.4f} opt {self.best[1]:.4f} | "
              f"{wall / 60:.1f} min", flush=True)


def train(cfg, world, out, writer, episodes, demos, n_train, dev, rng, init=None,
          *, rank=0, world_size=1):
    """Phase 2 as the paper writes it: agent tokens, MTP heads, the transformer finetuned.
    ``init`` (a phase-2/3 checkpoint) supplies the heads instead of fresh ones."""
    is_main = (rank == 0)
    log = print if is_main else (lambda *a, **kw: None)
    ds = world.dataset
    tasks = {int(ep.get("meta", {}).get("task", 0)) for ep in episodes}
    n_tasks = max(cfg.n_tasks, max(tasks) + 1)
    agent_cfg = {"d_model": world.model_cfg["d_model"], "n_agent": cfg.n_agent,
                 "n_tasks": n_tasks, "n_actions": ds.action_dim, "action_bins": cfg.action_bins,
                 "mtp": cfg.mtp, "d_hidden": cfg.d_hidden,
                 "reward_bins": cfg.reward_bins, "reward_bin_low": cfg.reward_bin_low,
                 "reward_bin_high": cfg.reward_bin_high, "value_bins": cfg.reward_bins,
                 "value_bin_low": cfg.reward_bin_low,
                 "value_bin_high": cfg.value_bin_high or cfg.reward_bin_high}
    if init is not None:
        agent_cfg = dict(init["agent_cfg"])
    heads = build_agent_heads(agent_cfg).to(dev)
    if init is not None:
        heads.load_state_dict(init["agent"])
    T = cfg.clip_T
    log(pretty_agent_summary(heads) + f" | clip {T} slots | tasks {sorted(tasks)}", flush=True)
    log(f"dynamics {param_count(world.dyn) / 1e6:.2f}M finetuned at lr {cfg.dyn_lr:g} | gpus {world_size}",
        flush=True)
    if is_main:
        leak = agent_tokens_are_write_only(world.dyn, device=dev)
        if not leak["ok"]:
            raise RuntimeError(
                f"agent tokens are not write-only: perturbing them moved the flow head by "
                f"{leak['world_delta']:.3e} and the proprio head by {leak['proprio_delta']:.3e} "
                f"(agent output moved {leak['agent_delta']:.3e}). The wm_agent mask is wrong.")
        log(f"agent tokens write-only: world delta {leak['world_delta']:.1e}, "
            f"agent delta {leak['agent_delta']:.3f}", flush=True)
        json.dump({**vars(cfg), "data": world.data_path, "agent": agent_cfg,
                   "latent_meta": world.latent_meta, "model": world.model_cfg},
                  open(out / "config.json", "w"), indent=1)

    teacher = None
    if cfg.distill:
        if init is None:
            raise ValueError("--distill keeps the --init_from policy: give one")
        teacher = (SimpleNamespace(dyn=copy.deepcopy(world.dyn).eval().requires_grad_(False)),
                   copy.deepcopy(heads).eval().requires_grad_(False))
        log("policy: distilled from the --init_from policy on every clip (no recorded actions)", flush=True)

    fwd_model = None
    if cfg.fwd_weight > 0:
        fwd_model = ForwardModel(heads.d_in, ds.action_dim, episodes[0]["proprio"].shape[-1]).to(dev)

    if world_size > 1:
        bcast = [world.dyn, heads]
        if fwd_model is not None:
            bcast.append(fwd_model)
        if teacher is not None:
            bcast.extend([teacher[0].dyn, teacher[1]])
        broadcast_modules(bcast, src=0)

    if cfg.compile and dev.type == "cuda":
        torch._dynamo.config.cache_size_limit = 32
        world.dyn = torch.compile(world.dyn)
        if teacher is not None:
            teacher = (SimpleNamespace(dyn=torch.compile(teacher[0].dyn)), teacher[1])
        log("torch.compile enabled on dynamics" + (" + teacher" if teacher is not None else ""), flush=True)

    groups = [{"params": list(heads.parameters())
               + (list(fwd_model.parameters()) if fwd_model is not None else []), "lr": cfg.lr}]
    if cfg.dyn_lr > 0:
        groups.append({"params": list(world.dyn.parameters()), "lr": cfg.dyn_lr})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay, fused=(dev.type == "cuda"))

    def cosine(s):
        return 0.5 * (1.0 + math.cos(math.pi * min(s, cfg.steps) / cfg.steps))

    def warm(s):
        return cosine(s) * min(1.0, (s + 1) / max(1, cfg.dyn_warmup))

    lambdas = [warm if init is not None else cosine]
    if cfg.dyn_lr > 0:
        lambdas.append(warm)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)
    combiner = LossCombiner({"policy": cfg.bc_loss_weight, "reward": cfg.reward_weight,
                             "flow": cfg.dyn_weight, "proprio": cfg.dyn_weight * 0.3,
                             "bootstrap": cfg.dyn_weight * 0.5, "value": cfg.value_weight,
                             "forward": cfg.fwd_weight, "anchor": cfg.bc_anchor},
                            normalize=bool(cfg.loss_norm), device=dev)
    if combiner.normalizer is not None and world.loss_norm is not None:
        src = world.loss_norm
        for j, name in enumerate(("flow", "proprio", "bootstrap")):
            if j < len(src["rms_ema"]) and bool(src["initialized"][j]):
                i = combiner.slots[name]
                combiner.normalizer.rms_ema[i] = src["rms_ema"][j].to(dev)
                combiner.normalizer.rms_peak[i] = src["rms_peak"][j].to(dev)
                combiner.normalizer.initialized[i] = True
        log("video-prediction loss scales continued from phase 1b: " + ", ".join(
            f"{n} {float(combiner.normalizer.rms_ema[combiner.slots[n]]):.2e}"
            for n in ("flow", "proprio", "bootstrap")), flush=True)

    ctx_signal = min(int(round((1.0 - world.tau_ctx) * world.k_max)), world.k_max)
    emax = _log2_int(world.k_max)
    fwd = dict(tau_ctx=world.tau_ctx, ctx_signal=ctx_signal, emax=emax)
    term_bin = terminal_bins(heads.reward, world.continues_from_reward, dev)
    train_ids = list(range(n_train))
    val_ids = [i for i in range(n_train, len(episodes)) if episodes[i]["bc_weight"] > 0] or demos
    policy = AgentPolicy(unwrap_model(world.dyn), unwrap_model(heads), window=T,
                         tau_ctx=world.tau_ctx, k_max=world.k_max)

    def save(path, extra):
        torch.save({"agent": unwrap_model(heads).state_dict(), "agent_cfg": agent_cfg,
                    "dyn": unwrap_model(world.dyn).state_dict(), "n_agent": cfg.n_agent,
                    "clip_T": T, "dyn_source": cfg.dyn,
                    "train_cfg": vars(cfg), **extra}, path)

    demo_p = demonstration_weights(episodes, demos, cfg.bc_return_temp, log=log)
    dyn_w = None
    if cfg.dyn_fail_weight != 1.0:
        failed = np.array([not e.get("meta", {}).get("success", True) for e in episodes[:n_train]])
        dyn_w = np.where(failed, cfg.dyn_fail_weight, 1.0)
        log(f"video prediction: {int(failed.sum())} of {n_train} episodes failed, sampled "
            f"x{cfg.dyn_fail_weight:g} -> {dyn_w[failed].sum() / dyn_w.sum():.0%} of the windows", flush=True)
    parts = getattr(world.dataset, "parts", None) or [world.dataset]
    online = np.arange(n_train) >= sum(len(p) for p in parts[:cfg.base_parts])
    if cfg.dyn_online_frac > 0 and online.any() and not online.all():
        w = np.where(online, cfg.dyn_online_frac / online.sum(), (1.0 - cfg.dyn_online_frac) / (~online).sum())
        dyn_w = w if dyn_w is None else dyn_w * w
        log(f"video prediction: {cfg.dyn_online_frac:.0%} of the windows from the {int(online.sum())} "
            f"episodes collected online (data dirs after the first)", flush=True)
    if cfg.dyn_recent_frac > 0 and cfg.dyn_recent_parts > 0:
        recent = np.arange(n_train) >= sum(len(p) for p in parts[:max(0, len(parts) - cfg.dyn_recent_parts)])
        w0 = np.ones(n_train) if dyn_w is None else dyn_w
        if w0[recent].sum() > 0 and w0[~recent].sum() > 0:
            dyn_w = np.where(recent, w0 * cfg.dyn_recent_frac / w0[recent].sum(),
                             w0 * (1.0 - cfg.dyn_recent_frac) / w0[~recent].sum())
            log(f"video prediction: {cfg.dyn_recent_frac:.0%} of the windows from the {int(recent.sum())} "
                f"episodes of the newest {cfg.dyn_recent_parts} data dirs", flush=True)
    anchor_ids, anchor_p, anchor_b = [], None, (cfg.bc_anchor_batch if cfg.bc_anchor_batch > 0 else max(1, cfg.batch // 4))
    if cfg.bc_anchor > 0:
        n_base = sum(len(p) for p in parts[:cfg.base_parts])
        base_demos = [i for i in range(min(n_base, n_train)) if episodes[i]["bc_weight"] > 0]
        if cfg.bc_anchor_online:
            online_parts = parts[cfg.base_parts:]
            if cfg.bc_anchor_recent_parts > 0 and len(online_parts) > cfg.bc_anchor_recent_parts:
                online_start = len(ds) - sum(len(p) for p in online_parts[-cfg.bc_anchor_recent_parts:])
            else:
                online_start = n_base
            online_succ = [i for i in range(online_start, n_train)
                           if episodes[i].get("meta", {}).get("success", False)]
            if not online_succ and online_start > n_base:
                online_succ = [i for i in range(n_base, n_train)
                               if episodes[i].get("meta", {}).get("success", False)]
            anchor_ids = base_demos + online_succ
            if not anchor_ids:
                raise ValueError("--bc_anchor_online: no base demos or online successes found")
            if base_demos and online_succ:
                o_frac = (min(0.75, len(online_succ) / (len(online_succ) + 250.0))
                          if cfg.bc_anchor_online_frac < 0 else float(cfg.bc_anchor_online_frac))
                if cfg.bc_anchor_temp > 0:
                    o_ret = np.array([episodes[i].get("meta", {}).get("return", 0.0) for i in online_succ], np.float64)
                    ow = np.exp((o_ret - o_ret.max()) / cfg.bc_anchor_temp)
                    ow /= ow.sum()
                else:
                    ow = np.full(len(online_succ), 1.0 / len(online_succ), np.float64)
                bw = np.full(len(base_demos), (1.0 - o_frac) / len(base_demos), np.float64)
                anchor_p = np.concatenate([bw, o_frac * ow])
                anchor_p /= anchor_p.sum()
                eff_o = int(round(1.0 / (ow ** 2).sum()))
                log(f"cloning anchor ({o_frac:.0%} online / {1-o_frac:.0%} base): {len(base_demos)} base demos + "
                    f"{len(online_succ)} online successes (eff {eff_o}, temp {cfg.bc_anchor_temp:g}), "
                    f"{anchor_b} clips/step, weight {cfg.bc_anchor:g}", flush=True)
            else:
                log(f"cloning anchor (online+base): {len(base_demos)} base demos + {len(online_succ)} online successes, "
                    f"{anchor_b} clips/step, weight {cfg.bc_anchor:g}", flush=True)
        else:
            anchor_ids = base_demos
            if not anchor_ids:
                raise ValueError("--bc_anchor: the --base_parts data dirs hold no demonstration")
            log(f"cloning anchor: {len(anchor_ids)} demonstrations of the first {cfg.base_parts} data dirs, "
                f"{anchor_b} clips per step, weight {cfg.bc_anchor:g}", flush=True)

    store = None
    demos_t = demo_pt = train_t = val_t = anchor_t = anchor_pt = None
    if cfg.gpu_sampler and dev.type == "cuda":
        store = FastEpisodeStore(episodes, n_train, dev, drop_source_z=True)
        demos_t, demo_pt = store.prepare_ids(demos, demo_p)
        train_t, _ = store.prepare_ids(train_ids)
        val_t, _ = store.prepare_ids(val_ids)
        if anchor_ids:
            anchor_t, anchor_pt = store.prepare_ids(anchor_ids, anchor_p)
        torch.cuda.empty_cache()
        log(f"GPU FastEpisodeStore ready ({len(store.z)} frames, {store.z.nbytes / 2**30:.2f} GiB)", flush=True)

    run = Run(cfg, world, out, writer) if is_main else None
    B_rank = max(2, cfg.batch // world_size)
    half_rank = max(1, B_rank // 2)
    dyn_B_rank = max(1, cfg.dyn_batch // world_size)
    anchor_b_rank = max(1, anchor_b // world_size)
    sched_K = cfg.sched_K if cfg.sched_K > 0 else world.model_cfg["K"]
    demo_mask = torch.cat([torch.ones(half_rank, device=dev),
                           torch.zeros(B_rank - half_rank, device=dev)])
    params = [p for g in opt.param_groups for p in g["params"]]
    sync_rng = np.random.default_rng(cfg.seed)
    t_last = time.time()
    for s in range(1, cfg.steps + 1):
        # 50 % relevant (demonstrations), 50 % uniform -- paper Section 4.1.
        if store is not None:
            rel = store.sample_clips(demos_t, half_rank, T, p_t=demo_pt)
            uni = store.sample_clips(train_t, B_rank - half_rank, T)
            a_clip = store.sample_clips(anchor_t, anchor_b_rank, T, p_t=anchor_pt, max_t=cfg.bc_anchor_early_t, early_frac=cfg.bc_anchor_early_frac) if anchor_ids else None
        else:
            rel = sample_clips(episodes, demos, half_rank, T, rng, dev, p=demo_p)
            uni = sample_clips(episodes, train_ids, B_rank - half_rank, T, rng, dev)
            a_clip = sample_clips(episodes, anchor_ids, anchor_b_rank, T, rng, dev, p=anchor_p) if anchor_ids else None
        clip = {k: torch.cat([rel[k], uni[k]], 0) for k in rel}
        do_log = (s % cfg.log_every == 0)
        sync_raw = do_log and is_main
        dyn_aux = {}
        with torch.autocast("cuda", torch.bfloat16, enabled=bool(cfg.amp)):
            if a_clip is not None:
                # Fuse anchor clips into the SAME student transformer pass (zero cross-batch interaction)
                clip_all = {k: torch.cat([clip[k], a_clip[k]], 0) for k in clip}
                noise_all = (torch.randn_like(clip_all["z"]), torch.randn_like(clip_all["proprio"]))
                h_all = agent_forward(world, heads, clip_all, noise=noise_all, **fwd)
                h, h_a = h_all[:B_rank], h_all[B_rank:]
                t_logits = None
                if teacher is not None:
                    with torch.no_grad():
                        t_noise = (noise_all[0][:B_rank], noise_all[1][:B_rank])
                        t_logits = teacher[1].policy(agent_forward(*teacher, clip, noise=t_noise, **fwd).float())
            else:
                noise = (torch.randn_like(clip["z"]), torch.randn_like(clip["proprio"]))
                h = agent_forward(world, heads, clip, noise=noise, **fwd)
                h_a = None
                t_logits = None
                if teacher is not None:
                    with torch.no_grad():
                        t_logits = teacher[1].policy(agent_forward(*teacher, clip, noise=noise, **fwd).float())
            pol, rew = agent_losses(heads, h.float(), clip, mtp=cfg.mtp, demo_mask=demo_mask,
                                    teacher_logits=t_logits)
            terms = {"policy": pol, "reward": rew}
            if h_a is not None:
                a_tgt, a_msk = mtp_targets(heads.policy.encode(a_clip["a_vec"]), a_clip["valid_a"], cfg.mtp)
                terms["anchor"] = heads.policy.clone_loss(heads.policy(h_a.float()), a_tgt, a_msk)
            if cfg.value_weight > 0:
                terms["value"] = heads.value.loss(heads.value(h.float()), clip["ret"][..., None],
                                                  clip["valid_v"][..., None])
            if fwd_model is not None:
                terms["forward"] = fwd_model.loss(h.float(), clip)
            if cfg.dyn_weight > 0:
                obj = world.objective
                image_batch = sync_rng.random() < cfg.image_batch_prob
                T_dyn = 1 if image_batch else world.window
                if store is not None:
                    batch = store.sample_windows(dyn_B_rank, T_dyn, skip_terminal=image_batch, weights=dyn_w, motion_bias=cfg.dyn_motion_bias)
                else:
                    batch = sample_windows(episodes[:n_train], dyn_B_rank, T_dyn, rng, dev,
                                           skip_terminal=image_batch, weights=dyn_w)
                do_sched = (not image_batch
                            and sync_rng.random() < float(obj.get("sched_sample_prob", 0.0)))
                p_tgt = 0 if image_batch else int(sync_rng.integers(1, T_dyn))
                dyn_terms, dyn_aux = clean_context_loss(
                    world.dyn, batch["z"], align_actions(batch["actions"], T_dyn),
                    p=p_tgt,
                    k_max=world.k_max, K=sched_K, tau_ctx=world.tau_ctx,
                    ctx_noise_min=obj.get("ctx_noise_min") or None,
                    ctx_noise_max=obj.get("ctx_noise_max") or None, do_sched=do_sched,
                    proprio=batch.get("proprio"), bootstrap_frac=cfg.boot_frac,
                    sync_aux=sync_raw)
                terms.update({k: v for k, v in dyn_terms.items() if v is not None})
            loss, raw = combiner(terms, sync_raw=sync_raw)
            if world_size > 1:
                sync_combiner(combiner, world_size)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if world_size > 1:
            allreduce_grads(params, world_size)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()

        if do_log and is_main:
            now = time.time()
            for k, x in raw.items():
                writer.add_scalar(("bc/cross_entropy" if k == "policy" else
                                   "reward/loss" if k == "reward" else
                                   "critic/pretrain_loss" if k == "value" else
                                   "bc/anchor_cross_entropy" if k == "anchor" else
                                   "aux/forward_model_loss" if k == "forward" else f"dyn/{k}"), x, s)
            for k, x in dyn_aux.items():
                writer.add_scalar(f"dyn/{k}", x, s)
            writer.add_scalar("train/loss_total", float(loss.detach()), s)
            writer.add_scalar("train/grad_norm", float(gn), s)
            writer.add_scalar("train/lr", sched.get_last_lr()[0], s)
            if cfg.dyn_lr > 0:
                writer.add_scalar("train/dyn_lr", sched.get_last_lr()[1], s)
            writer.add_scalar("train/steps_per_sec_inst", cfg.log_every / max(now - t_last, 1e-9), s)
            t_last = now

        if s % cfg.eval_every == 0 or s == cfg.steps:
            if is_main:
                m = paper_metrics(world, heads, episodes, val_ids, T=T, batch=B_rank,
                                  n_batches=8, rng=rng, device=dev, term_bin=term_bin,
                                  term_prob=cfg.term_prob,
                                  continues_from_reward=world.continues_from_reward,
                                  store=store, ids_t=val_t, **fwd)
                n_ev = cfg.final_eval_n if s == cfg.steps else cfg.eval_n
                metrics = {"acc_heldout": m["acc"],
                           "reward_heldout": {k: v for k, v in m.items() if k != "acc"}}
                if s == cfg.steps:
                    save(run.out / "checkpoints" / "latest.pt", {"step": s, **metrics})
                if run.envs:
                    metrics.update(run.play(policy, n_ev, dev))
                run.record(s, metrics, save)
                line = f"[{time.strftime('%H:%M:%S')}] HEADS-EVAL step {s}"
                if run.envs:
                    line += (f" greedy SR {metrics['greedy']:.4f} opt {metrics['greedy_opt']:.4f}"
                             f" | sampled SR {metrics['sampled']:.4f} "
                             f"opt {metrics['sampled_opt']:.4f} | return {metrics['greedy_return']:.2f}"
                             f" / {metrics['sampled_return']:.2f} | n={n_ev}")
                log(f"{line} | acc_heldout {m['acc']:.4f} | reward mae {m['mae']:.4f} "
                    f"term_f1 {m['term_f1']:.4f} | {(time.time() - run.t0) / 60:.1f} min", flush=True)
    if world_size > 1:
        dist.barrier()
    if is_main:
        run.finish({"demonstrations": len(demos)})


def main():
    cfg = parse_args()
    rank, local_rank, world_size = init_dist()
    is_main = (rank == 0)
    log = print if is_main else (lambda *a, **kw: None)
    try:
        if world_size > 1:
            cfg.device = f"cuda:{local_rank}"
        torch.manual_seed(cfg.seed + 10007 * rank)
        np.random.seed(cfg.seed + 10007 * rank)
        torch.set_float32_matmul_precision("high")
        dev = torch.device(cfg.device)
        out = Path(cfg.out)
        writer = None
        if is_main:
            (out / "checkpoints").mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(str(out / "tb"), purge_step=0)
        init = None
        if cfg.init_from:
            init = torch.load(cfg.init_from, map_location="cpu", weights_only=False)
            cfg.n_agent, cfg.clip_T = int(init["n_agent"]), int(init["clip_T"])
        world = WorldModel(cfg.dyn, device=cfg.device, n_agent=cfg.n_agent,
                           train=cfg.dyn_lr > 0, data=cfg.data or None)
        if init is not None:
            world.load_dynamics_weights(init["dyn"])
            log(f"continuing from {cfg.init_from}: its transformer and heads", flush=True)
        ds = world.dataset
        if ds.proprio_dim is None:
            raise ValueError("this world model was trained without a proprio stream; the agent reads "
                             "one (open the dataset with a proprio mode and retrain phase 1)")
        if cfg.clip_T <= 0:
            cfg.clip_T = world.window
        if cfg.clip_T > world.window:
            log(f"WARNING: --clip_T {cfg.clip_T} exceeds the {world.window}-frame windows the "
                f"dynamics model was trained on; phase 3 will refuse this checkpoint", flush=True)
        if not 1 <= cfg.clip_T <= world.max_T:
            raise ValueError(f"--clip_T {cfg.clip_T} is outside [1, max_T={world.max_T}] of this "
                             "world model: its positional encoding does not reach that far")

        t0 = time.time()
        check_memory_budget(ds, world.tok, dev, log=log)
        if world_size > 1:
            # Rank 0 writes any missing latent cache files first so other ranks read 100% from cache.
            if is_main:
                episodes = encode_episodes(world.tok, ds, range(len(ds)))
            dist.barrier()
            if not is_main:
                episodes = encode_episodes(world.tok, ds, range(len(ds)))
            dist.barrier()
        else:
            episodes = encode_episodes(world.tok, ds, range(len(ds)))
        if "rewards" not in episodes[0] or "terminals" not in episodes[0]:
            raise ValueError("this dataset records no rewards/terminals, so the reward head cannot be "
                             "trained on it")
        n_train = int(round(len(ds) * (1.0 - cfg.val_frac)))
        if cfg.reward_offset:
            for ep in episodes:
                ep["rewards"] = np.asarray(ep["rewards"], np.float32) + np.float32(cfg.reward_offset)
            log(f"reward head learns the recorded rewards {cfg.reward_offset:+g} per step", flush=True)
        if cfg.value_weight > 0:
            add_returns(episodes, cfg.gamma)
        if cfg.bc_last_part or cfg.bc_last_parts > 0:
            parts = getattr(ds, "parts", None) or [ds]
            n_last = cfg.bc_last_parts if cfg.bc_last_parts > 0 else 1
            online_parts = parts[cfg.base_parts:] if len(parts) > cfg.base_parts else parts
            take = online_parts[-n_last:]
            n_take = sum(len(p) for p in take)
            demos = list(range(max(0, len(ds) - n_take), n_train))
            if not demos:
                raise ValueError("--bc_last_part(s): the selected last data dirs have no training episode "
                                 "(fell into the held-out tail; use --val_frac 0)")
            log(f"demonstrations: all {len(demos)} training episodes of the last {len(take)} data dir(s) "
                f"(distillation of the policy that collected them)", flush=True)
        elif cfg.bc_online_top > 0:
            parts = getattr(ds, "parts", None) or [ds]
            online = list(range(sum(len(p) for p in parts[:cfg.base_parts]), n_train))
            if not online:
                raise ValueError("--bc_online_top: no online data dir (dirs after the base) in training")
            rets = np.array([episodes[i].get("meta", {}).get("return", -np.inf) for i in online])
            thr = np.quantile(rets, 1.0 - cfg.bc_online_top)
            demos = [i for i, r in zip(online, rets) if r >= thr]
            log(f"demonstrations: the top {cfg.bc_online_top:.0%} of the {len(online)} online episodes by return "
                f"({len(demos)}, return >= {thr:.1f}; self-imitation)", flush=True)
        else:
            demos = demonstration_ids(episodes, n_train, cfg.bc_frac, cfg.bc_seed,
                                      log=log, min_return=cfg.bc_min_return)
        log(f"data {world.data_path} encoded in {time.time() - t0:.0f}s | batch {cfg.batch}",
            flush=True)

        rng = np.random.default_rng(cfg.seed + 10007 * rank)
        train(cfg, world, out, writer, episodes, demos, n_train, dev, rng, init=init,
              rank=rank, world_size=world_size)
        if writer is not None:
            writer.close()
    finally:
        cleanup_dist()


if __name__ == "__main__":
    main()
