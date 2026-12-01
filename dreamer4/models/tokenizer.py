"""
Causal video tokenizer for Dreamer 4 — phase 1a of the training chain.

:class:`Encoder` compresses raw video frames into a small continuous latent per
timestep; :class:`Decoder` reconstructs frames from those latents. Both use the
block-causal transformer backbone and are causal in time, so frames can be
decoded one at a time during interactive inference.

Trained by :mod:`dreamer4.train.train_tokenizer` on a reconstruction +
perceptual objective, then FROZEN: the dynamics model, the K=1 fine-tune, the
readout heads and PMPO all run on this latent space, so retraining the
tokenizer invalidates every downstream checkpoint.

Encoder:
    patches (B, T, Np, patch_dim)
      -> linear to d_model
      -> MAE patch masking (training only)
      -> prepend n_latents learned latent tokens
      -> BlockCausalTransformer ("encoder" mask)
      -> take the latent tokens
      -> linear to d_bottleneck -> tanh
    output: z (B, T, n_latents, d_bottleneck) in [-1, 1]

Decoder:
    z (B, T, n_latents, d_bottleneck)
      -> linear to d_model
      -> append n_patches learned query tokens
      -> BlockCausalTransformer ("decoder" or "decoder_cross" mask)
      -> take the patch tokens
      -> linear to patch_dim -> sigmoid
    output: patches (B, T, Np, patch_dim) in [0, 1]

Attention within a timestep: in the encoder the latent tokens read from every
modality while each modality otherwise only sees itself; in the decoder the
patch queries read from the latents ("decoder_cross" lets them read from the
latents only).

:class:`FrozenTokenizer` is the deployment form — a trained checkpoint wrapped
as the pixels <-> packed-latents codec that dynamics training and inference
consume (sliding temporal history + bottleneck packing).

Paper reference: section 3.1, figure 2(a), eq. 5.
"""

from __future__ import annotations
import os

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from dreamer4.models.transformer.modality import Modality, TokenLayout
from dreamer4.models.transformer import BlockCausalTransformer
from dreamer4.models.transformer.transformer import patchify, unpatchify
from dreamer4.utils import pack_bottleneck_to_spatial, unpack_spatial_to_bottleneck


# ---------------------------------------------------------------------------
# MAE Masking
# ---------------------------------------------------------------------------

class MAEReplacer(nn.Module):
    """
    Masked Autoencoding patch dropout.

    During training, randomly masks out image patches by replacing them with
    a learned embedding. The masking probability is sampled per image from
    U(p_min, p_max), so the model sometimes sees fully unmasked inputs
    (the inference regime).

    Args:
        d_model: Dimension of projected patch tokens.
        p_min:   Minimum masking probability (default 0.0).
        p_max:   Maximum masking probability (default 0.9).
    """

    def __init__(self, d_model: int, p_min: float = 0.0, p_max: float = 0.9):
        super().__init__()
        self.p_min = float(p_min)
        self.p_max = float(p_max)
        self.mask_token = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(
        self, patches: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            patches: (B, T, Np, D) projected patch tokens.

        Returns:
            replaced:  (B, T, Np, D) patches with masked positions replaced.
            mae_mask:  (B, T, Np, 1) bool — True where masked (must reconstruct).
        """
        B, T, Np, D = patches.shape
        device = patches.device

        if not self.training or (self.p_min == 0.0 and self.p_max == 0.0):
            mae_mask = torch.zeros(B, T, Np, 1, device=device, dtype=torch.bool)
            return patches, mae_mask

        # Sample per-image masking probability p ~ U(p_min, p_max)
        p = torch.empty(B, T, device=device).uniform_(self.p_min, self.p_max)
        keep_prob = (1.0 - p).unsqueeze(-1)  # (B, T, 1)

        # Bernoulli mask: True = keep, False = mask
        keep = torch.rand(B, T, Np, device=device) < keep_prob  # (B, T, Np)
        mae_mask = (~keep).unsqueeze(-1)  # (B, T, Np, 1) True = masked

        mask_tok = self.mask_token.to(dtype=patches.dtype)
        replaced = torch.where(keep.unsqueeze(-1), patches, mask_tok)

        return replaced, mae_mask


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    """
    Tokenizer encoder: compress video patches into a continuous bottleneck.

    Args:
        patch_dim:     Raw patch vector dimension (patch_size^2 * C).
        d_model:       Transformer hidden dimension.
        n_latents:     Number of learned latent tokens.
        n_patches:     Number of image patches per frame.
        n_heads:       Number of attention heads.
        depth:         Number of transformer layers.
        d_bottleneck:  Bottleneck output dimension per latent token.
        n_kv_heads:    KV heads for GQA (default = n_heads).
        mlp_ratio:     MLP expansion ratio.
        time_every:    Apply time attention every N layers.
        dropout:       Dropout rate.
        use_qk_norm:   Use QKNorm in attention.
        logit_cap:     Logit soft capping value.
        mae_p_min:     Minimum MAE masking probability.
        mae_p_max:     Maximum MAE masking probability.
        max_T:         Maximum time steps for RoPE cache.
        d_proprio:     Optional proprioceptive input width (robot joint state,
                       agent position, ...). When set, one PROPRIO token per
                       timestep is appended after the patches; the "encoder"
                       mask already gives the latent tokens access to it while
                       keeping each modality otherwise self-contained.
    """

    def __init__(
        self,
        *,
        patch_dim: int,
        d_model: int,
        n_latents: int,
        n_patches: int,
        n_heads: int,
        depth: int,
        d_bottleneck: int,
        n_kv_heads: int | None = None,
        mlp_ratio: float = 8/3,
        time_every: int = 1,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        logit_cap: float | None = 50.0,
        mae_p_min: float = 0.0,
        mae_p_max: float = 0.9,
        max_T: int = 256,
        d_proprio: int | None = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_patches = n_patches
        self.d_proprio = d_proprio

        self.patch_proj = nn.Linear(patch_dim, d_model)
        self.bottleneck_proj = nn.Linear(d_model, d_bottleneck)

        self.mae = MAEReplacer(d_model, p_min=mae_p_min, p_max=mae_p_max)

        self.latents = nn.Parameter(torch.empty(n_latents, d_model))
        nn.init.normal_(self.latents, std=0.02)

        segments = [(Modality.IMAGE, n_patches)]
        if d_proprio is not None:
            self.proprio_proj = nn.Linear(d_proprio, d_model)
            segments.append((Modality.PROPRIO, 1))

        layout = TokenLayout(
            n_latents=n_latents,
            segments=tuple(segments),
        )

        self.transformer = BlockCausalTransformer(
            d_model=d_model,
            n_heads=n_heads,
            depth=depth,
            layout=layout,
            space_mode="encoder",
            n_kv_heads=n_kv_heads,
            mlp_ratio=mlp_ratio,
            time_every=time_every,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
            logit_cap=logit_cap,
            max_T=max_T,
        )

    def forward(
        self, patch_tokens: torch.Tensor, proprio: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode one clip of patches into bottleneck latents.

        Args:
            patch_tokens: (B, T, n_patches, patch_dim) raw patch vectors.
            proprio:      (B, T, d_proprio) proprioceptive state; required iff the
                          encoder was built with ``d_proprio``.

        Returns:
            z:        (B, T, n_latents, d_bottleneck) in [-1, 1].
            mae_mask: (B, T, n_patches, 1) bool, True where a patch was masked
                      (all False in eval mode or when masking is disabled).
        """
        B, T, n_patches, _ = patch_tokens.shape
        assert n_patches == self.n_patches
        assert (proprio is not None) == (self.d_proprio is not None), \
            "pass `proprio` iff the encoder was built with d_proprio"

        proj = self.patch_proj(patch_tokens)  # (B, T, n_patches, d_model)
        proj_masked, mae_mask = self.mae(proj)

        lat = self.latents.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)
        parts = [lat, proj_masked]
        if proprio is not None:
            parts.append(self.proprio_proj(proprio).unsqueeze(2))  # (B, T, 1, d_model)
        tokens = torch.cat(parts, dim=2)  # (B, T, n_latents + n_patches (+1), d_model)

        enc = self.transformer(tokens)

        z = torch.tanh(self.bottleneck_proj(enc[:, :, : self.n_latents, :]))
        return z, mae_mask


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class Decoder(nn.Module):
    """
    Tokenizer decoder: reconstruct video patches from bottleneck latents.

    Args:
        d_bottleneck: Bottleneck dimension (input).
        d_model:      Transformer hidden dimension.
        n_latents:    Number of latent tokens.
        n_patches:    Number of image patches per frame.
        patch_dim:    Output patch vector dimension (patch_size^2 * C).
        n_heads:      Number of attention heads.
        depth:        Number of transformer layers.
        n_kv_heads:   KV heads for GQA.
        mlp_ratio:    MLP expansion ratio.
        time_every:   Apply time attention every N layers.
        dropout:      Dropout rate.
        use_qk_norm:  Use QKNorm in attention.
        logit_cap:    Logit soft capping value.
        space_mode:   Attention mask used to decode: "decoder" (patch queries
                      see the other patches and the latents) or "decoder_cross"
                      (patch queries see the latents only, which removes the
                      constant-output shortcut that collapses a naive decoder).
        max_T:        Maximum time steps for RoPE cache.
        d_proprio:    Optional proprioceptive width; when set, one PROPRIO query
                      token is decoded back to the proprio vector.
    """

    def __init__(
        self,
        *,
        d_bottleneck: int,
        d_model: int,
        n_latents: int,
        n_patches: int,
        patch_dim: int,
        n_heads: int,
        depth: int,
        n_kv_heads: int | None = None,
        mlp_ratio: float = 8/3,
        time_every: int = 1,
        dropout: float = 0.0,
        use_qk_norm: bool = True,
        logit_cap: float | None = 50.0,
        space_mode: str = "decoder",
        max_T: int = 256,
        d_proprio: int | None = None,
    ):
        super().__init__()
        self.n_latents = n_latents
        self.n_patches = n_patches
        self.d_proprio = d_proprio

        self.up_proj = nn.Linear(d_bottleneck, d_model)

        self.patch_queries = nn.Parameter(torch.empty(n_patches, d_model))
        nn.init.normal_(self.patch_queries, std=0.02)

        self.patch_head = nn.Linear(d_model, patch_dim)

        segments = [(Modality.IMAGE, n_patches)]
        if d_proprio is not None:
            # one learned PROPRIO query token, decoded back to the proprio
            # vector; both decoder masks handle the extra segment unchanged
            self.proprio_query = nn.Parameter(torch.empty(1, d_model))
            nn.init.normal_(self.proprio_query, std=0.02)
            self.proprio_head = nn.Linear(d_model, d_proprio)
            segments.append((Modality.PROPRIO, 1))

        layout = TokenLayout(
            n_latents=n_latents,
            segments=tuple(segments),
        )

        self.transformer = BlockCausalTransformer(
            d_model=d_model,
            n_heads=n_heads,
            depth=depth,
            layout=layout,
            space_mode=space_mode,
            n_kv_heads=n_kv_heads,
            mlp_ratio=mlp_ratio,
            time_every=time_every,
            dropout=dropout,
            use_qk_norm=use_qk_norm,
            logit_cap=logit_cap,
            max_T=max_T,
        )

    def forward(self, z: torch.Tensor):
        """
        Reconstruct one clip of patches from bottleneck latents.

        Args:
            z: (B, T, n_latents, d_bottleneck) bottleneck representations.

        Returns:
            (B, T, Np, patch_dim) reconstructed patches in [0, 1]; when the decoder
            was built with ``d_proprio``, a tuple ``(patches, proprio_pred)`` with
            proprio_pred (B, T, d_proprio) (linear, no activation).
        """
        B, T, L, _ = z.shape
        assert L == self.n_latents

        lat = self.up_proj(z)  # (B, T, n_latents, d_model)
        qry = self.patch_queries.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1) # (B,T,Np,d_model)
        parts = [lat, qry]
        if self.d_proprio is not None:
            parts.append(self.proprio_query.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1))
        tokens = torch.cat(parts, dim=2)

        x = self.transformer(tokens)
        patches_out = x[:, :, self.n_latents : self.n_latents + self.n_patches, :]
        patches = torch.sigmoid(self.patch_head(patches_out))
        if self.d_proprio is None:
            return patches
        # the PROPRIO query is the last spatial token (appended in __init__)
        proprio_pred = self.proprio_head(x[:, :, -1, :])       # (B, T, d_proprio)
        return patches, proprio_pred


# ---------------------------------------------------------------------------
# Tokenizer (Encoder + Decoder wrapper)
# ---------------------------------------------------------------------------

class Tokenizer(nn.Module):
    """
    Full causal tokenizer: Encoder -> bottleneck -> Decoder.

    This is the training-time form (both halves trainable and differentiable);
    :class:`FrozenTokenizer` is the inference-time wrapper around a checkpoint.

    Args:
        encoder: Encoder instance.
        decoder: Decoder instance.
    """

    def __init__(self, encoder: Encoder, decoder: Decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self, patch_tokens: torch.Tensor, proprio: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode and reconstruct one clip (the tokenizer training forward pass).

        Args:
            patch_tokens: (B, T, Np, patch_dim) raw patch vectors.
            proprio:      (B, T, d_proprio), iff built with proprio support.

        Returns:
            pred:      (B, T, Np, patch_dim) reconstructed patches in [0, 1]
                       (or ``(patches, proprio_pred)`` when the decoder decodes proprio).
            mae_mask:  (B, T, Np, 1) bool mask (True = masked).
        """
        z, mae_mask = self.encoder(patch_tokens, proprio=proprio)
        pred = self.decoder(z)
        return pred, mae_mask

    def encode(self, patch_tokens: torch.Tensor, proprio: torch.Tensor | None = None) -> torch.Tensor:
        """
        Encode patches to bottleneck latents, dropping the MAE mask.

        Args:
            patch_tokens: (B, T, Np, patch_dim) raw patch vectors.
            proprio:      (B, T, d_proprio), iff built with proprio support.

        Returns:
            (B, T, n_latents, d_bottleneck) in [-1, 1]. MAE masking is inactive
            while the module is in eval mode.
        """
        z, _ = self.encoder(patch_tokens, proprio=proprio)
        return z


# ---------------------------------------------------------------------------
# FrozenTokenizer (deployment form: pixels <-> packed dynamics latents)
# ---------------------------------------------------------------------------


class FrozenTokenizer(nn.Module):
    """
    A trained tokenizer, frozen, as a pixels <-> latents codec — the form in
    which dynamics training, imagination and evaluation consume it:

        encode_frames(video (B, T, H, W, C) uint8) -> z (B, T, n_spatial, d_spatial)
        decode_latents(z) -> images (B, T, C, H, W) in [0, 1]

    Sliding history: ``latent[t]`` is the time-attention encoding of the
    ``history`` frames ``[t-history+1 .. t]`` (the last position is taken),
    replicate-padded before the episode start. This decouples the tokenizer's
    temporal receptive field (fixed ``history``) from the dynamics rollout
    horizon: every latent depends on at most ``history`` frames, so encoding is
    a deterministic per-frame function — episodes can be encoded once and
    cached, and the world model can roll arbitrarily far. ``history=1`` is plain
    per-frame encoding (the same code path, a window of one). Decoding slides
    the same window over latents, so dreams are rendered the way they were
    encoded.

    The bottleneck ``(n_latents, d_bottleneck)`` is packed to
    ``(n_spatial, d_bottleneck * pack_k)`` — the tokenizer <-> dynamics
    interface from the paper's appendix A.

    Weights are frozen and the module is kept in eval mode: the latent space
    must stay identical to the one every downstream checkpoint was trained on.

    Args:
        ckpt_path:  ``train_tokenizer`` checkpoint (EMA weights preferred).
        history:    Sliding temporal window w >= 1.
        pack_k:     Bottleneck packing factor (must divide n_latents).
        decoder_ckpt: Optional second checkpoint whose DECODER replaces this
                    one's (e.g. a noise-robust decoder fine-tuned with a frozen
                    encoder). The encoders must match, which is verified —
                    otherwise the decoder would be reading a different latent
                    space.
        device:     Where to run.
    """

    def __init__(self, ckpt_path, *, history: int = 1, pack_k: int = 1,
                 decoder_ckpt=None, device: str | torch.device = "cuda"):
        super().__init__()
        # lazy: the checkpoint loader lives in the trainer module, which
        # imports the model classes above — a top-level import would cycle
        from dreamer4.train.train_tokenizer import load_tokenizer_checkpoint
        tok, ckpt = load_tokenizer_checkpoint(ckpt_path, device=device)
        self.ckpt_path = str(ckpt_path)
        if ckpt["frame_meta"]["d_proprio"] is not None:
            raise ValueError("proprio-decoding tokenizers are not supported as "
                             "a dynamics codec — train the tokenizer with "
                             "data.proprio=none for this use")
        if decoder_ckpt:
            robust, _ = load_tokenizer_checkpoint(decoder_ckpt, device=device)
            enc_a, enc_b = tok.encoder.state_dict(), robust.encoder.state_dict()
            if any(not torch.equal(enc_a[k], enc_b[k]) for k in enc_a):
                raise ValueError(f"{decoder_ckpt} was not fine-tuned from "
                                 f"{ckpt_path}: encoders differ, so its decoder "
                                 "speaks a different latent space")
            tok.decoder = robust.decoder
        meta = ckpt["frame_meta"]
        self.H, self.W, self.C = meta["H"], meta["W"], meta["C"]
        self.patch_size = ckpt["config"]["model"]["patch_size"]
        self.n_latents = ckpt["config"]["model"]["n_latents"]
        self.d_bottleneck = ckpt["config"]["model"]["d_bottleneck"]
        self.history = int(history)
        if not 1 <= self.history <= meta["max_T"]:
            raise ValueError(f"history={history} must be in [1, max_T="
                             f"{meta['max_T']}] of the tokenizer")
        if self.n_latents % pack_k:
            raise ValueError(f"pack_k={pack_k} must divide n_latents={self.n_latents}")
        self.pack_k = int(pack_k)
        self.n_spatial = self.n_latents // self.pack_k
        self.d_spatial = self.d_bottleneck * self.pack_k
        for p in tok.parameters():
            p.requires_grad_(False)
        self.tok = tok.eval()
        self.device = torch.device(device)
        # Fast inference codec on CUDA: bf16 + fused SDPA on the encoder (L=816 -> 2.76x faster, mean|dz| ~1.9e-3).
        # Set D4_FAST_TOK=0 to recover fp32 eager cap=50 encoding.
        self.fast_amp = (self.device.type == "cuda" and os.environ.get("D4_FAST_TOK", "1") != "0")
        if self.fast_amp:
            for m in self.tok.encoder.modules():
                if hasattr(m, "logit_cap"):
                    m.logit_cap = None

    #: Windows per encoder / decoder call. The soft-capped attention materialises its logits, so one
    #: call over every window of a large batch runs out of memory -- decoding a 64-episode, 39-step
    #: dream of 128x256 frames in one call would need ~60 GB.
    max_windows = 64

    def _slide(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, *) -> (B*T, w, *): the causal length-w window ending at each
        position, with the first entry replicated into the w-1 slots before the
        episode start (a static clip — what the tokenizer saw at every start)."""
        B, T = x.shape[:2]
        w = self.history
        if w == 1:
            return x.reshape(B * T, 1, *x.shape[2:])
        pad = x[:, :1].expand(B, w - 1, *x.shape[2:])
        padded = torch.cat([pad, x], dim=1)                    # (B, T+w-1, *)
        windows = padded.unfold(1, w, 1).movedim(-1, 2)        # (B, T, w, *)
        return windows.reshape(B * T, w, *x.shape[2:])

    @torch.no_grad()
    def encode_frames(self, video) -> torch.Tensor:
        """Encode a video to packed dynamics latents.

        Args:
            video: (B, T, H, W, C) uint8, numpy array or tensor.

        Returns:
            (B, T, n_spatial, d_spatial) packed bottleneck latents in [-1, 1].
        """
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(video)
        v = video.to(self.device).float() / 255.0
        v = v.permute(0, 1, 4, 2, 3).contiguous()              # (B,T,C,H,W)
        B, T = v.shape[:2]
        windows = self._slide(v)                               # (B*T,w,C,H,W)
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.fast_amp):
            z = torch.cat([self.tok.encode(patchify(w, self.patch_size))[:, -1]   # last frame per window
                           for w in windows.split(self.max_windows)]).float()
        z = z.reshape(B, T, self.n_latents, self.d_bottleneck)
        return pack_bottleneck_to_spatial(z, n_spatial=self.n_spatial, k=self.pack_k)

    @torch.no_grad()
    def encode_last(self, video) -> torch.Tensor:
        """The latent of each clip's LAST frame, the clip being exactly one history window.

        Args:
            video: (B, history, H, W, C) uint8, numpy array or tensor.

        Returns:
            (B, n_spatial, d_spatial) -- what ``encode_frames(video)[:, -1]`` returns, at
            1/history of the cost: that call encodes a window for every position of the clip.
        """
        if isinstance(video, np.ndarray):
            video = torch.from_numpy(video)
        assert video.shape[1] == self.history, "encode_last takes exactly one history window"
        v = video.to(self.device).float() / 255.0
        v = v.permute(0, 1, 4, 2, 3).contiguous()              # (B,w,C,H,W)
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.fast_amp):
            z = torch.cat([self.tok.encode(patchify(w, self.patch_size))[:, -1]
                           for w in v.split(self.max_windows)]).float()
        z = z.reshape(v.shape[0], 1, self.n_latents, self.d_bottleneck)
        return pack_bottleneck_to_spatial(z, n_spatial=self.n_spatial, k=self.pack_k)[:, 0]

    @torch.no_grad()
    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        """Render packed dynamics latents (B, T, n_spatial, d_spatial) back to
        images (B, T, C, H, W) in [0, 1]."""
        B, T = z.shape[:2]
        latents = unpack_spatial_to_bottleneck(z.to(self.device), k=self.pack_k)
        windows = self._slide(latents)                         # (B*T,w,Nl,Db)
        patches = torch.cat([self.tok.decoder(w)[:, -1]       # last frame per window
                             for w in windows.split(self.max_windows)])
        patches = patches.reshape(B, T, *patches.shape[-2:])
        img = unpatchify(patches, self.H, self.W, C=self.C,
                         patch_size=self.patch_size)
        return img.clamp(0.0, 1.0)
