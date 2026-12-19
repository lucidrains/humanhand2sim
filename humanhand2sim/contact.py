"""
Bipartite Embodiment x Environment Contact Anticipation.

Combines:
  - Attention-based contact planning (He et al., "Humanoid Mobility via Attention-based Contacts",
    arXiv:2610.31608, 2026; attention-contact-planning): embodiment queries cross-attending over
    egocentric environment keypoints with a learned no-contact slot, Talking-Heads, and AF2 gating.
  - Discrete-time survival hazards (survival-rl / supermimic-pytorch): right-censored time-to-first-contact
    `hazard_nll` on embodiment keypoints and `hazard_nll` / per-hand `competitive_hazard_nll` on local
    environment keypoints.
"""

from __future__ import annotations

from typing import NamedTuple

import einx
import torch
from einops import einsum, rearrange, repeat
from torch import Tensor, arange, cat, nn, zeros
from torch.nn import Linear, Module, Parameter
from torch_einops_utils import masked_mean
from x_mlps_pytorch import MLP

from supermimic_pytorch.contact_aux import competitive_hazard_nll, first_contact_bins, hazard_nll

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# data containers

class BipartiteContactSpec(NamedTuple):
    num_emb: int
    num_env: int
    env_dim: int
    competitive_groups: tuple[tuple[int, ...], ...] = ()

class BipartiteContactStats(NamedTuple):
    loss: float
    emb_loss: float
    env_loss: float
    where_loss: float
    emb_acc: float
    env_acc: float
    where_acc: float

# attention-contact-planning primitives (He et al., 2026)

class FiLM(Module):
    def __init__(self, dim: int, cond_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = MLP(cond_dim, hidden_dim, dim * 2)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        gamma, beta = self.net(cond).chunk(2, dim = -1)
        scaled = einx.multiply('b i d, b d -> b i d', x, gamma + 1.)
        return einx.add('b i d, b d -> b i d', scaled, beta)

class TalkingHeads(Module):
    """Residual 1x1 conv over attention heads (Shazeer et al., 2020; He et al., 2026)."""

    def __init__(self, heads: int, hidden_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(heads, hidden_dim, 1, bias = False),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, heads, 1, bias = False)
        )
        nn.init.zeros_(self.net[-1].weight)

    def forward(self, logits: Tensor) -> Tensor:
        return self.net(logits) + logits

class BipartiteCrossAttention(Module):
    """Embodiment queries attending over environment keypoints + learned no-contact slot at index 0."""

    def __init__(self, dim: int = 64, heads: int = 4, dim_head: int = 16, talking_heads: bool = True):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.no_contact_kv = Parameter(zeros(dim))
        self.talking_heads = TalkingHeads(heads, max(4, heads * 2)) if talking_heads else None

        self.to_q = Linear(dim, inner, bias = False)
        self.to_kv = Linear(dim, inner * 2, bias = False)
        self.to_gate = Linear(dim, inner)
        nn.init.zeros_(self.to_gate.weight)
        nn.init.constant_(self.to_gate.bias, 1.)
        self.to_out = Linear(inner, dim)

    def forward(self, emb_q: Tensor, env_tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b = emb_q.shape[0]
        no_c = repeat(self.no_contact_kv, 'd -> b 1 d', b = b)
        kv_in = cat((no_c, env_tokens), dim = 1)

        q = rearrange(self.to_q(emb_q), 'b i (h d) -> b h i d', h = self.heads)
        k, v = self.to_kv(kv_in).chunk(2, dim = -1)
        k = rearrange(k, 'b j (h d) -> b h j d', h = self.heads)
        v = rearrange(v, 'b j (h d) -> b h j d', h = self.heads)

        logits = einsum(q, k, 'b h i d, b h j d -> b h i j') * self.scale
        if exists(self.talking_heads):
            logits = self.talking_heads(logits)

        probs = logits.softmax(dim = -1)
        out = einsum(probs, v, 'b h i j, b h j d -> b h i d')
        gate = rearrange(self.to_gate(emb_q), 'b i (h d) -> b h i d', h = self.heads).sigmoid()
        body_feat = self.to_out(rearrange(out * gate, 'b h i d -> b i (h d)'))
        return body_feat, logits, probs

def bipartite_where_loss(attn_logits: Tensor, target_pairs: Tensor, valid_mask: Tensor) -> Tensor:
    """Spatial contact cross-entropy with column 0 = no-contact and right-censoring mask."""
    row_sum = target_pairs.sum(dim = -1, keepdim = True)
    no_c = (row_sum <= 0.).float()
    norm_pairs = target_pairs / row_sum.clamp(min = 1e-8)
    target = cat((no_c, norm_pairs * (1. - no_c)), dim = -1)
    log_p = attn_logits.log_softmax(dim = -1)
    ce = -einsum(log_p, target, 'n h i j, n i j -> n h i')
    return masked_mean(ce, rearrange(valid_mask.bool(), 'n i -> n 1 i'))

# bipartite survival-hazard contact anticipation head

class BipartiteContactHead(Module):
    """
    Factorized Embodiment x Environment Survival-Hazard Contact Anticipation head.

    - Embodiment queries (`num_emb`) cross-attend over local environment keypoints (`num_env`) + no-contact slot.
    - Predicts:
        1. WHERE (`bipartite_where_loss`): first-onset spatial contact distribution per embodiment keypoint.
        2. WHEN embodiment (`hazard_nll`): right-censored time-to-first-contact survival hazard per effector.
        3. WHEN environment (`hazard_nll` or grouped `competitive_hazard_nll`): time-to-first-contact hazard
           per local environment keypoint (e.g. target key/string vs adjacent graze slots).
    - Emits a bounded `[0, 1]` forecast vector via `make_plan_vec` for direct ACP-style policy conditioning.
    """

    def __init__(
        self,
        ctx_dim: int,
        spec: BipartiteContactSpec,
        *,
        dim: int = 64,
        heads: int = 4,
        num_bins: int = 4,
        bin_width: int = 5,
        onset_only: bool = True,
        env_competitive: bool = False,
        dim_action: int = 0,
        where_loss_weight: float = 0.5
    ):
        super().__init__()
        self.spec = spec
        self.num_emb = spec.num_emb
        self.num_env = spec.num_env
        self.num_bins = num_bins
        self.bin_width = bin_width
        self.horizon = num_bins * bin_width
        self.onset_only = onset_only
        self.env_competitive_groups = spec.competitive_groups if env_competitive else ()
        self.dim_action = dim_action
        self.where_loss_weight = float(where_loss_weight)

        cond_in = ctx_dim + (32 if dim_action > 0 else 0)
        self.act_embed = nn.Sequential(Linear(dim_action, 32), nn.SiLU()) if dim_action > 0 else None
        self.body_embed = Parameter(torch.randn(spec.num_emb, dim) * 0.02)
        self.emb_film = FiLM(dim, cond_in, hidden_dim = 64)
        self.env_proj = nn.Sequential(Linear(spec.env_dim, dim), nn.SiLU())
        self.env_film = FiLM(dim, cond_in, hidden_dim = 64)
        self.cross_attn = BipartiteCrossAttention(dim = dim, heads = heads, dim_head = max(8, dim // heads))

        self.to_emb_hazard = MLP(dim * 2, dim, num_bins, activation = nn.SiLU())
        self.to_env_hazard = MLP(dim * 2, dim, num_bins, activation = nn.SiLU())

        self.plan_dim = spec.num_emb * num_bins + spec.num_env * num_bins + spec.num_emb + spec.num_emb * spec.num_env

    def forward(self, ctx: Tensor, env_raw: Tensor, action: Tensor | None = None) -> dict[str, Tensor]:
        b = ctx.shape[0]
        cond = cat((ctx, self.act_embed(action)), dim = -1) if (exists(self.act_embed) and exists(action)) else ctx

        emb_q = self.emb_film(repeat(self.body_embed, 'i d -> b i d', b = b), cond)
        env_t = self.env_film(self.env_proj(env_raw), cond)
        body_feat, attn_logits, contact_probs = self.cross_attn(emb_q, env_t)

        emb_logits = self.to_emb_hazard(cat((emb_q, body_feat), dim = -1))
        mean_spatial = contact_probs[..., 1:].mean(dim = 1)
        env_from_body = einsum(mean_spatial, emb_q, 'b i j, b i d -> b j d')
        env_logits = self.to_env_hazard(cat((env_t, env_from_body), dim = -1))

        return dict(
            emb_logits = emb_logits,
            env_logits = env_logits,
            attn_logits = attn_logits,
            contact_probs = contact_probs
        )

    @staticmethod
    def hazard_to_cum_hit(logits: Tensor) -> Tensor:
        surv = (1. - logits.sigmoid()).clamp(min = 1e-6).cumprod(dim = -1)
        return 1. - surv

    def make_plan_vec(self, out: dict[str, Tensor]) -> Tensor:
        emb_hit = rearrange(self.hazard_to_cum_hit(out['emb_logits']), 'b i k -> b (i k)')
        env_hit = rearrange(self.hazard_to_cum_hit(out['env_logits']), 'b j k -> b (j k)')
        mean_probs = out['contact_probs'].mean(dim = 1)
        p_contact = 1. - mean_probs[..., 0]
        p_where = rearrange(mean_probs[..., 1:], 'b i j -> b (i j)')
        return cat((emb_hit, env_hit, p_contact, p_where), dim = -1)

    def compute_loss(self, out: dict[str, Tensor], targets: dict[str, Tensor]) -> tuple[Tensor, BipartiteContactStats]:
        l_emb = hazard_nll(out['emb_logits'], targets['emb_reach'], targets['emb_cutoff'])

        if self.env_competitive_groups:
            group_losses = [
                competitive_hazard_nll(
                    out['env_logits'][:, list(grp)],
                    targets['env_reach'][:, list(grp)],
                    targets['env_cutoff'][:, list(grp)]
                )
                for grp in self.env_competitive_groups
            ]
            l_env = sum(group_losses) / len(group_losses)
        else:
            l_env = hazard_nll(out['env_logits'], targets['env_reach'], targets['env_cutoff'])

        l_where = bipartite_where_loss(out['attn_logits'], targets['where_pairs'], targets['where_mask'])
        total = l_emb + l_env + self.where_loss_weight * l_where

        with torch.no_grad():
            emb_valid = targets['emb_cutoff'] > 0
            emb_tgt = (targets['emb_reach'] >= 0) & emb_valid
            emb_pred = self.hazard_to_cum_hit(out['emb_logits'])[..., -1] >= 0.5
            emb_acc = masked_mean((emb_pred == emb_tgt).float(), emb_valid).item()

            env_valid = targets['env_cutoff'] > 0
            env_tgt = (targets['env_reach'] >= 0) & env_valid
            env_pred = self.hazard_to_cum_hit(out['env_logits'])[..., -1] >= 0.5
            env_acc = masked_mean((env_pred == env_tgt).float(), env_valid).item()

            hit_mask = targets['where_mask'] & (targets['where_pairs'].sum(dim = -1) > 0.)
            if hit_mask.any().item():
                pred_j = out['attn_logits'].mean(dim = 1)[..., 1:].argmax(dim = -1)
                tgt_j = targets['where_pairs'].argmax(dim = -1)
                where_acc = masked_mean((pred_j == tgt_j).float(), hit_mask).item()
            else:
                where_acc = 0.

        return total, BipartiteContactStats(
            loss = total.item(),
            emb_loss = l_emb.item(),
            env_loss = l_env.item(),
            where_loss = l_where.item(),
            emb_acc = emb_acc,
            env_acc = env_acc,
            where_acc = where_acc
        )

# rollout target construction (right-censored + done-masked + onset-only)

def build_bipartite_contact_targets(
    head: BipartiteContactHead,
    emb_c: Tensor,
    env_c: Tensor,
    pair_c: Tensor,
    dones: Tensor | None = None,
    *,
    init_emb: Tensor | None = None,
    init_env: Tensor | None = None
) -> dict[str, Tensor]:
    """Build right-censored embodiment/environment survival-hazard & first-onset spatial targets."""
    b, h, n_emb = emb_c.shape
    n_env = env_c.shape[-1]
    hc = head.horizon
    dev = emb_c.device

    emb_win = emb_c.new_zeros((b, h, hc, n_emb))
    env_win = env_c.new_zeros((b, h, hc, n_env))
    pair_win = pair_c.new_zeros((b, h, hc, n_emb, n_env))
    sm_win = torch.zeros((b, h, hc), dtype = torch.bool, device = dev)

    for t in range(h):
        k_max = min(hc, h - t)
        emb_win[:, t, :k_max] = emb_c[:, t : t + k_max]
        env_win[:, t, :k_max] = env_c[:, t : t + k_max]
        pair_win[:, t, :k_max] = pair_c[:, t : t + k_max]
        if exists(dones):
            d_slice = dones[:, t : t + k_max] > 0.5
            prior_done = torch.zeros_like(d_slice)
            if k_max > 1:
                prior_done[:, 1:] = d_slice[:, :-1].cummax(dim = 1).values
            sm_win[:, t, :k_max] = ~prior_done
        else:
            sm_win[:, t, :k_max] = True

    def prev_state(c, c0):
        base0 = default(c0, torch.zeros_like(c[:, 0]))
        prev = c[:, :-1]
        if exists(dones):
            prev = einx.where('b h, b h c, b h c -> b h c', dones[:, :-1] > 0.5, torch.zeros_like(prev), prev)
        return rearrange(cat((base0[:, None, :], prev), dim = 1), 'b h c -> (b h) c')

    cur_emb = prev_state(emb_c, init_emb) if head.onset_only else None
    cur_env = prev_state(env_c, init_env) if head.onset_only else None
    sm_flat = rearrange(sm_win, 'b h k -> (b h) k')

    emb_win_f = rearrange(emb_win, 'b h k i -> (b h) k i')
    env_win_f = rearrange(env_win, 'b h k j -> (b h) k j')
    pair_win_f = rearrange(pair_win, 'b h k i j -> (b h) k i j')

    emb_reach, emb_cut = first_contact_bins(
        emb_win_f, head.num_bins, head.bin_width,
        onset_only = head.onset_only, current_contacts = cur_emb, step_mask = sm_flat
    )
    env_reach, env_cut = first_contact_bins(
        env_win_f, head.num_bins, head.bin_width,
        onset_only = head.onset_only, current_contacts = cur_env, step_mask = sm_flat
    )

    emb_bin = emb_win_f >= 0.5
    if head.onset_only:
        prev_in = cat((cur_emb[:, None, :] >= 0.5, emb_bin[:, :-1]), dim = 1)
        onsets = emb_bin & ~prev_in
    else:
        onsets = emb_bin
    onsets = onsets & sm_flat[:, :, None]
    has_hit = onsets.any(dim = 1)
    first_step = onsets.float().argmax(dim = 1)

    n_tot = emb_win_f.shape[0]
    n_idx = arange(n_tot, device = dev)[:, None].expand(n_tot, n_emb)
    i_idx = arange(n_emb, device = dev)[None, :].expand(n_tot, n_emb)
    where_pairs = pair_win_f[n_idx, first_step, i_idx] * has_hit[:, :, None].float()
    where_mask = has_hit | (emb_cut >= head.num_bins)

    return dict(
        emb_reach = emb_reach,
        emb_cutoff = emb_cut,
        env_reach = env_reach,
        env_cutoff = env_cut,
        where_pairs = where_pairs,
        where_mask = where_mask
    )

def mean_bipartite_stats(stats_list: list[BipartiteContactStats]) -> BipartiteContactStats | None:
    if not stats_list:
        return None
    n = len(stats_list)
    return BipartiteContactStats(
        loss = sum(s.loss for s in stats_list) / n,
        emb_loss = sum(s.emb_loss for s in stats_list) / n,
        env_loss = sum(s.env_loss for s in stats_list) / n,
        where_loss = sum(s.where_loss for s in stats_list) / n,
        emb_acc = sum(s.emb_acc for s in stats_list) / n,
        env_acc = sum(s.env_acc for s in stats_list) / n,
        where_acc = sum(s.where_acc for s in stats_list) / n
    )
