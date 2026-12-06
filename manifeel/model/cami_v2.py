"""
Building blocks for ManiFlow + CaMI V2 (C-CaNCE physics branch + action-space contrast).

Ported verbatim from robomimic/algo/maniflow_cami_v2.py (the cami repo) so the contrastive math is
identical between the two code bases; only the glue (policy class) differs, see
manifeel/policy/maniflow_cami_v2_policy.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(input_dim, hidden_dims, output_dim):
    layers, d = [], input_dim
    for h in hidden_dims:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, output_dim))
    return nn.Sequential(*layers)


class ActionSnippetEncoder(nn.Module):
    """LSTM over the future action snippet [B, H, da] -> projection -> [B, d] (unnormalized)."""

    def __init__(self, action_dim, hidden_dim, num_layers, proj_hidden_dims, out_dim):
        super(ActionSnippetEncoder, self).__init__()
        self.lstm = nn.LSTM(input_size=action_dim, hidden_size=hidden_dim,
                            num_layers=num_layers, batch_first=True)
        self.proj = build_mlp(hidden_dim, list(proj_hidden_dims), out_dim)

    def forward(self, snippet):
        _, (h_n, _) = self.lstm(snippet)
        return self.proj(h_n[-1])


def _per_anchor_nce(logits, neg_mask, log_w=None):
    """
    logits [N, N] (row = anchor, diagonal = positive) -> per-anchor InfoNCE loss [N].
    log_w [N, N] (optional): log of per-negative weights, i.e. the denominator uses
    sum_l W_kl exp(s_kl) instead of sum_l exp(s_kl).
    """
    pos = logits.diagonal()
    neg = logits if log_w is None else logits + log_w
    neg = neg.masked_fill(~neg_mask, float("-inf"))
    log_denom = torch.logsumexp(torch.cat([pos.unsqueeze(1), neg], dim=1), dim=1)
    return log_denom - pos


def _masked_mean(x, mask):
    if bool(mask.any()):
        return x[mask].mean()
    return x.sum() * 0.0


@torch.no_grad()
def _profile_weights(profile, neg_mask, tau_factor, eps=1e-6):
    """
    Neil's soft negative weights from future force profiles.
    profile [B, H] scaled force magnitudes -> (log W [B, B], mean W over valid negatives).
    D_kl = mean_h Huber(profile_k,h - profile_l,h);  W_kl = 1 - exp(-D_kl / tau_c),
    tau_c = tau_factor * median(D over valid negatives).
    """
    diff = profile.unsqueeze(1) - profile.unsqueeze(0)                    # [B, B, H]
    D = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1.0).mean(-1)
    if bool(neg_mask.any()):
        tau = tau_factor * D[neg_mask].median().clamp_min(eps)
    else:
        tau = torch.ones((), device=profile.device)
    W = 1.0 - torch.exp(-D / tau)
    w_mean = W[neg_mask].mean() if bool(neg_mask.any()) else torch.zeros((), device=profile.device)
    return torch.log(W.clamp_min(eps)), w_mean


@torch.no_grad()
def _retrieval(logits, neg_mask, mask):
    if not bool(mask.any()):
        return torch.zeros((), device=logits.device)
    pos = logits.diagonal()
    max_neg = logits.masked_fill(~neg_mask, float("-inf")).max(dim=1).values
    return (pos > max_neg).float()[mask].mean()
