"""
ManiFlow Policy + CaMI V2 (C-CaNCE physics branch + action-space contrast) for ManiFeel.

Port of robomimic/algo/maniflow_cami_v2.py (cami repo) onto manifeel's ManiFlowUsbPolicy. The
contrastive math lives in manifeel/model/cami_v2.py and is identical; this file is the glue.

Inference (predict_action) is inherited unchanged: force and contact labels are used only in the
training loss, so every existing rollout path (scripts/run_maniflow_inference.py, the Isaac Lab
runner) works with checkpoints from this class as is.

--------------------------------------------------------------------------
Where CaMI attaches
--------------------------------------------------------------------------
DualResNetObsEncoder encodes every frame into e_j in R^D (D = n_keys * 512: front/wrist/TacFF/
state features concatenated). ManiFlow conditions the DiT-X on the first To frames. CaMI
supervises the same encoder:

    physics branch  e_j -> gap head -> phi_hat_j      (frames j = 0..K-1 of the window)
                    |force_j| -> impulse head -> lambda_hat_j
                    anchors (b, j), positive phi_hat_{j+1}, energy E_kl = lambda_hat_k^T phi_hat_l
                    -> InfoNCE over regime negatives
    action branch   z = norm(psi(obs_cond))  vs  a key built from the future action snippet

    L = L_FM + L_CT + w_nce L_CaNCE + w_pen L_pen + w_mag L_mag + w_viol L_viol   (physics)
                    + lambda_s L_state + lambda_t L_traj   |   lambda_sym L_sym     (action)

The policy only sees frames 0..To-1. The physics branch encodes K >= To frames in the SAME encoder
pass (the dataset must supply max(To, K) obs frames: task.dataset.n_obs_frames), so the first To
features are reused for the policy and the extra frames cost one encoder pass each.

Differences from the robomimic version (all deliberate, see the porting notes in the PR):
  * the policy conditioning vector is rebuilt from per-frame features in the encoder's own
    key-first layout, so with cami.enabled=false this class computes exactly what
    ManiFlowUsbPolicy.compute_loss computes (verified in test/test_maniflow_cami_v2.py);
  * time axes of obs / force / contact / action are the same (one SequenceSampler window), so
    there is no obs-vs-dataset frame offset;
  * actions are normalized with the policy's LinearNormalizer (robomimic pre-normalizes in hdf5);
  * the optimizer, gradient clipping, EMA and LR schedule belong to the workspace, which also
    calls after_optimizer_step() for the action-key momentum update.

Batch contract (from ManifeelDataset with force_key set):
    batch['obs'][k]        [B, max(To, K), ...]
    batch['action']        [B, horizon, da]
    batch['force']         [B, horizon, 3]   raw force in Newtons (never normalized)
    batch['contact_label'] [B, horizon]      1.0 where contact
"""
from collections import OrderedDict

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce
from omegaconf import OmegaConf

from maniflow.common.pytorch_util import dict_apply
from manifeel.policy.maniflow_usb_policy import ManiFlowUsbPolicy
from manifeel.model.cami_v2 import (
    ActionSnippetEncoder, build_mlp, _per_anchor_nce, _masked_mean, _profile_weights, _retrieval)


class ManiFlowCaMIV2Policy(ManiFlowUsbPolicy):
    def __init__(self, *args, cami=None, **kwargs):
        # `cami` must NOT reach the parent: its **kwargs are forwarded to the DiT-X at inference.
        super().__init__(*args, **kwargs)

        To = self.n_obs_steps
        self._cami_on = False
        self._phys_on = False
        self._act_on = False
        if cami is None:
            return
        cami = OmegaConf.create(cami)
        lcp, act = cami.lcp, cami.action
        self._lcp, self._act = lcp, act

        self._cami_on = bool(cami.enabled)
        self._phys_on = self._cami_on and bool(lcp.enabled)
        self._act_on = self._cami_on and bool(act.enabled)
        if not self._cami_on:
            return

        enc = self.obs_encoder
        if not hasattr(enc, "encode_frames"):
            raise TypeError("CaMI needs an obs encoder with encode_frames() (DualResNetObsEncoder)")
        self._frame_dim = enc.frame_dim
        assert enc.output_shape()[-1] == To * self._frame_dim, \
            "encoder output {} != n_obs_steps * frame_dim {}".format(enc.output_shape(), To * self._frame_dim)

        # ---- physics branch settings
        self._K = int(lcp.num_frames)
        if self._phys_on and self._K < 2:
            raise ValueError("cami.lcp.num_frames must be >= 2 (consecutive pairs)")
        if self._phys_on and self._K > self.horizon:
            raise ValueError("cami.lcp.num_frames ({}) > horizon ({})".format(self._K, self.horizon))
        if lcp.negative_mode not in ("marginal", "regime"):
            raise ValueError("cami.lcp.negative_mode must be 'marginal' or 'regime'")
        if lcp.anchor_mode not in ("contact", "all"):
            raise ValueError("cami.lcp.anchor_mode must be 'contact' or 'all'")
        if int(lcp.force_dim) != 1:
            raise ValueError("cami.lcp.force_dim must be 1 (impulse head sees the scaled force magnitude)")
        self._phi_max = float(lcp.phi_max) if lcp.phi_max is not None else 0.0

        # ---- action branch settings
        Ta, Tp = self.n_action_steps, self.horizon
        for key, allowed in (("key_inputs", ("actions", "actions_force")),
                             ("loss", ("ema", "symmetric")),
                             ("neg_weighting", ("none", "force_profile")),
                             ("snippet_align", ("next", "executed"))):
            if act[key] not in allowed:
                raise ValueError("cami.action.{} must be one of {}".format(key, allowed))
        self._key_force = (act.key_inputs == "actions_force")
        self._act_sym = (act.loss == "symmetric")
        self._neg_w = (act.neg_weighting == "force_profile")
        if act.snippet_align == "executed":
            self._snip = (To - 1, To - 1 + Ta)                  # a_t .. a_{t+Ta-1}: the executed chunk
        else:
            self._snip = (To, To + int(act.snippet_horizon))    # a_{t+1} .. a_{t+H}
        if self._act_on and self._snip[1] > Tp:
            raise ValueError("action snippet ends at index {} but horizon is {}".format(self._snip[1], Tp))
        if act.negative_mode not in ("marginal", "regime"):
            raise ValueError("cami.action.negative_mode must be 'marginal' or 'regime'")
        if act.contact_definition not in ("window", "anchor"):
            raise ValueError("cami.action.contact_definition must be 'window' or 'anchor'")

        D, d = self._frame_dim, int(act.contrastive_dim)
        if self._phys_on:
            self.gap_encoder = build_mlp(D, list(lcp.gap_hidden_dims), int(lcp.num_contacts))
            self.impulse_encoder = build_mlp(1, list(lcp.impulse_hidden_dims), int(lcp.num_contacts))
        if self._act_on:
            self.state_proj = build_mlp(D * To, list(act.state_proj_hidden_dims), d)
            key_in_dim = self.action_dim + (2 if self._key_force else 0)
            self.action_encoder = ActionSnippetEncoder(
                action_dim=key_in_dim, hidden_dim=int(act.snippet_hidden_dim),
                num_layers=int(act.snippet_num_layers), proj_hidden_dims=list(act.key_proj_hidden_dims),
                out_dim=d)
            if not self._act_sym:
                # momentum copy used as the contrastive key (loss="ema" only): no gradient, updated
                # by after_optimizer_step(). Part of the state dict, so it is checkpointed.
                self.action_encoder_target = copy.deepcopy(self.action_encoder)
                for p in self.action_encoder_target.parameters():
                    p.requires_grad_(False)

    # ------------------------------------------------------------------ helpers
    def obs_frames_needed(self):
        """How many obs frames compute_loss reads (the dataset must provide at least this many)."""
        if self._phys_on:
            return max(self.n_obs_steps, self._K)
        return self.n_obs_steps

    def after_optimizer_step(self):
        """Momentum update of the action-key target encoder; the workspace calls it after each step."""
        if self._act_on and not self._act_sym:
            m = float(self._act.momentum)
            with torch.no_grad():
                for p_t, p in zip(self.action_encoder_target.parameters(),
                                  self.action_encoder.parameters()):
                    p_t.data.mul_(m).add_(p.data, alpha=1.0 - m)

    def _impulse_input(self, force):
        """[B, T, >=3] raw force -> [B, T, 1] scaled, clipped |f_xyz|."""
        lcp = self._lcp
        f = force.float()[..., :3].norm(dim=-1, keepdim=True) / lcp.force_scale
        return f.clamp(max=lcp.force_clip)

    # ------------------------------------------------------------------ ManiFlow losses
    def _policy_losses(self, nactions, vis_cond, ema_model):
        """Flow + consistency losses. Same computation as ManiFlowTransformerImagePolicy.compute_loss
        (copied so CaMI can share one encoder pass); returns the two terms and logging magnitudes."""
        batch_size = nactions.shape[0]
        flow_bs = int(batch_size * self.flow_batch_ratio)
        cons_bs = int(batch_size * self.consistency_batch_ratio)

        ft = self.get_flow_velocity(nactions[:flow_bs], vis_cond=vis_cond[:flow_bs], lang_cond=None)
        v_flow_pred = self.model(
            sample=ft['x_t'], timestep=ft['t'].squeeze(), target_t=ft['target_t'].squeeze(),
            vis_cond=vis_cond[:flow_bs], lang_cond=None)

        sl = slice(flow_bs, flow_bs + cons_bs)
        ct = self.get_consistency_velocity(nactions[sl], vis_cond=vis_cond[sl], lang_cond=None,
                                           ema_model=ema_model)
        v_ct_pred = self.model(
            sample=ct['x_t'], timestep=ct['t'].squeeze(), target_t=ct['target_t'].squeeze(),
            vis_cond=vis_cond[sl], lang_cond=None)

        loss_flow = reduce(F.mse_loss(v_flow_pred, ft['v_target'], reduction='none'),
                           'b ... -> b (...)', 'mean').mean()
        loss_ct = reduce(F.mse_loss(v_ct_pred, ct['v_target'], reduction='none'),
                         'b ... -> b (...)', 'mean').mean()
        mags = {
            'v_flow_pred_magnitude': torch.sqrt(torch.mean(v_flow_pred ** 2)).item(),
            'v_ct_pred_magnitude': torch.sqrt(torch.mean(v_ct_pred ** 2)).item(),
        }
        return loss_flow, loss_ct, mags

    # ------------------------------------------------------------------ physics branch
    def _physics_losses(self, feats, force, contact):
        lcp = self._lcp
        K = self._K
        e = feats[:, :K]                                            # [B, K, D]
        B = e.shape[0]

        raw_phi = self.gap_encoder(e)                               # [B, K, p]
        phi = self._phi_max * torch.sigmoid(raw_phi) if self._phi_max > 0 else raw_phi
        f_in = self._impulse_input(force[:, :K])                    # [B, K, 1]
        lam = F.softplus(self.impulse_encoder(f_in))                # [B, K, p]

        # pair pool: anchor (b, j), j = 0..K-2 ; lambda at j, positive phi at j + 1
        p = phi.shape[-1]
        lam_a = lam[:, :-1].reshape(-1, p)
        phi_p = phi[:, 1:].reshape(-1, p)
        fmag_a = f_in[:, :-1].reshape(-1)          # mag target = |reduced force| (1-d)
        seq_id = torch.arange(B, device=e.device).unsqueeze(1).expand(B, K - 1).reshape(-1)
        cl_a = contact[:, :K][:, :-1].reshape(-1)
        contact_a = cl_a.bool()

        E = lam_a @ phi_p.T                                         # [N, N]
        logits = -E / lcp.beta
        neg_mask = seq_id.unsqueeze(1) != seq_id.unsqueeze(0)
        if lcp.negative_mode == "regime":
            neg_mask = neg_mask & (cl_a.unsqueeze(1) != cl_a.unsqueeze(0))
        has_neg = neg_mask.any(dim=1)
        anchor = (has_neg & contact_a) if lcp.anchor_mode == "contact" else has_neg

        per_anchor = _per_anchor_nce(logits, neg_mask)
        out = OrderedDict()
        out["nce_loss"] = _masked_mean(per_anchor, anchor)
        out["pen_loss"] = torch.clamp(phi_p, max=0.0).pow(2).sum(-1).mean()
        out["mag_loss"] = F.mse_loss(lam_a.sum(-1), fmag_a)
        E_kk = E.diagonal()
        if lcp.anchor_mode == "contact":
            out["viol_loss"] = _masked_mean(E_kk, contact_a)
        else:
            out["viol_loss"] = E_kk.mean()

        with torch.no_grad():
            n_neg = neg_mask.sum(dim=1).float()
            zero = torch.zeros((), device=e.device)
            out["retrieval_acc"] = _retrieval(logits, neg_mask, anchor)
            out["avg_valid_negatives"] = n_neg[anchor].mean() if bool(anchor.any()) else zero
            out["collapse_ceiling"] = torch.log1p(n_neg[anchor]).mean() if bool(anchor.any()) else zero
            out["valid_anchor_fraction"] = anchor.float().mean()
            out["pos_logit_mean"] = logits.diagonal()[anchor].mean() if bool(anchor.any()) else zero
            out["neg_logit_mean"] = logits[neg_mask].mean() if bool(neg_mask.any()) else zero
            # per-regime diagnostics over every anchor that has negatives, whatever anchor_mode is
            cm, fm = has_neg & contact_a, has_neg & ~contact_a
            out["contact_anchor_frac"] = _masked_mean(contact_a.float(), has_neg)
            out["nce_loss_contact"] = _masked_mean(per_anchor, cm)
            out["nce_loss_free"] = _masked_mean(per_anchor, fm)
            out["retrieval_contact"] = _retrieval(logits, neg_mask, cm)
            out["retrieval_free"] = _retrieval(logits, neg_mask, fm)
            out["phi_contact"] = _masked_mean(phi_p.mean(-1), cm)
            out["phi_free"] = _masked_mean(phi_p.mean(-1), fm)
            out["lambda_contact"] = _masked_mean(lam_a.sum(-1), cm)
            out["lambda_free"] = _masked_mean(lam_a.sum(-1), fm)

        if not hasattr(self, "_dbg_phys"):
            self._dbg_phys = True
            print("\n[ManiFlowCaMI DEBUG] physics branch")
            print("  frames K            :", K, "  feats:", tuple(feats.shape))
            print("  phi / lambda        :", tuple(phi.shape), tuple(lam.shape))
            print("  pairs per batch (N) :", E.shape[0])
            print("  negatives min/mean/max:", int(n_neg.min()), float(n_neg.mean()), int(n_neg.max()))
            print("  anchor fraction     :", float(anchor.float().mean()))
        return out

    # ------------------------------------------------------------------ action branch
    def _action_losses(self, obs_cond, actions, force, contact):
        a = self._act
        To = self.n_obs_steps
        s0, s1 = self._snip
        B = actions.shape[0]

        # ---- snippet (and, for the contact-aware key, the matching force / contact profile)
        tau = actions[:, s0:s1]                                   # [B, H, da]
        f_prof = None
        if self._key_force or self._neg_w:
            f_prof = self._impulse_input(force[:, s0:s1])                          # [B, H, 1]
        key_in = tau
        if self._key_force:
            c_prof = (contact[:, s0:s1] > 0.5).float().unsqueeze(-1)               # [B, H, 1]
            key_in = torch.cat([tau, f_prof, c_prof], dim=-1)                       # [B, H, da + 2]

        z = F.normalize(self.state_proj(obs_cond.flatten(start_dim=1)), dim=-1)
        q = F.normalize(self.action_encoder(key_in), dim=-1)

        # ---- negatives
        neg_mask = ~torch.eye(B, dtype=torch.bool, device=actions.device)
        if a.negative_mode == "regime":
            if a.contact_definition == "window":
                c = contact[:, s0:s1].max(dim=1).values > 0.5
            else:
                c = contact[:, To - 1] > 0.5
            neg_mask = neg_mask & (c.unsqueeze(1) != c.unsqueeze(0))
        valid = neg_mask.any(dim=1)

        # ---- soft weights from future force profiles (symmetric in k, l; no gradient)
        log_w, w_mean = None, None
        if self._neg_w:
            log_w, w_mean = _profile_weights(f_prof.squeeze(-1), neg_mask, float(a.neg_weight_tau))

        out = OrderedDict()
        temp = a.temperature
        if self._act_sym:
            # CLIP-style: both directions, both encoders trained, no EMA target
            S = (z @ q.T) / temp
            l_zq = _masked_mean(_per_anchor_nce(S, neg_mask, log_w), valid)
            l_qz = _masked_mean(_per_anchor_nce(S.T, neg_mask.T,
                                                None if log_w is None else log_w.T), valid)
            out["act_loss_sym"] = 0.5 * (l_zq + l_qz)
            with torch.no_grad():
                out["act_retr_state"] = _retrieval(S, neg_mask, valid)      # z -> q
                out["act_retr_key"] = _retrieval(S.T, neg_mask.T, valid)    # q -> z
                out["act_std_q"] = q.std(dim=0).mean()
        else:
            with torch.no_grad():
                y = F.normalize(self.action_encoder_target(key_in), dim=-1)
            S_state = (z @ y.T) / temp
            S_traj = (q @ y.T) / temp
            out["act_loss_state"] = _masked_mean(_per_anchor_nce(S_state, neg_mask, log_w), valid)
            out["act_loss_traj"] = _masked_mean(_per_anchor_nce(S_traj, neg_mask, log_w), valid)
            with torch.no_grad():
                out["act_retr_state"] = _retrieval(S_state, neg_mask, valid)
                out["act_retr_traj"] = _retrieval(S_traj, neg_mask, valid)
                out["act_std_y"] = y.std(dim=0).mean()

        with torch.no_grad():
            n_neg = neg_mask.sum(dim=1).float()
            out["act_valid_frac"] = valid.float().mean()
            out["act_ceiling"] = torch.log1p(n_neg[valid]).mean() if bool(valid.any()) \
                else torch.zeros((), device=actions.device)
            out["act_std_z"] = z.std(dim=0).mean()
            if w_mean is not None:
                out["act_neg_w_mean"] = w_mean

        if not hasattr(self, "_dbg_act"):
            self._dbg_act = True
            print("\n[ManiFlowCaMI DEBUG] action branch")
            print("  key_inputs / loss   :", a.key_inputs, "/", a.loss)
            print("  neg_weighting       :", a.neg_weighting, "  snippet_align:", a.snippet_align,
                  "  indices [{}, {})".format(s0, s1))
            print("  obs_cond / key in   :", tuple(obs_cond.shape), tuple(key_in.shape))
            print("  anchors per batch   :", B, "  mean negatives:", float(n_neg.mean()))
        return out

    # ------------------------------------------------------------------ training
    def compute_loss(self, batch, ema_model=None, **kwargs):
        To = self.n_obs_steps
        nobs = self.normalizer.normalize(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action']).to(self.device)
        B = nactions.shape[0]

        force = contact = None
        if self._cami_on:
            need_force = self._phys_on or (self._act_on and (self._key_force or self._neg_w))
            need_contact = self._phys_on or (self._act_on and (
                self._key_force or self._act.negative_mode == "regime"))
            if (need_force and "force" not in batch) or (need_contact and "contact_label" not in batch):
                raise KeyError("CaMI needs batch['force'] and batch['contact_label']; set "
                               "task.dataset.force_key (see ManifeelDataset)")
            if "force" in batch:
                force = batch["force"].to(self.device).float()
            if "contact_label" in batch:
                contact = batch["contact_label"].to(self.device).float()
                if contact.ndim == 3:
                    contact = contact.squeeze(-1)

        # ---- one encoder pass over max(To, K) frames: [B, F, N_keys, 512]
        n_frames = self.obs_frames_needed()
        first_key = next(iter(nobs.values()))
        if first_key.shape[1] < n_frames:
            raise RuntimeError(
                "obs window has {} frames but CaMI needs {}; set task.dataset.n_obs_frames={}".format(
                    first_key.shape[1], n_frames, n_frames))
        this_nobs = dict_apply(nobs, lambda x: x[:, :n_frames].to(self.device))
        frames = self.obs_encoder.encode_frames(this_nobs)
        # policy conditioning: first To frames in the encoder's own (key-first) flat layout
        cond = self.obs_encoder.frames_to_cond(frames[:, :To])
        vis_cond = cond.reshape(B, -1, self.obs_feature_dim)

        loss_flow, loss_ct, mags = self._policy_losses(nactions, vis_cond, ema_model)
        policy_loss = loss_flow + loss_ct
        total = policy_loss
        losses = OrderedDict(loss_flow=loss_flow, loss_ct=loss_ct)

        if self._phys_on:
            lcp = self._lcp
            feats = frames.flatten(start_dim=2)                     # [B, F, D]
            phys = self._physics_losses(feats, force, contact)
            losses.update(phys)
            total = total + lcp.loss_weight * phys["nce_loss"] + lcp.w_pen * phys["pen_loss"] \
                + lcp.w_mag * phys["mag_loss"] + lcp.w_viol * phys["viol_loss"]
        if self._act_on:
            act = self._act
            acts = self._action_losses(cond, nactions, force, contact)
            losses.update(acts)
            if self._act_sym:
                total = total + act.loss_weight_sym * acts["act_loss_sym"]
            else:
                total = total + act.loss_weight_state * acts["act_loss_state"] \
                    + act.loss_weight_traj * acts["act_loss_traj"]

        loss_dict = {k: float(v) for k, v in losses.items()}
        loss_dict.update(mags)
        loss_dict['policy_loss'] = float(policy_loss)   # flow + consistency only (baseline-comparable)
        loss_dict['bc_loss'] = float(total)
        return total, loss_dict
