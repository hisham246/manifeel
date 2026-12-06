"""
End-to-end checks for ManiFlow + CaMI V2 on the real USB dataset (run from the repo root; needs the
sibling maniflow repo and diffusion_policy on PYTHONPATH, and data/usb_quan_Aug05_contact_v3):

    python test/test_maniflow_cami_v2.py [--device cuda:0] [--config train_maniflow_cami_v2_usb]

Checks
  1. dataset: obs has max(To, K) frames; force / contact_label share the action time axis
  2. encoder: frames_to_cond(encode_frames(.)) == DualResNetObsEncoder.forward(.) for To frames
  3. control: with cami.enabled=false the loss is identical to ManiFlowUsbPolicy.compute_loss
  4. CaMI on: finite loss, every branch reports, gradients reach the encoder and the CaMI heads
  5. momentum hook moves the target encoder; one optimizer step changes the policy
  6. checkpoint keys: baseline weights are a strict subset of the CaMI policy's
  7. inference: predict_action is inherited and works without force / contact
"""
import argparse
import copy
import pathlib
import sys

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OmegaConf.register_new_resolver("eval", eval, replace=True)

from diffusion_policy.common.pytorch_util import dict_apply  # noqa: E402
from manifeel.policy.maniflow_usb_policy import ManiFlowUsbPolicy  # noqa: E402


def ok(msg):
    print("[ OK ] " + msg, flush=True)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)
    ok(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--config", default="train_maniflow_cami_v2_usb")
    ap.add_argument("--overrides", nargs="*", default=[])
    args = ap.parse_args()
    dev = torch.device(args.device)

    with hydra.initialize_config_dir(config_dir=str(ROOT / "manifeel" / "config"), version_base=None):
        # small DiT-X: this checks plumbing, not capacity
        cfg = hydra.compose(config_name=args.config, overrides=[
            "policy.n_layer=2", "policy.n_emb=128", "policy.n_head=4", "task.dataset.max_train_episodes=10",
            *args.overrides])
    OmegaConf.resolve(cfg)
    To, K = cfg.n_obs_steps, cfg.policy.cami.lcp.num_frames

    # ---------------------------------------------------------------- 1. dataset
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    sample = dataset[0]
    first_obs = next(iter(sample["obs"].values()))
    phys = bool(cfg.policy.cami.enabled and cfg.policy.cami.lcp.enabled)
    want_frames = max(To, K) if phys else To     # the physics branch is what needs the extra frames
    check(first_obs.shape[0] == want_frames,
          f"obs frames {tuple(first_obs.shape)} == {want_frames} (To={To}, K={K}, physics branch {'on' if phys else 'off'})")
    H = cfg.horizon
    check(sample["action"].shape[0] == H and sample["force"].shape == (H, 3) and
          sample["contact_label"].shape == (H,), "force [H,3], contact_label [H] share the action horizon")
    mag = sample["force"].norm(dim=-1)
    check(torch.equal(sample["contact_label"], (mag > cfg.task.dataset.contact_threshold).float()),
          "contact_label == |force| > threshold")
    check("force" not in sample["obs"] and cfg.task.dataset.force_key not in cfg.task.shape_meta.obs,
          "force is training-only (not an obs key)")
    loader = DataLoader(dataset, batch_size=cfg.dataloader.batch_size, shuffle=True, drop_last=True)
    batches = [dict_apply(b, lambda x: x.to(dev)) for _, b in zip(range(3), loader)]
    contact_frac = float(np.mean([b["contact_label"].mean().item() for b in batches]))
    print(f"       contact fraction over {len(batches)} train batches: {contact_frac:.2f}")
    batch = batches[0]

    normalizer = dataset.get_normalizer()
    policy = hydra.utils.instantiate(cfg.policy)
    policy.set_normalizer(normalizer)
    policy.to(dev)

    # ---------------------------------------------------------------- 2. encoder equivalence
    enc = policy.obs_encoder
    enc.eval()
    obs_To = {k: v[:, :To] for k, v in policy.normalizer.normalize(batch["obs"]).items()}
    with torch.no_grad():
        torch.manual_seed(0)
        ref = enc(obs_To)
        torch.manual_seed(0)
        frames = enc.encode_frames(obs_To)
        got = enc.frames_to_cond(frames)
    check(frames.shape == (batch["action"].shape[0], To, enc.n_feature_keys, 512),
          f"encode_frames shape {tuple(frames.shape)}")
    check(torch.allclose(ref, got, atol=1e-5), f"frames_to_cond == forward (max abs diff {(ref - got).abs().max():.2e})")

    # ---------------------------------------------------------------- 3. control run == baseline
    base_cfg = OmegaConf.to_container(cfg.policy, resolve=True)
    base_cfg.pop("cami")
    base_cfg["_target_"] = "manifeel.policy.maniflow_usb_policy.ManiFlowUsbPolicy"
    baseline = hydra.utils.instantiate(OmegaConf.create(base_cfg))
    baseline.set_normalizer(normalizer)
    baseline.to(dev)
    missing, unexpected = baseline.load_state_dict(policy.state_dict(), strict=False)
    check(not missing, "baseline weights are a subset of the CaMI policy's state dict (no missing keys)")
    print("       CaMI-only keys:", sorted({k.split('.')[0] for k in unexpected}))

    off = copy.deepcopy(cfg.policy)
    off.cami.enabled = False
    control = hydra.utils.instantiate(off)
    control.set_normalizer(normalizer)
    control.to(dev)
    control.load_state_dict(baseline.state_dict(), strict=False)
    for m in (baseline, control):
        m.eval()
    ema_b, ema_c = copy.deepcopy(baseline), copy.deepcopy(control)
    with torch.no_grad():
        torch.manual_seed(1)
        loss_b, d_b = baseline.compute_loss(batch, ema_b)
        torch.manual_seed(1)
        loss_c, d_c = control.compute_loss(batch, ema_c)
    check(abs(loss_b.item() - loss_c.item()) < 1e-5,
          f"cami.enabled=false loss {loss_c.item():.6f} == ManiFlowUsbPolicy {loss_b.item():.6f}")
    check(abs(d_b["loss_flow"] - d_c["loss_flow"]) < 1e-5 and abs(d_b["loss_ct"] - d_c["loss_ct"]) < 1e-5,
          "flow / consistency terms match individually")

    # ---------------------------------------------------------------- 4. CaMI on
    policy.train()
    ema = copy.deepcopy(policy)
    policy.zero_grad()
    total, ld = policy.compute_loss(batch, ema)
    check(bool(torch.isfinite(total)), f"total loss finite ({total.item():.4f}; policy_loss {ld['policy_loss']:.4f})")
    if policy._cami_on:
        check(total.item() > ld["policy_loss"], "CaMI terms add to the policy loss")
    else:
        check(abs(total.item() - ld["policy_loss"]) < 1e-6, "cami.enabled=false: total == policy loss")
    want = []
    if policy._phys_on:
        want += ["nce_loss", "pen_loss", "mag_loss", "viol_loss", "retrieval_acc", "valid_anchor_fraction"]
    if policy._act_on:
        want += ["act_loss_sym"] if policy._act_sym else ["act_loss_state", "act_loss_traj"]
    check(all(k in ld for k in want), f"loss dict reports {want}")
    print("       " + "  ".join(f"{k}={ld[k]:.3f}" for k in want))
    if policy._phys_on:
        print(f"       valid_anchor_fraction={ld['valid_anchor_fraction']:.2f} "
              f"avg_valid_negatives={ld['avg_valid_negatives']:.1f}")
    total.backward()

    def has_grad(mod):
        return any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())

    # The DiT-X output layers are zero-initialised, so at init the flow loss alone sends exactly zero
    # gradient to the encoder; with CaMI on, the contrastive terms do.
    if policy._cami_on:
        check(has_grad(policy.obs_encoder), "gradients reach the obs encoder")
    check(has_grad(policy.model), "gradients reach the DiT-X")
    if policy._phys_on:
        check(has_grad(policy.gap_encoder) and has_grad(policy.impulse_encoder), "gradients reach gap / impulse heads")
    if policy._act_on:
        check(has_grad(policy.state_proj) and has_grad(policy.action_encoder), "gradients reach state_proj / action_encoder")
        if not policy._act_sym:
            check(not any(p.requires_grad for p in policy.action_encoder_target.parameters()),
                  "action_encoder_target is frozen")

    # ---------------------------------------------------------------- 5. step + momentum hook
    before = copy.deepcopy(policy.state_dict())
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-3)
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
    opt.step()
    policy.after_optimizer_step()
    after = policy.state_dict()
    check(any(not torch.equal(before[k], after[k]) for k in before if k.startswith("model.")),
          "optimizer step changes the DiT-X")
    if policy._act_on and not policy._act_sym:
        moved = any(not torch.equal(before[k], after[k]) for k in before if k.startswith("action_encoder_target."))
        check(moved, "after_optimizer_step() moves the momentum target")

    # ---------------------------------------------------------------- 6. val-mode loss (no grad)
    policy.eval()
    with torch.no_grad():
        v_total, v_ld = policy.compute_loss(batch, ema)
    check(bool(torch.isfinite(v_total)) and "policy_loss" in v_ld, "compute_loss works under eval / no_grad (validation)")

    # ---------------------------------------------------------------- 7. inference
    obs = {k: v[:, :To] for k, v in batch["obs"].items()}
    with torch.no_grad():
        out = policy.predict_action(obs)
    check(out["action"].shape == (batch["action"].shape[0], cfg.n_action_steps, 6),
          f"predict_action without force/contact -> {tuple(out['action'].shape)}")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
