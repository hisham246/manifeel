"""Roll a trained ManiFlow checkpoint out in the Isaac Gym USB-insertion env and record videos.

Loads the checkpoint (its own config, EMA weights), builds the same env + MultiStep/VideoRecording wrappers the
Isaac Gym baselines are evaluated with (manifeel.env_runner.vistac_pih_runner_unit.ManifeelRunner), and runs the
policy closed-loop. Success = the env's insertion check (plug-socket keypoint distance) fired at any step.

Run inside the container, from the repo root (needs the sibling maniflow repo, see Dockerfile PYTHONPATH):
    python scripts/run_maniflow_inference.py \\
        --checkpoint data/maniflow_usb_40demos/44/checkpoints/latest_epoch1050.ckpt
Videos are written to <output-dir>/media/*.mp4.
"""
import isaacgym  # noqa: F401  (must be imported before torch)

import argparse
import json
import os
import pathlib
import sys
import time

import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

OmegaConf.register_new_resolver('eval', eval, replace=True)
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', '-c', required=True)
    ap.add_argument('--output-dir', '-o', default=None,
                    help='default: <run dir>/eval_output/<checkpoint name>_seed<seed>')
    ap.add_argument('--n-test', type=int, default=5, help='parallel envs (each is one rollout); lower it if the GPU runs out of memory')
    ap.add_argument('--n-test-vis', type=int, default=None, help='how many of them to record as videos (default: all)')
    ap.add_argument('--max-steps', type=int, default=500, help='env steps per rollout (the benchmark default is 500)')
    ap.add_argument('--seed', type=int, default=44, help='env seed (initial conditions); the benchmark uses 100000')
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--isaacgym-cfg', default='isaacgym_config_usb.yaml')
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    ckpt = pathlib.Path(args.checkpoint).resolve()
    out_dir = pathlib.Path(args.output_dir) if args.output_dir else ckpt.parent.parent / 'eval_output' / f'{ckpt.stem}_seed{args.seed}'
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- policy from the checkpoint (same way the training workspace restores it)
    payload = torch.load(open(ckpt, 'rb'), pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=str(out_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(torch.device(args.device)).eval()
    print(f"loaded {ckpt.name}: epoch {workspace.epoch}, {'EMA' if cfg.training.use_ema else 'raw'} weights, "
          f"n_obs_steps={cfg.n_obs_steps} n_action_steps={cfg.n_action_steps}", flush=True)

    # --- env runner (builds the Isaac Gym env; must be created while hydra is initialised)
    from manifeel.env_runner.vistac_pih_runner_unit import ManifeelRunner
    shape_meta = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
    with hydra.initialize_config_dir(config_dir=str(REPO_ROOT / 'manifeel' / 'config'), version_base=None):
        runner = ManifeelRunner(
            output_dir=str(out_dir), shape_meta=shape_meta, isaacgym_cfg_name=args.isaacgym_cfg,
            n_test=args.n_test, n_test_vis=args.n_test_vis if args.n_test_vis is not None else args.n_test,
            test_start_seed=args.seed, max_steps=args.max_steps,
            n_obs_steps=cfg.n_obs_steps, n_action_steps=cfg.n_action_steps, fps=args.fps)

    # keep the per-env rewards (run() only returns their mean) and the closest plug-socket approach of each rollout
    task = runner.env.env.env.envs  # MultiStepWrapper -> VideoRecordingWrapper -> MultipleIsaacEnvWrapper -> TacSLTaskUSB
    thresh_mm = float(task.cfg_task.rl.close_error_thresh) * 1e3
    stats = {'min_dist': torch.full((task.num_envs,), float('inf'), device=task.device)}
    original_compute_reward = task.compute_reward
    def compute_reward():
        original_compute_reward()
        if 'first_plug' not in stats:  # scene right after the first reset: where each env starts
            stats['first_plug'] = task.keypoints_plug.mean(1).clone()
            stats['first_dist'] = torch.norm(task.keypoints_socket - task.keypoints_plug, dim=-1).mean(-1).clone()
        dist = torch.norm(task.keypoints_socket - task.keypoints_plug, dim=-1).mean(-1)
        stats['min_dist'] = torch.minimum(stats['min_dist'], dist)
        stats['last_dist'] = dist.clone()
    task.compute_reward = compute_reward

    captured = {}
    original_get_rewards = runner.env.get_rewards
    def get_rewards():
        captured['rewards'] = original_get_rewards()
        return captured['rewards']
    runner.env.get_rewards = get_rewards

    t0 = time.time()
    log = runner.run(policy)
    elapsed = time.time() - t0

    successes = [bool(np.max(r) > 0) for r in captured['rewards']]
    min_dist_mm = [round(float(x), 1) for x in stats['min_dist'] * 1e3]
    last_dist_mm = [round(float(x), 1) for x in stats['last_dist'] * 1e3]
    videos = sorted(str(p) for p in (out_dir / 'media').glob('*.mp4'))
    result = dict(checkpoint=str(ckpt), epoch=int(workspace.epoch), seed=args.seed, n_test=args.n_test,
                  max_steps=args.max_steps, success_rate=float(np.mean(successes)),
                  per_env_success=successes, closest_plug_socket_dist_mm=min_dist_mm, final_plug_socket_dist_mm=last_dist_mm,
                  initial_plug_pos_mm=(stats['first_plug'] * 1e3).round().tolist(),
                  initial_plug_socket_dist_mm=[round(float(x), 1) for x in stats['first_dist'] * 1e3],
                  success_threshold_mm=round(thresh_mm, 2), videos=videos, seconds=round(elapsed, 1))
    with open(out_dir / 'eval_result.json', 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nRESULT success {sum(successes)}/{len(successes)} ({100 * np.mean(successes):.0f}%)  per env: {successes}")
    print(f"RESULT closest plug-socket distance per env [mm] (success needs < {thresh_mm:.2f}): {min_dist_mm}  final: {last_dist_mm}")
    print(f"RESULT {len(videos)} video(s) in {out_dir / 'media'}")
    for v in videos:
        print('RESULT  ', v)

    # the container runs as root; give the outputs back to whoever owns the checkpoint
    owner = os.stat(ckpt)
    for p in [out_dir, *out_dir.rglob('*')]:
        try:
            os.chown(p, owner.st_uid, owner.st_gid)
        except OSError:
            pass


if __name__ == '__main__':
    main()
