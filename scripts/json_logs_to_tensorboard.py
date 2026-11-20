"""Converts a workspace's logs.json.txt (JsonLogger output, one JSON object per line)
into real TensorBoard event files, so training curves can be viewed with
`tensorboard --logdir ...` -- no training-time TensorBoard logging exists anywhere in
this codebase (neither the ManiFlow nor the diffusion_policy workspaces write
SummaryWriter events), only this JSON-lines log and optional wandb.

Works directly on logs.json.txt from the host filesystem -- no Docker container or
GPU needed, since this is pure log-file post-processing.

Usage:
    python3 scripts/json_logs_to_tensorboard.py data/outputs/maniflow_usb_40demos/44

Then:
    tensorboard --logdir data/outputs/maniflow_usb_40demos/44/tensorboard
"""

import argparse
import json
import math
import pathlib

from torch.utils.tensorboard import SummaryWriter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "run_dir",
        help="A workspace output dir (containing logs.json.txt) or the path to logs.json.txt itself.",
    )
    parser.add_argument(
        "--tag-prefix", default="",
        help="Optional prefix for all scalar tags, e.g. 'train/' (default: none).",
    )
    args_cli = parser.parse_args()

    run_dir = pathlib.Path(args_cli.run_dir)
    log_path = run_dir / "logs.json.txt" if run_dir.is_dir() else run_dir
    if not log_path.is_file():
        raise FileNotFoundError(f"No such file: {log_path}")

    out_dir = (run_dir if run_dir.is_dir() else run_dir.parent) / "tensorboard"
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(out_dir))

    n_lines = 0
    n_skipped_nonfinite = 0
    n_skipped_badjson = 0
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                n_skipped_badjson += 1
                continue

            step = record.get("global_step")
            if step is None:
                continue

            for key, value in record.items():
                if key in ("global_step",):
                    continue
                if not isinstance(value, (int, float)):
                    continue
                if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
                    n_skipped_nonfinite += 1
                    continue
                writer.add_scalar(f"{args_cli.tag_prefix}{key}", value, global_step=step)

            n_lines += 1

    writer.close()

    print(f"Read {n_lines} log lines from {log_path}")
    if n_skipped_badjson:
        print(f"Skipped {n_skipped_badjson} malformed JSON lines")
    if n_skipped_nonfinite:
        print(f"Skipped {n_skipped_nonfinite} NaN/Inf scalar values (logged elsewhere, e.g. the transient "
              f"non-finite-loss batches the training workspace already skips -- see "
              f"train_maniflow_usb_workspace.py's isfinite() guard)")
    print(f"Wrote TensorBoard event files to: {out_dir}")
    print(f"View with: tensorboard --logdir {out_dir}")


if __name__ == "__main__":
    main()
