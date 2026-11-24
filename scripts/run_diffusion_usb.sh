#!/bin/bash
set -euo pipefail

# Trains the UNMODIFIED diffusion_policy baseline (DiffusionUnetImagePolicy, standard
# DDPM, see manifeel/config/train_diffusion_workspace.yaml) on the same USB task/dataset
# and observation set (front + tactile_force_field_right + state -- visff_usb.yaml) as
# the ManiFlow run in run_maniflow_usb.sh, for a direct comparison. No policy/encoder
# changes -- only the task/dataset/exp_name/epoch overrides differ from that baseline
# config's own defaults (which point at task=vistac_pih_vision_shear and a different
# dataset).
#
# Mirrors run_maniflow_usb.sh's structure exactly -- see that script for the reasoning
# behind --ipc=host, -d (detached), and the absolute path to train.py.

# -------------------------
# User-editable parameters
# -------------------------
SEED=${SEED:-44}
NUM_DEMOS=${NUM_DEMOS:-40}
NUM_EPOCH=${NUM_EPOCH:-300}
CHECKPOINT_EVERY=${CHECKPOINT_EVERY:-10}

DATASET_PATH=${DATASET_PATH:-data/usb_quan_Aug05_contact_manifeel}
TASK_NAME=${TASK_NAME:-visff_usb}

EXP_NAME=${EXP_NAME:-diffusion_usb_${NUM_DEMOS}demos}
IMAGE=${IMAGE:-manifeel-isaaclab:latest}
CONTAINER_NAME=${CONTAINER_NAME:-train_diffusion_usb}

# Optional: export WANDB_API_KEY in your host shell before running this script. Without
# it, wandb.init(mode='online') fails immediately in a non-interactive container -- add
# `logging.mode=disabled` to EXTRA_HYDRA_ARGS below to skip wandb entirely instead.
WANDB_API_KEY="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"
EXTRA_HYDRA_ARGS=${EXTRA_HYDRA_ARGS:-}

# -------------------------
# Derived names
# -------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="data/outputs/${EXP_NAME}/${SEED}"

# checkpoint_every=10, num_epochs=300 -> 30 checkpoints saved. checkpoint.topk.k=30
# keeps all of them (same keep_n fix just applied to _prune_checkpoints -- without
# this override the yaml's own k=5 would still prune down to 5).
HYDRA_ARGS=(
  "--config-dir=."
  "--config-name=train_diffusion_workspace.yaml"
  "task=${TASK_NAME}"
  "exp_name=${EXP_NAME}"
  "dataset_path=${DATASET_PATH}"
  "training.seed=${SEED}"
  "training.num_epochs=${NUM_EPOCH}"
  "training.checkpoint_every=${CHECKPOINT_EVERY}"
  "checkpoint.topk.k=30"
  "task.dataset.max_train_episodes=${NUM_DEMOS}"
  "hydra.run.dir=${OUT_DIR}"
)

echo "Launching detached container '${CONTAINER_NAME}'..."
echo "Hydra run dir (host-visible, inside the repo): ${REPO_ROOT}/${OUT_DIR}"

docker run -d --gpus all \
  --name "${CONTAINER_NAME}" \
  --ipc=host \
  -v "${REPO_ROOT}:/workspace/manifeel" \
  -e WANDB_API_KEY="${WANDB_API_KEY}" \
  --entrypoint bash \
  "${IMAGE}" \
  -c "cd /workspace/manifeel && uv run isaaclab -p /workspace/manifeel/train.py ${HYDRA_ARGS[*]} ${EXTRA_HYDRA_ARGS}"

echo ""
echo "Started. Useful commands:"
echo "  docker logs -f ${CONTAINER_NAME}                 # follow training output"
echo "  tail -f ${OUT_DIR}/logs.json.txt                 # same, from the host (no docker needed)"
echo "  docker stop ${CONTAINER_NAME}                    # stop training early"
echo "  docker ps -a --filter name=${CONTAINER_NAME}      # check it's still running (or see why it exited)"
echo "  docker rm ${CONTAINER_NAME}                       # clean up after it's done/crashed and you've seen the logs"
