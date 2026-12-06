if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import dill
import threading
import re
import collections

from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to

# ManiFlow's own EMA/scheduler implementations, not diffusion_policy's -- matches what
# maniflow/workspace/train_maniflow_robotwin_workspace.py uses for its own policy class.
from maniflow.model.diffusion.ema_model import EMAModel
from maniflow.model.common.lr_scheduler import get_scheduler

from manifeel.policy.maniflow_usb_policy import ManiFlowUsbPolicy

OmegaConf.register_new_resolver("eval", eval, replace=True)


class TrainManiFlowUsbWorkspace(BaseWorkspace):
    """Adapted from manifeel.workspace.train_diffusion_unet_image_workspace.
    TrainDiffusionUnetImageWorkspace. The dataset/dataloader/checkpoint/logging infra
    is unchanged (those are manifeel/diffusion_policy conventions, not policy-specific).

    The one real difference: ManiFlowUsbPolicy.compute_loss(batch, ema_model) returns
    a (loss, loss_dict) tuple (flow-matching + consistency losses), not a bare scalar
    like DiffusionUnetImagePolicy.compute_loss(batch) -- so the EMA model must be
    threaded into every compute_loss call, and loss_dict's breakdown gets logged too.

    Rollout evaluation is NOT wired up -- there is no ManiFlow-compatible env_runner
    for this task yet, so it's skipped rather than assumed to work. See the TODO below.
    """
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model: ManiFlowUsbPolicy = hydra.utils.instantiate(cfg.policy)

        self.ema_model: ManiFlowUsbPolicy = None
        if cfg.training.use_ema:
            self.ema_model = copy.deepcopy(self.model)

        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=self.model.parameters())

        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        self.resume_training(cfg)

        # configure dataset
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)
        normalizer = dataset.get_normalizer()

        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)

        self.model.set_normalizer(normalizer)
        if cfg.training.use_ema:
            self.ema_model.set_normalizer(normalizer)

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs)
                    // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step - 1
        )

        ema: EMAModel = None
        if cfg.training.use_ema:
            ema = hydra.utils.instantiate(
                cfg.ema,
                model=self.ema_model)

        # TODO: no ManiFlow-compatible env_runner exists yet for this task (manifeel's
        # existing env_runner classes target diffusion_policy-style policies against the
        # old IsaacGym env wrapper, untested against ManiFlowUsbPolicy's predict_action).
        # Wire one up here once that's ready; rollout eval is skipped entirely for now.
        env_runner = None

        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update({"output_dir": self.output_dir})

        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        train_sampling_batch = None

        if cfg.training.debug:
            cfg.training.num_epochs = 2
            cfg.training.max_train_steps = 3
            cfg.training.max_val_steps = 3
            cfg.training.checkpoint_every = 1
            cfg.training.val_every = 1
            cfg.training.sample_every = 1

        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):
                step_log = dict()

                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}",
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        raw_loss, loss_dict = self.model.compute_loss(batch, self.ema_model)

                        if not torch.isfinite(raw_loss):
                            # Seen in practice on this dataset: an isolated NaN loss on
                            # one batch doesn't just hurt that step -- AdamW's exp_avg/
                            # exp_avg_sq buffers are permanent state, so a single NaN
                            # gradient poisons them forever (nan * decay + ... == nan),
                            # silently ending the run many epochs later once enough
                            # parameters are touched. drop_last=True on the train
                            # dataloader (see train_maniflow_usb.yaml) should prevent
                            # the undersized-trailing-batch case that triggered this,
                            # but skip defensively rather than ever step on a bad batch.
                            print(f"[warn] non-finite loss ({raw_loss.item()}) at "
                                  f"global_step={self.global_step}, epoch={self.epoch}, "
                                  f"batch_idx={batch_idx} -- skipping this batch")
                            self.optimizer.zero_grad()
                            continue

                        loss = raw_loss / cfg.training.gradient_accumulate_every
                        loss.backward()

                        if self.global_step % cfg.training.gradient_accumulate_every == 0:
                            # No reference implementation of a DiT/flow-matching backbone
                            # skips this -- omitting it is what let one bad batch's
                            # gradient spike snowball into a permanently NaN model here.
                            torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), max_norm=cfg.training.grad_clip_norm)
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                            # policies with state outside the optimizer (CaMI's momentum key
                            # encoder) update it here; plain ManiFlow has no such hook.
                            if hasattr(self.model, 'after_optimizer_step'):
                                self.model.after_optimizer_step()

                        if cfg.training.use_ema:
                            ema.step(self.model)

                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0],
                            **{f'train_{k}': v for k, v in loss_dict.items()},
                        }

                        is_last_batch = (batch_idx == (len(train_dataloader) - 1))
                        if not is_last_batch:
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                                and batch_idx >= (cfg.training.max_train_steps - 1):
                            break

                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss

                policy = self.model
                if cfg.training.use_ema:
                    policy = self.ema_model
                policy.eval()
                # self.model.compute_loss(batch, self.ema_model) below is ALWAYS the
                # loss actually used for validation (self.model as student, self.ema_model
                # as the consistency-distillation teacher -- that student/teacher
                # relationship is intrinsic to this loss and must NOT be swapped to
                # policy.compute_loss(...), since when use_ema=True that would make the
                # model distill against itself, a degenerate/uninformative version of
                # the consistency term). Previously only `policy` (==self.ema_model when
                # use_ema=True) got .eval() called on it, never self.model itself -- so
                # DiTX's dropout=0.1 stayed ACTIVE throughout "validation," since
                # self.model.eval() was never called. Confirmed by direct trace: val_loss
                # was measurably worse than train_loss largely due to this noise. Only
                # self.model needs the extra eval() call; policy already covers the
                # ema_model case for the sample/predict_action block below.
                self.model.eval()

                # rollout eval intentionally skipped -- see TODO above.

                if (self.epoch % cfg.training.val_every) == 0:
                    with torch.no_grad():
                        val_losses = list()
                        val_totals = list()
                        val_extra = collections.defaultdict(list)
                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}",
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                val_total, val_dict = self.model.compute_loss(batch, self.ema_model)
                                # val_loss (the checkpoint-selection metric) is the ManiFlow flow +
                                # consistency loss only. Policies with auxiliary objectives (CaMI)
                                # report it as 'policy_loss', so it stays comparable with the
                                # baseline; for plain ManiFlow it is just the total loss.
                                val_losses.append(val_dict.get('policy_loss', val_total.item()))
                                val_totals.append(val_total.item())
                                for k, v in val_dict.items():
                                    val_extra[k].append(v)
                                if (cfg.training.max_val_steps is not None) \
                                        and batch_idx >= (cfg.training.max_val_steps - 1):
                                    break
                        if len(val_losses) > 0:
                            val_loss = float(np.mean(val_losses))
                            step_log['val_loss'] = val_loss
                            if 'policy_loss' in val_extra:
                                step_log['val_total_loss'] = float(np.mean(val_totals))
                                for k, v in val_extra.items():
                                    step_log[f'val_{k}'] = float(np.mean(v))

                if (self.epoch % cfg.training.sample_every) == 0:
                    with torch.no_grad():
                        batch = dict_apply(train_sampling_batch, lambda x: x.to(device, non_blocking=True))
                        obs_dict = batch['obs']
                        gt_action = batch['action']

                        result = policy.predict_action(obs_dict)
                        pred_action = result['action_pred']
                        mse = torch.nn.functional.mse_loss(pred_action, gt_action)
                        step_log['train_action_mse_error'] = mse.item()
                        del batch, obs_dict, gt_action, result, pred_action, mse

                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint(epoch=self.epoch)
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                policy.train()
                self.model.train()  # see note above the matching self.model.eval() call

                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

    def save_checkpoint(self, path=None, tag='latest', epoch=0,
                        exclude_keys=None,
                        include_keys=None,
                        use_thread=True):
        if path is None:
            path = pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}_epoch{epoch}.ckpt')
        else:
            path = pathlib.Path(path)
            path = path.with_name(f'{path.stem}_epoch{epoch}.ckpt')
        if exclude_keys is None:
            exclude_keys = tuple(self.exclude_keys)
        if include_keys is None:
            include_keys = tuple(self.include_keys) + ('_output_dir',)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'cfg': self.cfg,
            'state_dicts': dict(),
            'pickles': dict()
        }
        for key, value in self.__dict__.items():
            if hasattr(value, 'state_dict') and hasattr(value, 'load_state_dict'):
                if key not in exclude_keys:
                    if use_thread:
                        payload['state_dicts'][key] = _copy_to_cpu(value.state_dict())
                    else:
                        payload['state_dicts'][key] = value.state_dict()
            elif key in include_keys:
                payload['pickles'][key] = dill.dumps(value)
        if use_thread:
            self._saving_thread = threading.Thread(
                target=lambda: torch.save(payload, path.open('wb'), pickle_module=dill))
            self._saving_thread.start()
        else:
            torch.save(payload, path.open('wb'), pickle_module=dill)
        # keep_n was hardcoded to 3 here, entirely independent of cfg.checkpoint.topk.k --
        # it silently deleted epoch 0/10/20 checkpoints out from under a prior run that
        # asked to keep all of them. Now driven by the same k so there's one source of
        # truth for how many checkpoints survive.
        _prune_checkpoints(path.parent, keep_n=self.cfg.checkpoint.topk.k)
        return str(path.absolute())

    def resume_training(self, cfg):
        if cfg.training.resume:
            print("Resuming training...")
            latest_ckpt_path = self.get_latest_checkpoint_path()
            if latest_ckpt_path is not None:
                print(f"Attempting to resume from checkpoint {latest_ckpt_path}")
                while latest_ckpt_path:
                    try:
                        self.load_checkpoint(path=latest_ckpt_path)
                        print(f"Successfully resumed from checkpoint {latest_ckpt_path}")
                        break
                    except Exception as e:
                        print(f"Failed to load checkpoint {latest_ckpt_path}: {e}")
                        latest_ckpt_path = self.get_previous_checkpoint_path(latest_ckpt_path)
                else:
                    print("No valid checkpoints found. Starting from scratch.")
            else:
                print("No checkpoints found. Starting from scratch.")

    def get_latest_checkpoint_path(self):
        checkpoint_dir = pathlib.Path(self.output_dir).joinpath('checkpoints')
        checkpoint_files = list(checkpoint_dir.glob('*.ckpt'))
        epoch_files = []
        for file in checkpoint_files:
            match = re.search(r'_epoch(\d+)\.ckpt$', file.name)
            if match:
                epoch_files.append((int(match.group(1)), file))
        if epoch_files:
            epoch_files.sort(key=lambda x: x[0], reverse=True)
            return epoch_files[0][1]
        return None

    def get_previous_checkpoint_path(self, current_path):
        checkpoint_dir = pathlib.Path(self.output_dir).joinpath('checkpoints')
        checkpoint_files = list(checkpoint_dir.glob('*.ckpt'))
        epoch_files = []
        for file in checkpoint_files:
            match = re.search(r'_epoch(\d+)\.ckpt$', file.name)
            if match:
                epoch_files.append((int(match.group(1)), file))
        epoch_files.sort(key=lambda x: x[0], reverse=True)
        current_match = re.search(r'_epoch(\d+)\.ckpt$', current_path.name)
        if current_match:
            current_epoch = int(current_match.group(1))
            for epoch, file in epoch_files:
                if epoch < current_epoch:
                    return file
        return None


def _prune_checkpoints(checkpoint_dir, keep_n=3):
    checkpoint_files = list(checkpoint_dir.glob('*.ckpt'))
    epoch_files = []
    for file in checkpoint_files:
        match = re.search(r'_epoch(\d+)\.ckpt$', str(file.name))
        if match:
            epoch_files.append((int(match.group(1)), file))
    epoch_files.sort(key=lambda x: x[0], reverse=True)
    if len(epoch_files) > keep_n:
        for _, file in epoch_files[keep_n:]:
            try:
                file.unlink()
            except Exception as e:
                print(f"Error deleting {file}: {e}")


def _copy_to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to('cpu')
    elif isinstance(x, dict):
        return {k: _copy_to_cpu(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [_copy_to_cpu(k) for k in x]
    else:
        return copy.deepcopy(x)


@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")),
    config_name=pathlib.Path(__file__).stem)
def main(cfg):
    workspace = TrainManiFlowUsbWorkspace(cfg)
    workspace.run()


if __name__ == "__main__":
    main()
