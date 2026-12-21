# Last modified: 2026-03-04
#
# Copyright 2026 Jiawei Wang, SJZU. All rights reserved.
#
# This file has been modified from the original version.
# Original copyright (c) 2023 Bingxin Ke, ETH Zurich. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# --------------------------------------------------------------------------
# If you find this code useful, we kindly ask you to cite our paper in your work.
# Please find bibtex at: https://github.com/prs-eth/Marigold#-citation
# If you use or adapt this code, please attribute to https://github.com/prs-eth/marigold.
# More information about the method can be found at https://marigoldmonodepth.github.io
# --------------------------------------------------------------------------


import logging
import json
import os
import shutil
from datetime import datetime
from typing import List, Union

import numpy as np
import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch.nn import Conv2d
from torch.nn.parameter import Parameter
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image

from apdepth.apdepth_pipeline import ApDepthPipeline, ApDepthDepthOutput
from apdepth.geometry import build_geometry, extract_prior, load_geometry, predict_latent
from src.util import metric
from src.util.data_loader import skip_first_batches
from src.util.logging_util import tb_logger, eval_dic_to_text
from src.util.loss import get_loss
from src.util.far_supervision import masked_loss, prepare_far_supervision, skyline_ranking_loss, skyline_targets
from src.util.lr_scheduler import IterExponential
from src.util.metric import MetricTracker
from src.util.alignment import align_depth_least_square
from src.util.seeding import generate_seed_sequence
from src.util.sdwt_loss import SD2SDWTObjective


class ApDepthTrainer:
    FREQUENCY_LOSS_START_ITER = 20000

    def __init__(
        self,
        cfg: OmegaConf,
        model: ApDepthPipeline,
        train_dataloader: DataLoader,
        device,
        base_ckpt_dir,
        out_dir_ckpt,
        out_dir_eval,
        out_dir_vis,
        accumulation_steps: int,
        val_dataloaders: List[DataLoader] = None,
        vis_dataloaders: List[DataLoader] = None,
    ):
        self.cfg: OmegaConf = cfg
        self.model: ApDepthPipeline = model
        self.device = device
        self.seed: Union[int, None] = (
            self.cfg.trainer.init_seed
        )  # used to generate seed sequence, set to `None` to train w/o seeding

        self.out_dir_ckpt = out_dir_ckpt
        self.out_dir_eval = out_dir_eval
        self.out_dir_vis = out_dir_vis
        self.train_loader: DataLoader = train_dataloader
        self.val_loaders: List[DataLoader] = val_dataloaders
        self.vis_loaders: List[DataLoader] = vis_dataloaders
        self.accumulation_steps: int = accumulation_steps

        # Adapt input layers
        if 8 != self.model.unet.config["in_channels"]:
            self._replace_unet_conv_in()

        # Encode empty text prompt
        self.model.encode_empty_text()
        self.empty_text_embed = self.model.empty_text_embed.detach().clone().to(device)

        if self.cfg.trainer.get("enable_xformers", True) and self.device.type == "cuda":
            try:
                self.model.unet.enable_xformers_memory_efficient_attention()
            except (ImportError, ModuleNotFoundError):
                logging.info("xFormers unavailable; using PyTorch attention")
        if self.cfg.trainer.get("gradient_checkpointing", False):
            self.model.unet.enable_gradient_checkpointing()

        # Trainability
        self.model.vae.requires_grad_(False)
        self.model.text_encoder.requires_grad_(False)
        self.model.unet.requires_grad_(True)

        sdwt_cfg = self.cfg.get("sdwt_loss", {})
        self.stage2_loss = (
            SD2SDWTObjective(**dict(sdwt_cfg.get("kwargs", {})))
            if sdwt_cfg.get("enabled", False)
            else None
        )
        sdwt_frequency_cfg = self.cfg.get("sdwt_frequency_loss", {})
        self.sdwt_frequency_enabled = bool(sdwt_frequency_cfg.get("enabled", False))
        self.sdwt_frequency_start_iter = int(sdwt_frequency_cfg.get("start_iter", 8000))
        self.sdwt_frequency_ramp_iters = int(sdwt_frequency_cfg.get("ramp_iters", 4000))
        self.sdwt_frequency_final_weight = float(
            sdwt_frequency_cfg.get("final_weight", 0.2)
        )
        if self.sdwt_frequency_enabled:
            if self.stage2_loss is None:
                raise ValueError("sdwt_frequency_loss requires sdwt_loss.enabled=true")
            if (
                self.sdwt_frequency_start_iter < 0
                or self.sdwt_frequency_ramp_iters <= 0
            ):
                raise ValueError(
                    "sdwt_frequency_loss needs start_iter >= 0 and ramp_iters > 0"
                )
            if (
                not np.isfinite(self.sdwt_frequency_final_weight)
                or self.sdwt_frequency_final_weight < 0
            ):
                raise ValueError(
                    "sdwt_frequency_loss.final_weight must be finite and nonnegative"
                )
        decoder_cfg = self.cfg.get("vae_decoder", {})
        self.train_decoder = bool(decoder_cfg.get("enabled", False))
        self.has_finetuned_vae = self.train_decoder
        self.decoder_start_iter = int(decoder_cfg.get("start_iter", 0))
        self.decoder_params = []
        if self.train_decoder:
            if (
                self.decoder_start_iter < 0
                or self.decoder_start_iter >= self.cfg.max_iter
            ):
                raise ValueError(
                    "vae_decoder.start_iter must be within the training run"
                )
            self.decoder_params = list(self.model.vae.decoder.parameters()) + list(
                self.model.vae.post_quant_conv.parameters()
            )
        self.max_grad_norm = self.cfg.trainer.get("max_grad_norm", None)
        if self.max_grad_norm is not None and (
            not np.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("trainer.max_grad_norm must be finite and positive")

        # Optimizer !should be defined after input layer is adapted
        lr = self.cfg.lr
        groups = [{"params": list(self.model.unet.parameters()), "lr": lr}]
        geometry_cfg = OmegaConf.to_container(self.cfg.geometry, resolve=True) if "geometry" in self.cfg else None
        self.model.geometry = build_geometry(self.model.unet, geometry_cfg)
        if self.model.geometry is not None:
            self.model.geometry.to(device)
            groups[0]["params"].extend(self.model.geometry.parameters())
            logging.info("Training DA2 geometry branches: %s", geometry_cfg)
        if self.train_decoder:
            decoder_lr = float(decoder_cfg.get("lr", lr * 0.1))
            if not np.isfinite(decoder_lr) or decoder_lr <= 0:
                raise ValueError("vae_decoder.lr must be finite and positive")
            groups.append({"params": self.decoder_params, "lr": decoder_lr})
        self.optimizer = Adam(groups, lr=lr)

        # LR scheduler
        lr_func = IterExponential(
            total_iter_length=self.cfg.lr_scheduler.kwargs.total_iter,
            final_ratio=self.cfg.lr_scheduler.kwargs.final_ratio,
            warmup_steps=self.cfg.lr_scheduler.kwargs.warmup_steps,
        )
        self.lr_scheduler = LambdaLR(optimizer=self.optimizer, lr_lambda=lr_func)

        # Loss
        self.loss = get_loss(loss_name=self.cfg.loss.name, **self.cfg.loss.kwargs)
        self.l1_loss = get_loss(
            loss_name=self.cfg.l1_loss.name, **self.cfg.l1_loss.kwargs
        )
        self.latent_freq_loss = get_loss(
            loss_name=self.cfg.latent_freq_loss.name, **self.cfg.latent_freq_loss.kwargs
        )
        self.gradual_loss_transition = self.cfg.latent_freq_loss.get(
            "gradual_transition", False
        )
        if not isinstance(self.gradual_loss_transition, bool):
            raise TypeError("latent_freq_loss.gradual_transition must be a boolean")

        far_cfg = self.cfg.get("far_depth_supervision", {})
        self.far_enabled = bool(far_cfg.get("enabled", False))
        self.far_weight = float(far_cfg.get("weight", 0.5))
        skyline_cfg = self.cfg.get("skyline_supervision", {})
        self.skyline_enabled = skyline_cfg.get("enabled", False)
        if self.skyline_enabled:
            self.skyline_margin = float(skyline_cfg.margin)
            self.skyline_radius = skyline_cfg.radius
            self.skyline_weight = float(skyline_cfg.weight)
            if not self.far_enabled or not 0 < self.skyline_margin < 2:
                raise ValueError("Skyline supervision requires far supervision and a margin in (0, 2)")
            if not isinstance(self.skyline_radius, int) or self.skyline_radius < 2:
                raise ValueError("Skyline radius must be an integer >= 2")
            if not np.isfinite(self.skyline_weight) or self.skyline_weight <= 0:
                raise ValueError("Skyline weight must be positive and finite")
        if self.far_enabled:
            if not np.isfinite(self.far_weight) or self.far_weight <= 0:
                raise ValueError(
                    "far_depth_supervision.weight must be finite and positive"
                )
            norm = self.cfg.depth_normalization
            if not (
                norm.type == "scale_shift_depth"
                and norm.clip
                and norm.norm_min == -1.0
                and norm.norm_max == 1.0
            ):
                raise ValueError(
                    "Far supervision requires clipped linear depth in [-1, 1]"
                )

        # Eval metrics
        self.metric_funcs = [getattr(metric, _met) for _met in cfg.eval.eval_metrics]
        self.train_metrics = MetricTracker(
            "loss",
            "latent_freq_loss",
            "freq_loss_weight",
            "far_loss",
            "far_pixel_ratio",
            "far_latent_ratio",
            *(["skyline_loss", "skyline_pair_ratio"] if self.skyline_enabled else []),
            *(
                [
                    "latent_mse",
                    "pixel_l1",
                    "gradient_loss",
                    "sdwt_loss",
                    "sdwt_weight",
                    "latent_weight",
                    "pixel_weight",
                    "gradient_weight",
                ]
                if self.stage2_loss is not None
                else []
            ),
        )
        self.val_metrics = MetricTracker(*[m.__name__ for m in self.metric_funcs])

        # main metric for best checkpoint saving
        self.main_val_metric = cfg.validation.main_val_metric
        self.main_val_metric_goal = cfg.validation.main_val_metric_goal
        assert (
            self.main_val_metric in cfg.eval.eval_metrics
        ), f"Main eval metric `{self.main_val_metric}` not found in evaluation metrics."
        self.best_metric = 1e8 if "minimize" == self.main_val_metric_goal else -1e8

        # Settings
        self.max_epoch = self.cfg.max_epoch
        self.max_iter = self.cfg.max_iter
        self.gradient_accumulation_steps = accumulation_steps
        self.gt_depth_type = self.cfg.gt_depth_type
        self.gt_mask_type = self.cfg.gt_mask_type
        self.save_period = self.cfg.trainer.save_period
        self.backup_period = self.cfg.trainer.backup_period
        self.val_period = self.cfg.trainer.validation_period
        self.vis_period = self.cfg.trainer.visualization_period

        # Internal variables
        self.epoch = 1
        self.n_batch_in_epoch = 0  # batch index in the epoch, used when resume training
        self.effective_iter = 0  # how many times optimizer.step() is called
        self.in_evaluation = False
        self.global_seed_sequence: List = []  # consistent global seed sequence, used to seed random generator, to ensure consistency when resuming

    def _replace_unet_conv_in(self):
        # replace the first layer to accept 8 in_channels
        _weight = self.model.unet.conv_in.weight.clone()  # [320, 4, 3, 3]
        _bias = self.model.unet.conv_in.bias.clone()  # [320]
        _weight = _weight.repeat((1, 2, 1, 1))  # Keep selected channel(s)
        # half the activation magnitude
        _weight *= 0.5
        # new conv_in channel
        _n_convin_out_channel = self.model.unet.conv_in.out_channels
        _new_conv_in = Conv2d(
            8, _n_convin_out_channel, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)
        )
        _new_conv_in.weight = Parameter(_weight)
        _new_conv_in.bias = Parameter(_bias)
        self.model.unet.conv_in = _new_conv_in
        logging.info("Unet conv_in layer is replaced")
        # replace config
        self.model.unet.register_to_config(in_channels=8)
        logging.info("Unet config is updated")
        return

    def _set_training_mode(self):
        self.model.unet.train()
        if self.model.geometry is not None:
            self.model.geometry.train()
        self.model.vae.eval()
        active = self.train_decoder and self.effective_iter >= self.decoder_start_iter
        for param in self.decoder_params:
            param.requires_grad_(active)
        self.model.vae.decoder.train(active)
        self.model.vae.post_quant_conv.train(active)

    def train(self, t_end=None):
        logging.info("Start training")

        device = self.device
        self.model.to(device)

        if self.in_evaluation:
            logging.info(
                "Last evaluation was not finished, will do evaluation before continue training."
            )
            self.validate()

        self.train_metrics.reset()
        accumulated_step = 0
        crop_schedule = getattr(getattr(self.train_loader, "batch_sampler", None), "crop_schedule", None)
        crop_count = hypersim_count = 0

        for epoch in range(self.epoch, self.max_epoch + 1):
            self.epoch = epoch
            logging.debug(f"epoch: {self.epoch}")
            if crop_schedule is not None:
                # SkipBatchSampler enumerates from the start even on a mid-epoch resume.
                crop_schedule.epoch_start_microbatch = (
                    self.effective_iter * self.gradient_accumulation_steps
                    + accumulated_step - self.n_batch_in_epoch
                )

            # Skip previous batches when resume
            for batch in skip_first_batches(self.train_loader, self.n_batch_in_epoch):
                if "native_crop_applied" in batch:
                    applied = batch["native_crop_applied"]
                    crop_count += applied.sum().item()
                    hypersim_count += applied.numel()
                self._set_training_mode()
                # >>> With gradient accumulation >>>
                # Get data
                rgb = batch["rgb_norm"].to(device)
                depth_gt_for_latent = batch[self.gt_depth_type].to(device)
                depth_da2, features = extract_prior(self.model, rgb)
                depth_da2 = depth_da2.to(device)

                if self.gt_mask_type is not None:
                    valid_mask_for_latent = batch[self.gt_mask_type].to(device)
                    if self.far_enabled:
                        far_mask = batch["known_far_mask"].to(device).bool()
                        far_mask = far_mask & ~valid_mask_for_latent
                    else:
                        far_mask = torch.zeros_like(
                            valid_mask_for_latent, dtype=torch.bool
                        )
                    sky = None
                    if self.skyline_enabled and "sky_mask" in batch:
                        semantic_sky = batch["sky_mask"].to(device).bool()
                        # Trust metric GT in case of a class/depth disagreement.
                        sky = semantic_sky & ~valid_mask_for_latent
                        foreground = (valid_mask_for_latent | far_mask) & ~semantic_sky
                        far_mask = far_mask | sky
                    depth_gt_for_latent, valid_mask_down, far_mask_down, _ = (
                        prepare_far_supervision(
                            depth_gt_for_latent, valid_mask_for_latent, far_mask
                        )
                    )
                    valid_mask_down = valid_mask_down.repeat((1, 4, 1, 1))
                    if sky is not None:
                        depth_gt_for_latent = skyline_targets(
                            depth_gt_for_latent, sky, foreground, self.skyline_margin
                        )
                    far_mask_down = far_mask_down.repeat((1, 4, 1, 1))
                else:
                    raise NotImplementedError

                batch_size = rgb.shape[0]

                with torch.no_grad():
                    # Encode image
                    rgb_latent = self.model.encode_rgb(rgb)  # [B, 4, h, w]
                    # Encode DA2 depth
                    depth_da2_latent = self.model.encode_rgb(depth_da2)  # [B, 4, h, w]
                    # Encode GT depth
                    gt_depth_latent = self.encode_depth(
                        depth_gt_for_latent
                    )  # [B, 4, h, w]

                # Text embedding
                text_embed = self.empty_text_embed.to(device).repeat(
                    (batch_size, 1, 1)
                )  # [B, 77, 1024]

                unet_input = torch.cat(
                    [depth_da2_latent, rgb_latent], dim=1
                ).float()  # [B, 8, h, w]

                # Predict the output
                depth_pred = predict_latent(self.model, unet_input, text_embed, features)
                del features
                if torch.isnan(depth_pred).any():
                    logging.warning("model_pred contains NaN.")

                # Decode depth
                depth = self.model.decode_depth(depth_pred)
                depth_gt_for_loss = depth_gt_for_latent

                torch.cuda.empty_cache()

                loss, freq_loss, freq_loss_weight, far_loss = self._compute_depth_loss(
                    depth_pred,
                    gt_depth_latent,
                    depth,
                    depth_gt_for_loss,
                    valid_mask_down,
                    valid_mask_for_latent,
                    far_mask_down,
                    far_mask,
                )
                if sky is not None:
                    ranking, pairs = skyline_ranking_loss(
                        depth, sky, foreground, self.skyline_margin, self.skyline_radius
                    )
                    loss = loss + self.skyline_weight * ranking
                    self.train_metrics.update("skyline_loss", ranking.item())
                    self.train_metrics.update("skyline_pair_ratio", pairs.float().mean().item())
                self.train_metrics.update("loss", loss.item())
                self.train_metrics.update("latent_freq_loss", freq_loss.item())
                self.train_metrics.update("freq_loss_weight", freq_loss_weight)
                self.train_metrics.update("far_loss", far_loss.item())
                self.train_metrics.update(
                    "far_pixel_ratio", far_mask.float().mean().item()
                )
                self.train_metrics.update(
                    "far_latent_ratio", far_mask_down.float().mean().item()
                )

                loss = loss / self.gradient_accumulation_steps
                loss.backward()
                accumulated_step += 1

                del (
                    depth,
                    depth_pred,
                    unet_input,
                    text_embed,
                    depth_da2_latent,
                    rgb_latent,
                )
                torch.cuda.empty_cache()

                self.n_batch_in_epoch += 1
                # Practical batch end

                # Perform optimization step
                if accumulated_step >= self.gradient_accumulation_steps:
                    if self.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            [
                                p
                                for group in self.optimizer.param_groups
                                for p in group["params"]
                                if p.requires_grad
                            ],
                            self.max_grad_norm,
                            error_if_nonfinite=True,
                        )
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()
                    accumulated_step = 0

                    self.effective_iter += 1

                    # Log to tensorboard
                    accumulated_metrics = self.train_metrics.result()
                    if crop_schedule is not None:
                        accumulated_metrics["hypersim_crop_probability"] = crop_schedule.probability(
                            self.n_batch_in_epoch - 1
                        )
                        if hypersim_count:
                            accumulated_metrics["hypersim_crop_ratio"] = crop_count / hypersim_count
                        crop_count = hypersim_count = 0
                    loss_to_log = accumulated_metrics["loss"]

                    tb_logger.log_dic(
                        {f"train/{k}": v for k, v in accumulated_metrics.items()},
                        global_step=self.effective_iter,
                    )
                    tb_logger.writer.add_scalar(
                        "lr",
                        self.lr_scheduler.get_last_lr()[0],
                        global_step=self.effective_iter,
                    )
                    tb_logger.writer.add_scalar(
                        "n_batch_in_epoch",
                        self.n_batch_in_epoch,
                        global_step=self.effective_iter,
                    )
                    logging.info(
                        f"iter {self.effective_iter:5d} (epoch {epoch:2d}): loss={loss_to_log:.5f}"
                    )
                    self.train_metrics.reset()

                    # Per-step callback
                    self._train_step_callback()

                    # End of training
                    if self.max_iter > 0 and self.effective_iter >= self.max_iter:
                        self.save_checkpoint(
                            ckpt_name=self._get_backup_ckpt_name(),
                            save_train_state=False,
                        )
                        logging.info("Training ended.")
                        return
                    # Time's up
                    elif t_end is not None and datetime.now() >= t_end:
                        self.save_checkpoint(ckpt_name="latest", save_train_state=True)
                        logging.info("Time is up, training paused.")
                        return

                    torch.cuda.empty_cache()
                    # <<< Effective batch end <<<

            # Epoch end
            self.n_batch_in_epoch = 0

    def _compute_depth_loss(
        self,
        pred_latent,
        target_latent,
        pred_depth,
        target_depth,
        valid_latent,
        valid_pixel,
        far_latent,
        far_pixel,
    ):
        # Preserve the original valid-GT objective and its normalization.
        reconstruction_loss = pred_latent.new_zeros(())
        freq_loss = pred_latent.new_zeros(())
        freq_loss_weight = self._get_frequency_loss_weight()
        if self.stage2_loss is None:
            reconstruction_loss_weight = 1.0 - freq_loss_weight
        else:
            reconstruction_loss_weight = 0.0

        if self.stage2_loss is None and reconstruction_loss_weight > 0:
            reconstruction_loss = masked_loss(
                self.loss, pred_latent.float(), target_latent.float(), valid_latent
            )
            reconstruction_loss = reconstruction_loss + masked_loss(
                self.l1_loss, pred_depth.float(), target_depth.float(), valid_pixel
            )
        if self.stage2_loss is None and freq_loss_weight > 0:
            freq_loss = self.latent_freq_loss(
                pred_latent.float(), target_latent.float(), valid_latent
            )

        loss = reconstruction_loss_weight * reconstruction_loss
        loss = loss + (
            freq_loss_weight * self.cfg.latent_freq_loss.get("lambda", 1.0) * freq_loss
        )

        if self.stage2_loss is not None:
            loss, terms = self.stage2_loss(
                pred_latent,
                target_latent,
                pred_depth,
                target_depth,
                valid_latent,
                valid_pixel,
                self.effective_iter,
            )
            if freq_loss_weight > 0:
                freq_loss = self.latent_freq_loss(
                    pred_latent.float(), target_latent.float(), valid_latent
                )
                loss = loss + freq_loss_weight * freq_loss
            for key, value in terms.items():
                self.train_metrics.update(key, value)

        far_loss = pred_latent.new_zeros(())
        if self.far_enabled:
            # Maintain an absolute far-depth target even during FFT refinement:
            # spectral magnitude alone cannot distinguish opposite-sign targets.
            far_loss = masked_loss(
                self.loss, pred_latent.float(), target_latent.float(), far_latent
            )
            far_loss = far_loss + masked_loss(
                self.l1_loss, pred_depth.float(), target_depth.float(), far_pixel
            )
            loss = loss + self.far_weight * far_loss
        return loss, freq_loss, freq_loss_weight, far_loss

    def _get_frequency_loss_weight(self):
        if self.stage2_loss is not None:
            if not self.sdwt_frequency_enabled:
                return 0.0
            progress = (
                self.effective_iter - self.sdwt_frequency_start_iter
            ) / self.sdwt_frequency_ramp_iters
            progress = min(max(progress, 0.0), 1.0)
            return self.sdwt_frequency_final_weight * progress
        if not self.gradual_loss_transition:
            return float(self.effective_iter > self.FREQUENCY_LOSS_START_ITER)

        transition_length = self.max_iter - self.FREQUENCY_LOSS_START_ITER
        if transition_length <= 0:
            return float(self.effective_iter > self.FREQUENCY_LOSS_START_ITER)

        progress = (
            self.effective_iter - self.FREQUENCY_LOSS_START_ITER
        ) / transition_length
        return min(max(progress, 0.0), 1.0)

    def encode_depth(self, depth_in):
        # stack depth into 3-channel
        stacked = self.stack_depth_images(depth_in)
        # encode using VAE encoder
        depth_latent = self.model.encode_rgb(stacked)
        return depth_latent

    @staticmethod
    def stack_depth_images(depth_in):
        if 4 == len(depth_in.shape):
            stacked = depth_in.repeat(1, 3, 1, 1)
        elif 3 == len(depth_in.shape):
            stacked = depth_in.unsqueeze(1)
            stacked = depth_in.repeat(1, 3, 1, 1)
        return stacked

    def _train_step_callback(self):
        """Executed after every iteration"""
        # Save backup (with a larger interval, without training states)
        if self.backup_period > 0 and 0 == self.effective_iter % self.backup_period:
            self.save_checkpoint(
                ckpt_name=self._get_backup_ckpt_name(), save_train_state=False
            )

        _is_latest_saved = False
        # Validation
        if self.val_period > 0 and 0 == self.effective_iter % self.val_period:
            self.in_evaluation = True  # flag to do evaluation in resume run if validation is not finished
            self.save_checkpoint(ckpt_name="latest", save_train_state=True)
            _is_latest_saved = True
            self.validate()
            self.in_evaluation = False
            self.save_checkpoint(ckpt_name="latest", save_train_state=True)

        # Save training checkpoint (can be resumed)
        if (
            self.save_period > 0
            and 0 == self.effective_iter % self.save_period
            and not _is_latest_saved
        ):
            self.save_checkpoint(ckpt_name="latest", save_train_state=True)

        # Visualization
        if self.vis_period > 0 and 0 == self.effective_iter % self.vis_period:
            self.visualize()

    def validate(self):
        for i, val_loader in enumerate(self.val_loaders):
            val_dataset_name = val_loader.dataset.disp_name
            val_metric_dic = self.validate_single_dataset(
                data_loader=val_loader, metric_tracker=self.val_metrics
            )
            logging.info(
                f"Iter {self.effective_iter}. Validation metrics on `{val_dataset_name}`: {val_metric_dic}"
            )
            tb_logger.log_dic(
                {f"val/{val_dataset_name}/{k}": v for k, v in val_metric_dic.items()},
                global_step=self.effective_iter,
            )
            # save to file
            eval_text = eval_dic_to_text(
                val_metrics=val_metric_dic,
                dataset_name=val_dataset_name,
                sample_list_path=val_loader.dataset.filename_ls_path,
            )
            _save_to = os.path.join(
                self.out_dir_eval,
                f"eval-{val_dataset_name}-iter{self.effective_iter:06d}.txt",
            )
            with open(_save_to, "w+") as f:
                f.write(eval_text)

            # Update main eval metric
            if 0 == i:
                main_eval_metric = val_metric_dic[self.main_val_metric]
                if (
                    "minimize" == self.main_val_metric_goal
                    and main_eval_metric < self.best_metric
                    or "maximize" == self.main_val_metric_goal
                    and main_eval_metric > self.best_metric
                ):
                    self.best_metric = main_eval_metric
                    logging.info(
                        f"Best metric: {self.main_val_metric} = {self.best_metric} at iteration {self.effective_iter}"
                    )
                    # Save a checkpoint
                    self.save_checkpoint(
                        ckpt_name=self._get_backup_ckpt_name(), save_train_state=False
                    )

    def visualize(self):
        for val_loader in self.vis_loaders:
            vis_dataset_name = val_loader.dataset.disp_name
            vis_out_dir = os.path.join(
                self.out_dir_vis, self._get_backup_ckpt_name(), vis_dataset_name
            )
            os.makedirs(vis_out_dir, exist_ok=True)
            _ = self.validate_single_dataset(
                data_loader=val_loader,
                metric_tracker=self.val_metrics,
                save_to_dir=vis_out_dir,
            )

    @torch.no_grad()
    def validate_single_dataset(
        self,
        data_loader: DataLoader,
        metric_tracker: MetricTracker,
        save_to_dir: str = None,
    ):
        self.model.to(self.device)
        self.model.unet.eval()
        if self.model.geometry is not None:
            self.model.geometry.eval()
        self.model.vae.eval()
        metric_tracker.reset()

        # Generate seed sequence for consistent evaluation
        val_init_seed = self.cfg.validation.init_seed
        val_seed_ls = generate_seed_sequence(val_init_seed, len(data_loader))

        for i, batch in enumerate(
            tqdm(data_loader, desc=f"evaluating on {data_loader.dataset.disp_name}"),
            start=1,
        ):
            assert 1 == data_loader.batch_size
            # Read input image
            rgb_int = batch["rgb_int"]  # [B, 3, H, W]
            # GT depth
            depth_raw_ts = batch["depth_raw_linear"].squeeze()
            depth_raw = depth_raw_ts.numpy()
            depth_raw_ts = depth_raw_ts.to(self.device)
            valid_mask_ts = batch["valid_mask_raw"].squeeze()
            valid_mask = valid_mask_ts.numpy()
            valid_mask_ts = valid_mask_ts.to(self.device)

            # Random number generator
            seed = val_seed_ls.pop()
            if seed is None:
                generator = None
            else:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(seed)

            # Predict depth
            pipe_out: ApDepthDepthOutput = self.model(
                rgb_int,
                ensemble_size=self.cfg.validation.ensemble_size,
                processing_res=self.cfg.validation.processing_res,
                match_input_res=self.cfg.validation.match_input_res,
                batch_size=1,  # use batch size 1 to increase reproducibility
                color_map=None,
                show_progress_bar=False,
                resample_method=self.cfg.validation.resample_method,
            )

            depth_pred: np.ndarray = pipe_out.depth_np

            if "least_square" == self.cfg.eval.alignment:
                depth_pred, scale, shift = align_depth_least_square(
                    gt_arr=depth_raw,
                    pred_arr=depth_pred,
                    valid_mask_arr=valid_mask,
                    return_scale_shift=True,
                    max_resolution=self.cfg.eval.align_max_res,
                )
            else:
                raise RuntimeError(f"Unknown alignment type: {self.cfg.eval.alignment}")

            # Clip to dataset min max
            depth_pred = np.clip(
                depth_pred,
                a_min=data_loader.dataset.min_depth,
                a_max=data_loader.dataset.max_depth,
            )

            # clip to d > 0 for evaluation
            depth_pred = np.clip(depth_pred, a_min=1e-6, a_max=None)

            # Evaluate
            sample_metric = []
            depth_pred_ts = torch.from_numpy(depth_pred).to(self.device)

            for met_func in self.metric_funcs:
                _metric_name = met_func.__name__
                _metric = met_func(depth_pred_ts, depth_raw_ts, valid_mask_ts).item()
                sample_metric.append(_metric.__str__())
                metric_tracker.update(_metric_name, _metric)

            # Save as 16-bit uint png
            if save_to_dir is not None:
                img_name = batch["rgb_relative_path"][0].replace("/", "_")
                png_save_path = os.path.join(save_to_dir, f"{img_name}.png")
                depth_to_save = (pipe_out.depth_np * 65535.0).astype(np.uint16)
                Image.fromarray(depth_to_save).save(png_save_path, mode="I;16")

        return metric_tracker.result()

    def _get_next_seed(self):
        if 0 == len(self.global_seed_sequence):
            self.global_seed_sequence = generate_seed_sequence(
                initial_seed=self.seed,
                length=self.max_iter * self.gradient_accumulation_steps,
            )
            logging.info(
                f"Global seed sequence is generated, length={len(self.global_seed_sequence)}"
            )
        return self.global_seed_sequence.pop()

    def save_checkpoint(self, ckpt_name, save_train_state):
        ckpt_dir = os.path.join(self.out_dir_ckpt, ckpt_name)
        logging.info(f"Saving checkpoint to: {ckpt_dir}")
        # Backup previous checkpoint
        temp_ckpt_dir = None
        if os.path.exists(ckpt_dir) and os.path.isdir(ckpt_dir):
            temp_ckpt_dir = os.path.join(
                os.path.dirname(ckpt_dir), f"_old_{os.path.basename(ckpt_dir)}"
            )
            if os.path.exists(temp_ckpt_dir):
                shutil.rmtree(temp_ckpt_dir, ignore_errors=True)
            os.rename(ckpt_dir, temp_ckpt_dir)
            logging.debug(f"Old checkpoint is backed up at: {temp_ckpt_dir}")

        # Save UNet
        unet_path = os.path.join(ckpt_dir, "unet")
        self.model.unet.save_pretrained(unet_path, safe_serialization=True)
        if self.model.geometry is not None:
            self.model.geometry.save(ckpt_dir)
        logging.info(f"UNet is saved to: {unet_path}")
        if self.has_finetuned_vae:
            self.model.vae.save_pretrained(
                os.path.join(ckpt_dir, "vae"), safe_serialization=True
            )
        with open(
            os.path.join(ckpt_dir, "apdepth_training.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(
                {
                    "base_model": self.cfg.model.pretrained_path,
                    "geometry": self.model.geometry.config if self.model.geometry is not None else None,
                    "has_finetuned_vae": self.has_finetuned_vae,
                    "depth_normalization": OmegaConf.to_container(
                        self.cfg.depth_normalization
                    ),
                    "effective_iter": self.effective_iter,
                },
                f,
                indent=2,
            )

        if save_train_state:
            state = {
                "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "config": OmegaConf.to_container(self.cfg),
                "effective_iter": self.effective_iter,
                "epoch": self.epoch,
                "n_batch_in_epoch": self.n_batch_in_epoch,
                "best_metric": float(self.best_metric),
                "in_evaluation": self.in_evaluation,
                "global_seed_sequence": [int(seed) for seed in self.global_seed_sequence],
            }
            train_state_path = os.path.join(ckpt_dir, "trainer.ckpt")
            torch.save(state, train_state_path)
            # iteration indicator
            f = open(os.path.join(ckpt_dir, self._get_backup_ckpt_name()), "w")
            f.close()

            logging.info(f"Trainer state is saved to: {train_state_path}")

        # Remove temp ckpt
        if temp_ckpt_dir is not None and os.path.exists(temp_ckpt_dir):
            shutil.rmtree(temp_ckpt_dir, ignore_errors=True)
            logging.debug("Old checkpoint backup is removed.")

    def load_checkpoint(
        self, ckpt_path, load_trainer_state=True, resume_lr_scheduler=True
    ):
        logging.info(f"Loading checkpoint from: {ckpt_path}")
        # Load UNet
        _model_path = self._get_unet_checkpoint_path(ckpt_path)
        if _model_path.endswith(".safetensors"):
            state_dict = load_file(_model_path, device=str(self.device))
        else:
            state_dict = torch.load(_model_path, map_location=self.device)
        self.model.unet.load_state_dict(state_dict)
        self.model.unet.to(self.device)
        load_geometry(ckpt_path, self.model.unet, training=True, expected=self.model.geometry)
        logging.info(f"UNet parameters are loaded from {_model_path}")

        vae_path = os.path.join(ckpt_path, "vae", "diffusion_pytorch_model.safetensors")
        metadata_path = os.path.join(ckpt_path, "apdepth_training.json")
        metadata = {}
        if os.path.isfile(metadata_path):
            with open(metadata_path, encoding="utf-8") as f:
                metadata = json.load(f)
        requires_vae = metadata.get("has_finetuned_vae", False) or (
            load_trainer_state and self.train_decoder
        )
        if requires_vae and not os.path.isfile(vae_path):
            raise FileNotFoundError(
                f"Checkpoint requires its fine-tuned VAE: {vae_path}"
            )
        if os.path.isfile(vae_path):
            self.model.vae.load_state_dict(load_file(vae_path, device=str(self.device)))
            self.has_finetuned_vae = True
            logging.info(f"Fine-tuned VAE loaded from {vae_path}")

        # Load training states
        if load_trainer_state:
            checkpoint = torch.load(os.path.join(ckpt_path, "trainer.ckpt"))
            self.effective_iter = checkpoint["effective_iter"]
            self.epoch = checkpoint["epoch"]
            self.n_batch_in_epoch = checkpoint["n_batch_in_epoch"]
            self.in_evaluation = checkpoint["in_evaluation"]
            self.global_seed_sequence = checkpoint["global_seed_sequence"]

            self.best_metric = checkpoint["best_metric"]

            self.optimizer.load_state_dict(checkpoint["optimizer"])
            logging.info(f"optimizer state is loaded from {ckpt_path}")

            if resume_lr_scheduler:
                self.lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
                logging.info(f"LR scheduler state is loaded from {ckpt_path}")

        logging.info(
            f"Checkpoint loaded from: {ckpt_path}. Resume from iteration {self.effective_iter} (epoch {self.epoch})"
        )
        return

    def _get_backup_ckpt_name(self):
        return f"iter_{self.effective_iter:06d}"

    @staticmethod
    def _get_unet_checkpoint_path(ckpt_path):
        unet_dir = os.path.join(ckpt_path, "unet")
        for filename in (
            "diffusion_pytorch_model.safetensors",
            "diffusion_pytorch_model.bin",
        ):
            model_path = os.path.join(unet_dir, filename)
            if os.path.exists(model_path):
                return model_path
        raise FileNotFoundError(
            "UNet checkpoint not found. Expected either "
            f"{os.path.join(unet_dir, 'diffusion_pytorch_model.safetensors')} "
            "or "
            f"{os.path.join(unet_dir, 'diffusion_pytorch_model.bin')}."
        )
