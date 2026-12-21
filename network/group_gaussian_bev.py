#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-map Gaussian BEV priors for SAMGaussian.

Channels (default 6):
  0: foreground occupancy
  1: thing occupancy
  2..: hard-class soft occupancy (bicycle / parking / other-ground / fence)

Late-fused into semantic logits only; never touches center/offset/instmap.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter

from network.BEVGS.SAMGaussianV25.fg_gaussian_bev import (
    FgGaussianParamHead,
    split_batched_point_tensor,
)


class GroupGaussianBEV(nn.Module):
    def __init__(self, cfgs, nclasses):
        super().__init__()
        dataset_cfg = cfgs.get("dataset", {})
        model_cfg = cfgs.get("model", {})
        method_cfg = model_cfg.get("sam_gaussian_v27", {})
        self.grid_size = dataset_cfg.get("grid_size", [480, 360, 32])
        self.hidden_dim = int(method_cfg.get("gaussian_hidden_dim", 64))
        self.neighborhood = int(method_cfg.get("neighborhood", 1))
        self.min_scale = float(method_cfg.get("min_scale", 0.5))
        self.max_scale = float(method_cfg.get("max_scale", 3.0))
        self.point_dim = int(method_cfg.get("point_feature_dim", 9))
        self.nclasses = int(nclasses)
        # Config lists hold SemanticKITTI 1-based learning-map class ids
        # (1=car ... 19=traffic-sign); the 20-class logits are 0-based.
        self.thing_class_ids = [
            int(x) - 1 for x in model_cfg.get("thing_class_ids", [1, 2, 3, 4, 5, 6, 7, 8])
        ]
        # Mapped SemanticKITTI ids: bicycle=2, parking=10, other-ground=12, fence=14.
        self.hard_class_ids = [
            int(x) - 1 for x in method_cfg.get("hard_class_ids", [2, 10, 12, 14])
        ]
        self.enable_fg_map = bool(method_cfg.get("enable_fg_map", True))
        self.enable_thing_map = bool(method_cfg.get("enable_thing_map", True))
        self.map_layout = []
        if self.enable_fg_map:
            self.map_layout.append(("fg", None))
        if self.enable_thing_map:
            self.map_layout.append(("thing", None))
        for cid in self.hard_class_ids:
            self.map_layout.append(("hard", int(cid)))
        if not self.map_layout:
            raise ValueError("SGR needs at least one Gaussian map")
        self.num_maps = len(self.map_layout)
        self.gaussian_head = FgGaussianParamHead(
            point_dim=self.point_dim,
            sem_dim=self.nclasses,
            hidden_dim=self.hidden_dim,
        )

    def _channel_weights(self, pix_logits):
        """Build per-point map weights from pix logits or already-softmaxed probs."""
        probs = pix_logits.float()
        # Encoder often returns softmax probs already (V4/BS2 path).
        row_sum = probs.sum(dim=-1)
        if float(row_sum.max().item()) > 1.05 or float(row_sum.min().item()) < 0.95:
            probs = F.softmax(probs, dim=-1)
        else:
            probs = probs.clamp(0.0, 1.0)
        chunks = []
        for kind, cid in self.map_layout:
            if kind == "fg":
                chunks.append(probs.new_ones(probs.shape[0], 1))
            elif kind == "thing":
                chunks.append(
                    probs[:, self.thing_class_ids].sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
                )
            else:
                if cid is not None and 0 <= int(cid) < probs.shape[-1]:
                    chunks.append(probs[:, int(cid) : int(cid) + 1])
                else:
                    chunks.append(probs.new_zeros(probs.shape[0], 1))
        return torch.cat(chunks, dim=-1)

    def _splat_maps(self, batch_size, voxel_indices, gaussian_params, channel_weights):
        device = voxel_indices[0].device
        dtype = gaussian_params[0]["opacity"].dtype
        bev_h, bev_w = int(self.grid_size[0]), int(self.grid_size[1])
        n_maps = int(self.num_maps)
        flat_size = int(batch_size) * bev_h * bev_w
        weight_flat = torch.zeros(flat_size, n_maps, device=device, dtype=dtype)

        offsets = range(-self.neighborhood, self.neighborhood + 1)
        for batch_idx, (voxels, params, ch_w) in enumerate(
            zip(voxel_indices, gaussian_params, channel_weights)
        ):
            if voxels.numel() == 0 or params["opacity"].numel() == 0:
                continue
            opacity = params["opacity"].to(dtype).clamp(0.0, 1.0)
            scale = params["scale"].to(dtype).clamp(self.min_scale, self.max_scale)
            n = min(
                int(voxels.shape[0]),
                int(opacity.shape[0]),
                int(scale.shape[0]),
                int(ch_w.shape[0]),
            )
            if n == 0:
                continue
            voxels = voxels[:n]
            opacity = opacity[:n]
            scale = scale[:n]
            ch_w = ch_w[:n].to(dtype).clamp(0.0, 1.0)
            x0 = voxels[:, 0].long().clamp(0, bev_h - 1)
            y0 = voxels[:, 1].long().clamp(0, bev_w - 1)
            batch = torch.full_like(x0, int(batch_idx))
            for dx in offsets:
                for dy in offsets:
                    x = (x0 + dx).clamp(0, bev_h - 1)
                    y = (y0 + dy).clamp(0, bev_w - 1)
                    flat_idx = batch * (bev_h * bev_w) + x * bev_w + y
                    dist_x = opacity.new_tensor(float(dx)).abs() / scale[:, 0].clamp(
                        min=1e-3
                    )
                    dist_y = opacity.new_tensor(float(dy)).abs() / scale[:, 1].clamp(
                        min=1e-3
                    )
                    kernel = torch.exp(-0.5 * (dist_x.pow(2) + dist_y.pow(2))).unsqueeze(
                        1
                    )
                    weight = kernel * opacity * ch_w
                    weight_flat = weight_flat + torch_scatter.scatter_add(
                        weight, flat_idx, dim=0, dim_size=flat_size
                    )

        maps = (
            weight_flat.view(batch_size, bev_h, bev_w, n_maps)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return maps.clamp(0.0, 1.0)

    def forward(self, softmax_pix_logits, train_dict):
        point_features = train_dict["return_fea"]
        voxel_indices = train_dict["pol_voxel_ind"]
        valid_masks = train_dict["valid_mask"]
        if any(
            x is None
            for x in (point_features, voxel_indices, valid_masks, softmax_pix_logits)
        ):
            return None

        batch_size = len(point_features)
        pix_chunks = split_batched_point_tensor(softmax_pix_logits, valid_masks)

        gaussian_params = []
        gaussian_voxels = []
        channel_weights = []
        for points, voxels, pix_logits, valid in zip(
            point_features, voxel_indices, pix_chunks, valid_masks
        ):
            valid = valid > -1
            if int(valid.sum().item()) == 0 or pix_logits.numel() == 0:
                gaussian_params.append(
                    {
                        "opacity": softmax_pix_logits.new_zeros(0, 1),
                        "scale": softmax_pix_logits.new_zeros(0, 2),
                    }
                )
                gaussian_voxels.append(voxels.new_zeros(0, voxels.shape[-1]))
                channel_weights.append(
                    softmax_pix_logits.new_zeros(0, self.num_maps)
                )
                continue

            valid_points = points[valid]
            valid_voxels = voxels[valid]
            n = min(valid_points.shape[0], valid_voxels.shape[0], pix_logits.shape[0])
            if n == 0:
                gaussian_params.append(
                    {
                        "opacity": softmax_pix_logits.new_zeros(0, 1),
                        "scale": softmax_pix_logits.new_zeros(0, 2),
                    }
                )
                gaussian_voxels.append(voxels.new_zeros(0, voxels.shape[-1]))
                channel_weights.append(
                    softmax_pix_logits.new_zeros(0, self.num_maps)
                )
                continue
            pix_n = pix_logits[:n, : self.nclasses]
            gaussian_params.append(self.gaussian_head(valid_points[:n], pix_n))
            gaussian_voxels.append(valid_voxels[:n])
            channel_weights.append(self._channel_weights(pix_n))

        occupancy = self._splat_maps(
            batch_size, gaussian_voxels, gaussian_params, channel_weights
        )
        from network.util import regauss_vis_dump as vis_dump

        if vis_dump.enabled() and occupancy is not None:
            vis_dump.stash("gaussian_occupancy", occupancy)
            vis_dump.stash("map_layout", list(self.map_layout))
            vis_dump.stash("hard_class_ids", list(self.hard_class_ids))
            vis_dump.stash(
                "gaussian_opacity",
                [params["opacity"] for params in gaussian_params],
            )
            vis_dump.stash(
                "gaussian_scale",
                [params["scale"] for params in gaussian_params],
            )
            vis_dump.stash("gaussian_voxels", gaussian_voxels)
            vis_dump.stash("gaussian_channel_weights", channel_weights)
            # Named fields for the paper layout (FG / Thing / hard_1..K).
            channel = 0
            for kind, cid in self.map_layout:
                if kind == "fg":
                    vis_dump.stash("foreground_field", occupancy[:, channel : channel + 1])
                elif kind == "thing":
                    vis_dump.stash("thing_field", occupancy[:, channel : channel + 1])
                else:
                    hard_idx = 1
                    for prev_kind, _ in self.map_layout[:channel]:
                        if prev_kind == "hard":
                            hard_idx += 1
                    vis_dump.stash(
                        "hard_{}_field".format(hard_idx),
                        occupancy[:, channel : channel + 1],
                    )
                    vis_dump.stash(
                        "hard_class_{}_field".format(int(cid)),
                        occupancy[:, channel : channel + 1],
                    )
                channel += 1

        return {
            "occupancy": occupancy,
            "fg": occupancy[:, 0:1],
            "thing": occupancy[:, 1:2],
            "hard": occupancy[:, 2:],
        }


class UncertaintyGatedSemanticFusion(nn.Module):
    """Zero-init residual on semantic logits, gated by V4 uncertainty."""

    def __init__(self, nclasses, in_channels, gate_mode="uncertainty", uniform_gate=None):
        super().__init__()
        self.gate_mode = str(gate_mode)
        self.uniform_gate = uniform_gate
        self.head = nn.Sequential(
            nn.Conv2d(int(in_channels), 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, int(nclasses), kernel_size=1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self, occupancy, sem_prediction, scale, gate_strength=1.0, uncertainty=None
    ):
        from network.util import regauss_vis_dump as vis_dump

        dump = vis_dump.enabled()
        if occupancy is None or ((scale <= 0) and not dump):
            return sem_prediction

        residual = self.head(occupancy)
        is_5d = sem_prediction.dim() == 5
        target_hw = (
            sem_prediction.shape[-3:-1] if is_5d else sem_prediction.shape[-2:]
        )
        if residual.shape[-2:] != target_hw:
            residual = F.interpolate(
                residual, size=target_hw, mode="bilinear", align_corners=False
            )

        # Uncertainty gate from current (frozen) semantic logits.
        # High entropy / low max-prob → allow more GS correction.
        # gate_strength=0 → uniform residual (no gate).
        if uncertainty is None:
            if is_5d:
                probs = F.softmax(sem_prediction.float(), dim=1)
                max_prob = probs.max(dim=1).values.mean(dim=-1)
            elif sem_prediction.shape[1] > 1:
                probs = F.softmax(sem_prediction.float(), dim=1)
                max_prob = probs.max(dim=1).values
            else:
                max_prob = torch.sigmoid(sem_prediction.float()).squeeze(1)
            uncertainty = (1.0 - max_prob).clamp(0.0, 1.0).unsqueeze(1)
        raw_uncertainty = uncertainty
        if self.gate_mode == "uniform":
            _c = 0.0 if self.uniform_gate is None else float(self.uniform_gate)
            uncertainty = torch.full_like(uncertainty, _c)
        elif float(gate_strength) < 1.0:
            uncertainty = uncertainty * float(gate_strength) + (
                1.0 - float(gate_strength)
            )
        if uncertainty.shape[-2:] != residual.shape[-2:]:
            uncertainty = F.interpolate(
                uncertainty, size=residual.shape[-2:], mode="bilinear", align_corners=False
            )
        gated_residual = residual * uncertainty
        applied = gated_residual
        if is_5d:
            applied = gated_residual.unsqueeze(-1).expand_as(sem_prediction)

        if dump:
            vis_dump.stash("semantic_logits", sem_prediction)
            vis_dump.stash("uncertainty", raw_uncertainty)
            vis_dump.stash("uncertainty_gate", uncertainty)
            vis_dump.stash("semantic_residual", residual)
            vis_dump.stash("gated_residual", gated_residual)

        if scale <= 0:
            if dump:
                vis_dump.stash("refined_logits", sem_prediction)
                vis_dump.stash(
                    "applied_correction", torch.zeros_like(sem_prediction)
                )
            return sem_prediction

        refined = sem_prediction + float(scale) * applied
        if dump:
            vis_dump.stash("refined_logits", refined)
            vis_dump.stash("applied_correction", float(scale) * applied)
        return refined


def _bev_any_mask(voxel_label, class_ids, ignore_label=255):
    labels = voxel_label
    valid = labels != ignore_label
    hit = torch.zeros(
        labels.shape[0], labels.shape[1], labels.shape[2],
        device=labels.device,
        dtype=torch.float32,
    )
    for cid in class_ids:
        hit = torch.maximum(hit, ((labels == int(cid)) & valid).any(dim=-1).float())
    return hit


def compute_group_occupancy_aux(
    occupancy,
    voxel_label,
    bev_mask,
    thing_class_ids,
    hard_class_ids,
    ignore_label=255,
    map_layout=None,
):
    """Light multi-map BCE: FG + thing + hard classes."""
    if occupancy is None:
        return voxel_label.new_zeros(())

    if map_layout is None:
        map_layout = [("fg", None), ("thing", None)] + [
            ("hard", int(cid)) for cid in hard_class_ids
        ]
    target_maps = []
    for kind, cid in map_layout:
        if kind == "fg":
            target_maps.append((voxel_label != ignore_label).any(dim=-1).float())
        elif kind == "thing":
            target_maps.append(_bev_any_mask(voxel_label, thing_class_ids, ignore_label))
        else:
            target_maps.append(_bev_any_mask(voxel_label, [int(cid)], ignore_label))
    targets = torch.stack(target_maps, dim=1)

    if bev_mask is not None:
        valid = bev_mask.squeeze(1).float().unsqueeze(1)
    else:
        valid = torch.ones_like(targets[:, :1])
    if float(valid.sum().item()) <= 0:
        return occupancy.sum() * 0.0

    # Channel emphasis: hard classes a bit heavier (secondary metrics).
    n_maps = targets.shape[1]
    ch_w = occupancy.new_ones(n_maps)
    for idx, (kind, _) in enumerate(map_layout):
        if kind == "thing":
            ch_w[idx] = 1.25
        elif kind == "hard":
            ch_w[idx] = 1.5
    ch_w = ch_w.view(1, -1, 1, 1)

    pred = occupancy[:, :n_maps].clamp(1e-4, 1.0 - 1e-4)
    loss_map = F.binary_cross_entropy(pred, targets, reduction="none")
    weighted = loss_map * valid * ch_w
    denom = (valid * ch_w).sum().clamp(min=1.0)
    return weighted.sum() / denom
