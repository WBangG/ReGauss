#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAMGaussian — Gaussian-BEV semantic fusion model for ReGauss.

- Multi-map Gaussian BEV: FG + thing + hard-class channels.
- Late-fuse only into semantic logits via zero-init head.
- Uncertainty gate: correct uncertain regions more; leave confident ones alone.
"""

import contextlib
import io

import torch
import torch.nn as nn

from network.BEV_Unet import BEV_Unet
from network.BS.Lateral_Inhibition_RGBTokenLoRA import cylinder_fea
from network.segmentator_3d_asymm_spconv import Asymm_3d_spconv
from network.group_gaussian_bev import (
    GroupGaussianBEV,
    UncertaintyGatedSemanticFusion,
    compute_group_occupancy_aux,
)
from network.util import regauss_vis_dump as vis_dump
from network.util.LIfusion_block import Feature_Gather


class ptBEVnet(nn.Module):
    def __init__(self, cfgs, nclasses):
        super().__init__()
        model_cfg = cfgs.setdefault("model", {})
        method_cfg = model_cfg.setdefault("sam_gaussian_v27", {})
        self.nclasses = int(nclasses)
        self.silence_encoder_debug = bool(model_cfg.get("silence_encoder_debug", True))

        self.fusion_start_epoch = int(method_cfg.get("fusion_start_epoch", 2))
        self.fusion_warmup_epochs = max(int(method_cfg.get("fusion_warmup_epochs", 5)), 1)
        self.fusion_max_scale = float(method_cfg.get("fusion_max_scale", 0.08))
        self.aux_start_epoch = int(method_cfg.get("aux_start_epoch", 0))
        self.gaussian_aux_weight = float(method_cfg.get("gaussian_aux_weight", 0.03))
        self.gate_strength = float(method_cfg.get("uncertainty_gate_strength", 1.0))
        # Config lists hold SemanticKITTI 1-based learning-map class ids
        # (1=car ... 19=traffic-sign); the 20-class logits are 0-based.
        self.thing_class_ids = [
            int(x) - 1 for x in model_cfg.get("thing_class_ids", [1, 2, 3, 4, 5, 6, 7, 8])
        ]
        self.hard_class_ids = [
            int(x) - 1 for x in method_cfg.get("hard_class_ids", [2, 10, 12, 14])
        ]
        self.fuse_instance_heads = bool(method_cfg.get("fuse_instance_heads", False))

        self.cylinder_3d_generator = cylinder_fea(
            cfgs,
            grid_size=cfgs["dataset"]["grid_size"],
            fea_dim=9,
            out_pt_fea_dim=256,
            fea_compre=16,
            nclasses=nclasses,
            use_sara=model_cfg["use_sara"],
            use_att=model_cfg.get("use_att", False),
        )
        self.cylinder_3d_spconv_seg = Asymm_3d_spconv(
            cfgs,
            output_shape=cfgs["dataset"]["grid_size"],
            use_norm=True,
            num_input_features=16,
            init_size=32,
            nclasses=nclasses,
        )
        self.UNet = BEV_Unet(128)

        self.group_gaussian_bev = GroupGaussianBEV(cfgs, nclasses=int(nclasses))
        n_maps = int(self.group_gaussian_bev.num_maps)
        self.sem_logit_fusion = UncertaintyGatedSemanticFusion(
            int(nclasses),
            in_channels=n_maps,
            gate_mode=str(method_cfg.get("uncertainty_mode", "uncertainty")),
            uniform_gate=method_cfg.get("uniform_gate", None),
        )
        self.center_fusion = None
        self.offset_fusion = None
        self.instmap_fusion = None
        if self.fuse_instance_heads:
            self.center_fusion = UncertaintyGatedSemanticFusion(1, in_channels=n_maps)
            self.offset_fusion = UncertaintyGatedSemanticFusion(2, in_channels=n_maps)
            self.instmap_fusion = UncertaintyGatedSemanticFusion(2, in_channels=n_maps)

    def _fusion_scale(self, epoch):
        if vis_dump.force_fusion():
            return self.fusion_max_scale
        epoch = float(epoch)
        if epoch < self.fusion_start_epoch:
            return 0.0
        progress = (epoch - self.fusion_start_epoch + 1.0) / float(
            self.fusion_warmup_epochs
        )
        progress = max(0.0, min(1.0, progress))
        return self.fusion_max_scale * progress

    def _run_encoder(self, point_features, voxel_indices, train_dict):
        context = (
            contextlib.redirect_stdout(io.StringIO())
            if self.silence_encoder_debug
            else contextlib.nullcontext()
        )
        with context:
            outputs = self.cylinder_3d_generator(
                point_features, voxel_indices, train_dict
            )
        if len(outputs) == 6:
            return outputs
        if len(outputs) == 5:
            coords, features, pix_logits, cam, gate_stats = outputs
            return coords, features, pix_logits, cam, gate_stats, None
        if len(outputs) == 4:
            coords, features, pix_logits, cam = outputs
            return coords, features, pix_logits, cam, None, None
        raise ValueError(f"Unexpected encoder output count: {len(outputs)}")

    def _project_image_feat(self, sam_feat, train_dict):
        """Sample SAM neck features at LiDAR-projected pixel coordinates."""
        coords_list = train_dict["pixel_coordinates"]
        masks_list = train_dict.get("masks")
        batch_size = len(coords_list)
        n_views = int(coords_list[0].shape[0])
        if sam_feat.dim() != 4:
            return [sam_feat.new_zeros(0, 1) for _ in range(batch_size)]
        stacked, channels, _, _ = sam_feat.shape
        if stacked == batch_size * n_views:
            feat = sam_feat.view(batch_size, n_views, channels, *sam_feat.shape[-2:])
        elif stacked == batch_size:
            feat = sam_feat.unsqueeze(1)
            n_views = 1
        else:
            use = min(stacked, batch_size * n_views)
            n_views = max(1, use // max(batch_size, 1))
            feat = sam_feat[: batch_size * n_views].view(
                batch_size, n_views, channels, *sam_feat.shape[-2:]
            )
        projected = []
        for batch_idx in range(batch_size):
            coords = coords_list[batch_idx]
            gathered = Feature_Gather(feat[batch_idx], coords).permute(0, 2, 1)
            n_points = int(coords.shape[1])
            mapped = gathered.new_zeros(n_points, channels)
            if masks_list is not None:
                masks = masks_list[batch_idx]
                view_count = min(int(gathered.shape[0]), int(masks.shape[0]))
                for view_idx in range(view_count):
                    select = masks[view_idx]
                    if select.dtype != torch.bool:
                        select = select.bool()
                    mapped[select] = gathered[view_idx, select]
            else:
                mapped = gathered[-1]
            projected.append(mapped)
        return projected

    def _pack_vis_outputs(self, train_dict, pix_logits, scale):
        after = vis_dump.get("visual_feat_after_gtr")
        if after is not None and "pixel_coordinates" in train_dict:
            vis_dump.stash(
                "projected_visual_feat",
                self._project_image_feat(after, train_dict),
            )
            before = vis_dump.get("visual_feat_before_gtr")
            if before is not None:
                vis_dump.stash(
                    "projected_visual_feat_before_gtr",
                    self._project_image_feat(before, train_dict),
                )
        vis_dump.stash(
            "point_feat",
            [item.detach() for item in train_dict["return_fea"]],
        )
        if pix_logits is not None:
            vis_dump.stash("pix_logits", pix_logits)
        vis_dump.stash("fusion_scale", float(scale))
        vis_dump.stash("gate_strength", float(self.gate_strength))
        vis_dump.stash("fusion_max_scale", float(self.fusion_max_scale))
        vis_dump.stash("nclasses", int(self.nclasses))
        vis_dump.stash("grid_size", list(self.group_gaussian_bev.grid_size))
        vis_dump.stash("thing_class_ids", list(self.thing_class_ids))
        return vis_dump.pop()

    def forward(self, train_dict):
        coords, features_3d, pix_logits, cam, gate_stats, aux_outputs = self._run_encoder(
            train_dict["return_fea"],
            train_dict["pol_voxel_ind"],
            train_dict,
        )
        semantic, center, offset, instmap = self.cylinder_3d_spconv_seg(
            features_3d,
            coords,
            len(train_dict["return_fea"]),
            train_dict,
        )
        center = self.UNet(center)

        aux_outputs = {} if aux_outputs is None else dict(aux_outputs)
        scale = self._fusion_scale(train_dict.get("epoch", 0))
        if pix_logits is not None:
            # Detach pix logits so GS aux cannot backprop into frozen SAM trunk.
            gaussian_out = self.group_gaussian_bev(pix_logits.detach(), train_dict)
            if gaussian_out is not None:
                occupancy = gaussian_out["occupancy"]
                semantic = self.sem_logit_fusion(
                    occupancy,
                    semantic,
                    scale,
                    gate_strength=self.gate_strength,
                )
                if self.fuse_instance_heads:
                    center = self.center_fusion(
                        occupancy, center, scale, gate_strength=self.gate_strength
                    )
                    offset = self.offset_fusion(
                        occupancy, offset, scale, gate_strength=self.gate_strength
                    )
                    instmap = self.instmap_fusion(
                        occupancy, instmap, scale, gate_strength=self.gate_strength
                    )
                aux_outputs["fusion_scale"] = semantic.new_tensor(scale)
                aux_outputs["group_occupancy"] = occupancy

                if (
                    self.training
                    and float(train_dict.get("epoch", 0)) >= self.aux_start_epoch
                    and "voxel_label" in train_dict
                    and float(self.gaussian_aux_weight) > 0
                ):
                    aux_outputs["gaussian_aux_loss"] = compute_group_occupancy_aux(
                        occupancy,
                        train_dict["voxel_label"],
                        train_dict.get("bev_mask"),
                        self.thing_class_ids,
                        self.hard_class_ids,
                        map_layout=self.group_gaussian_bev.map_layout,
                    )

        if vis_dump.enabled():
            if vis_dump.get("semantic_logits") is None:
                vis_dump.stash("semantic_logits", semantic)
                vis_dump.stash("refined_logits", semantic)
            aux_outputs["vis_outputs"] = self._pack_vis_outputs(
                train_dict, pix_logits, scale
            )

        # GS residual is semantic-only unless fuse_instance_heads=True.
        return (
            semantic,
            center,
            offset,
            instmap,
            pix_logits,
            cam,
            gate_stats,
            aux_outputs,
        )
