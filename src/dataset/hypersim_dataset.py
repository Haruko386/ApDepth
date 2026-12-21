# Last modified: 2024-02-08
#
# Copyright 2023 Bingxin Ke, ETH Zurich. All rights reserved.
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


import random
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .base_depth_dataset import BaseDepthDataset, DepthFileNameMode


@dataclass(frozen=True)
class NativeCropPolicy:
    candidates: int
    guided_fraction: float
    min_valid_fraction: float
    edge_ratio: float

    def __post_init__(self):
        if type(self.candidates) is not int or self.candidates < 1:
            raise ValueError("candidates must be a positive integer")
        if not 0 <= self.guided_fraction <= 1 or not 0 <= self.min_valid_fraction <= 1:
            raise ValueError("Crop fractions must be in [0, 1]")
        if not isfinite(self.edge_ratio) or self.edge_ratio <= 1:
            raise ValueError("edge_ratio must be finite and greater than one")

    def edge_count(self, depth, valid):
        # Sample scanlines, keeping adjacent pixels together even for thin objects.
        count = 0
        for d, mask in ((depth, valid), (depth.T, valid.T)):
            lines = d[::4]
            a, b = lines[:, :-1], lines[:, 1:]
            pairs = mask[::4, :-1] & mask[::4, 1:]
            jumps = (a > b * self.edge_ratio) | (b > a * self.edge_ratio)
            count += np.count_nonzero(pairs & jumps)
        return count


class HypersimDataset(BaseDepthDataset):
    def __init__(
        self,
        hypersim_crop_policy=None,
        **kwargs,
    ) -> None:
        super().__init__(
            # Hypersim data parameter
            min_depth=1e-5,
            max_depth=65.0,
            has_filled_depth=False,
            name_mode=DepthFileNameMode.rgb_i_d,
            **kwargs,
        )

        self.crop_policy = (
            NativeCropPolicy(**hypersim_crop_policy) if hypersim_crop_policy is not None else None
        )

    def _native_crop(self, rasters):
        policy = self.crop_policy
        if policy is None:
            return super()._native_crop(rasters)

        crop_h, crop_w = self.resize_to_hw
        height, width = rasters["valid_mask_raw"].shape[-2:]
        if height < crop_h or width < crop_w or (height, width) == (crop_h, crop_w):
            return None
        guided = random.random() < policy.guided_fraction
        minimum = max(10, crop_h * crop_w * policy.min_valid_fraction)
        best_region, best_score = None, -1
        for _ in range(policy.candidates):
            top = random.randint(0, height - crop_h)
            left = random.randint(0, width - crop_w)
            region = (..., slice(top, top + crop_h), slice(left, left + crop_w))
            valid = rasters["valid_mask_raw"][region][0].numpy()
            if np.count_nonzero(valid) < minimum:
                continue
            if not guided:
                best_region = region
                break
            score = policy.edge_count(rasters["depth_raw_linear"][region][0].numpy(), valid)
            if score > best_score:
                best_region, best_score = region, score
        if best_region is None:
            return None
        return {key: raster[best_region] for key, raster in rasters.items()}

    def _read_depth_file(self, rel_path):
        depth_in = self._read_image(rel_path)
        # Decode Hypersim depth
        depth_decoded = depth_in / 1000.0
        return depth_decoded
