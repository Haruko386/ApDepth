"""Geometry residuals for the SD2 U-Net, separate from its pretrained weights."""

import json
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F


def zero_output(layer):
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class VisualAttention(nn.Module):
    def __init__(self, channels, width, heads):
        super().__init__()
        if heads <= 0 or width % heads:
            raise ValueError("visual_attention.width must be divisible by heads")
        self.heads = heads
        self.query = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.kv = nn.Linear(width, 2 * width)
        self.output = zero_output(nn.Linear(width, channels))

    def forward(self, x, tokens):
        b, c, h, w = x.shape

        def split(t):
            return t.reshape(b, -1, self.heads, t.shape[-1] // self.heads).transpose(1, 2)

        q = self.query(x.flatten(2).transpose(1, 2))
        k, v = self.kv(tokens).chunk(2, dim=-1)
        y = F.scaled_dot_product_attention(split(q), split(k), split(v))
        y = y.transpose(1, 2).reshape_as(q)
        return self.output(y).transpose(1, 2).reshape(b, c, h, w)


class Geometry(nn.Module):
    """DA2 ViT-G DPT projections have 384 channels, patch tokens have 1536."""

    def __init__(self, channels, config):
        super().__init__()
        self.config = config
        self.spatial = nn.ModuleDict()
        self.attention = nn.ModuleDict()
        for name in ("multiscale", "visual_attention"):
            opts = config[name]
            if not opts["enabled"]:
                continue
            width = opts["width"]
            blocks = opts["blocks"]
            if width <= 0 or not blocks or len(set(blocks)) != len(blocks):
                raise ValueError(f"Invalid width or blocks in {name}")
            for i in blocks:
                if type(i) is not int or not 0 <= i < min(4, len(channels)):
                    raise ValueError(f"Invalid U-Net block {i}")
                # Input to block i is the preceding block's downsampled output.
                c = channels[max(0, i - 1)]
                if name == "multiscale":
                    self.spatial[str(i)] = nn.Sequential(
                        nn.GroupNorm(32, 384), nn.Conv2d(384, width, 1),
                        nn.SiLU(), zero_output(nn.Conv2d(width, c, 1)),
                    )
                else:
                    self.attention[str(i)] = VisualAttention(c, width, opts["heads"])
        if self.attention:
            self.grid = tuple(config["visual_attention"]["token_grid"])
            if len(self.grid) != 2 or min(self.grid) < 1:
                raise ValueError("token_grid must contain two positive dimensions")
            self.project = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, width))

    def _inject(self, key, maps, tokens, module, args, kwargs):
        x = kwargs["hidden_states"]
        out = x
        if key in self.spatial:
            feature = F.interpolate(maps[int(key)].to(x), size=x.shape[-2:],
                                    mode="bilinear", align_corners=False)
            out = out + self.config["multiscale"]["scale"] * self.spatial[key](feature)
        if key in self.attention:
            out = out + self.config["visual_attention"]["scale"] * self.attention[key](x, tokens)
        kwargs["hidden_states"] = out
        return args, kwargs

    def forward(self, unet, sample, text, features):
        maps, tokens = features
        if self.attention:
            pooled = F.adaptive_avg_pool2d(tokens, self.grid)
            tokens = self.project(pooled.to(sample).flatten(2).transpose(1, 2))
        # Scope hooks to one forward. Diffusers checkpoints the layers inside
        # each down block, so recomputation receives already conditioned inputs.
        handles = []
        try:
            for i, block in enumerate(unet.down_blocks):
                key = str(i)
                if key in self.spatial or key in self.attention:
                    hook = partial(self._inject, key, maps, tokens)
                    handles.append(block.register_forward_pre_hook(hook, with_kwargs=True))
            return unet(sample, 1, encoder_hidden_states=text).sample
        finally:
            for handle in handles:
                handle.remove()

    def save(self, root):
        save_file(self.state_dict(), str(Path(root) / "geometry.safetensors"))


def build_geometry(unet, config):
    if not config or not any(config[k]["enabled"] for k in ("multiscale", "visual_attention")):
        return None
    return Geometry(unet.config.block_out_channels, config).to(unet.conv_in.weight)


def extract_prior(pipe, rgb):
    if pipe.geometry is None:
        return pipe.da2.infer_batch(rgb), None
    return pipe.da2.infer_batch(
        rgb, pyramid=bool(pipe.geometry.spatial), visual=bool(pipe.geometry.attention)
    )


def predict_latent(pipe, sample, text, features):
    if pipe.geometry is None:
        return pipe.unet(sample, 1, encoder_hidden_states=text).sample
    return pipe.geometry(pipe.unet, sample, text, features)


def load_geometry(root, unet, *, training=False, expected=None):
    root = Path(root)
    metadata = root / "apdepth_training.json"
    config = json.loads(metadata.read_text(encoding="utf-8")).get("geometry") if metadata.exists() else None
    path = root / "geometry.safetensors"
    if not config and path.exists():
        raise ValueError("Missing geometry configuration for saved weights")
    if training and config != (expected.config if expected is not None else None):
        raise ValueError("Checkpoint geometry differs from training configuration")
    model = expected if training else build_geometry(unet, config)
    if model is not None:
        model.load_state_dict(load_file(str(path)))
        model.train(training)
    return model
