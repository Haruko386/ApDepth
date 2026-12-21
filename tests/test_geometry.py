import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import UNet2DConditionModel
from omegaconf import OmegaConf

from apdepth.geometry import build_geometry, load_geometry, predict_latent
from DA2.depth_anything_v2.dpt import DPTHead, DepthAnythingV2
from src.util.config_util import recursive_load_config


def geometry_config():
    cfg = recursive_load_config("config/train_sd2_sdwt_fft_geometry.yaml")
    return OmegaConf.to_container(cfg.geometry, resolve=True)


@pytest.mark.parametrize("spatial,visual", [(True, True), (True, False), (False, True), (False, False)])
def test_conditioning_and_reload(spatial, visual, tmp_path):
    torch.manual_seed(77)
    unet = UNet2DConditionModel(
        in_channels=8, out_channels=4, layers_per_block=1,
        block_out_channels=(16, 32, 32, 64), norm_num_groups=8,
        down_block_types=("CrossAttnDownBlock2D",) * 3 + ("DownBlock2D",),
        up_block_types=("UpBlock2D",) + ("CrossAttnUpBlock2D",) * 3,
        cross_attention_dim=16,
    )
    unet.enable_gradient_checkpointing()
    cfg = geometry_config()
    cfg["multiscale"]["enabled"] = spatial
    cfg["visual_attention"]["enabled"] = visual
    model = build_geometry(unet, cfg)
    pipe = SimpleNamespace(unet=unet, geometry=model)
    sample, text = torch.randn(2, 8, 9, 12), torch.randn(2, 2, 16)
    maps = [torch.randn(2, 384, h, h+1) for h in (20, 10, 5, 3)] if spatial else None
    tokens = torch.randn(2, 1536, 9, 11) if visual else None
    with torch.no_grad():
        baseline = unet(sample, 1, text).sample
    out = predict_latent(pipe, sample, text, (maps, tokens))
    torch.testing.assert_close(out, baseline, rtol=0, atol=0)
    if not (spatial or visual):
        assert model is None
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    out.square().mean().backward()
    for layer in model.spatial.values():
        assert layer[-1].weight.grad.abs().sum() > 0
    for layer in model.attention.values():
        assert layer.output.weight.grad.abs().sum() > 0
    optimizer.step()
    with torch.no_grad():
        updated = model(unet, sample, text, (maps, tokens))
        assert not torch.equal(updated, baseline)
        torch.testing.assert_close(unet(sample, 1, text).sample, baseline)
        model.save(tmp_path)
        (tmp_path / "apdepth_training.json").write_text(json.dumps({"geometry": cfg}))
        loaded = load_geometry(tmp_path, unet)
        torch.testing.assert_close(loaded(unet, sample, text, (maps, tokens)), updated)


def test_dpt_pyramid_does_not_change_prior():
    head = DPTHead(16, features=32, out_channels=[16] * 4).eval()
    features = [(torch.randn(1, 15, 16), None) for _ in range(4)]
    da2 = DepthAnythingV2.__new__(DepthAnythingV2)
    torch.nn.Module.__init__(da2)
    da2.depth_head = head
    da2.encoder = "test"
    da2.intermediate_layer_idx = {"test": range(4)}
    da2.pretrained = SimpleNamespace(get_intermediate_layers=lambda *args, **kw: features)
    rgb = torch.rand(1, 3, 41, 69)
    prior, (maps, tokens) = da2.infer_batch(rgb, pyramid=True, visual=True)
    torch.testing.assert_close(prior, da2.infer_batch(rgb))
    assert tokens.shape == (1, 16, 3, 5)
    assert prior.shape == rgb.shape
    assert [x.shape[-2:] for x in maps] == [(12, 20), (6, 10), (3, 5), (2, 3)]
