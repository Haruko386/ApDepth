import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import DatasetMode, get_dataset
from src.dataset.crop_schedule import CropSchedule, CropScheduledDataset
from src.dataset.mixed_sampler import MixedBatchSampler
from src.util.config_util import recursive_load_config
from src.util.data_loader import skip_first_batches
from src.util.depth_transform import get_depth_normalizer


CONFIG = "config/train_sd2_sdwt_fft_native_crop.yaml"


@pytest.fixture
def hypersim(tmp_path):
    cfg = recursive_load_config(CONFIG)
    split = cfg.dataset.train.dataset_list[0]
    values = np.arange(192, dtype=np.uint8).reshape(12, 16)
    depth = values.astype(np.uint16) + 100
    depth[::3, ::3] = 0
    Image.fromarray(np.stack([values] * 3, -1)).save(tmp_path / "rgb.png")
    Image.fromarray(depth).save(tmp_path / "depth.png")
    split_file = tmp_path / "list.txt"
    split_file.write_text("rgb.png depth.png\n" * 16)
    split.dir, split.filenames = ".", str(split_file)
    split.resize_to_hw = [6, 8]
    return get_dataset(split, str(tmp_path), DatasetMode.TRAIN, rgb_transform=None,
                       depth_transform=get_depth_normalizer(cfg.depth_normalization))


def test_crop_keeps_full_frame_quantiles_and_all_rasters_registered(hypersim):
    ds = hypersim
    crop = ds.get_sample(0, crop_probability=1)
    assert crop["native_crop_applied"]
    # RGB stores the native horizontal/vertical coordinate in its first channel.
    row, col = divmod(crop["rgb_int"][0, 0, 0].item(), 16)
    ds.resize_to_hw = None
    full = ds[0]
    for key, value in full.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(crop[key], value[:, row:row + 6, col:col + 8])


def test_fallback_for_undersized_or_invalid_region(hypersim, monkeypatch):
    hypersim.resize_to_hw = (16, 16)
    assert not hypersim.get_sample(0, 1)["native_crop_applied"]
    hypersim.resize_to_hw = (6, 8)
    depth, _ = hypersim._get_data_item(0)
    depth["valid_mask_raw"][:, :6] = False
    monkeypatch.setattr("random.randint", lambda low, high: low)
    full = hypersim._training_preprocess(depth.copy())
    fallback = hypersim._training_preprocess(depth, 1)
    assert not fallback.pop("native_crop_applied")
    for key in full:
        torch.testing.assert_close(fallback[key], full[key])


def test_schedule_uses_optimizer_updates():
    knots = recursive_load_config(CONFIG).dataloader.hypersim_crop_schedule
    schedule = CropSchedule(knots, accumulation_steps=16)
    for step, expected in [(0, .1), (4000, .3), (8000, .5), (10000, .5),
                           (12000, .5), (16500, .375), (21000, .25), (22000, .25)]:
        assert schedule.probability(step * 16 + 15) == pytest.approx(expected)


def test_prefetched_batches_and_mid_epoch_resume(hypersim):
    sources = [hypersim, TensorDataset(torch.arange(16))]
    dataset = CropScheduledDataset(sources)
    assert dataset[1, 7, 1][0].item() == 7
    schedule = CropSchedule([(0, 1), (4, 1), (5, 0)], accumulation_steps=2)
    sampler = MixedBatchSampler(sources, batch_size=2, drop_last=True, shuffle=False,
                                prob=[1., 0.], crop_schedule=schedule)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=2)
    # Resume at completed update 4, with two microbatches already consumed this epoch.
    schedule.epoch_start_microbatch = 4 * 2 - 2
    batches = iter(skip_first_batches(loader, num_batches=2))
    for expected in [True, True, False, False]:
        batch = next(batches)
        assert batch["native_crop_applied"].tolist() == [expected, expected]
        assert batch["rgb_norm"].shape == (2, 3, 6, 8)
