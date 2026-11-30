import numpy as np
import torch
from PIL import Image

from src.dataset import DatasetMode, get_dataset
from src.util.config_util import recursive_load_config
from src.util.depth_transform import get_depth_normalizer
from src.util.far_supervision import skyline_ranking_loss, skyline_targets


def test_targets_and_boundary_gradient():
    sky = torch.zeros((2, 1, 20, 24), dtype=torch.bool)
    sky[0, :, :10] = True
    measured = ~sky
    target = skyline_targets(torch.ones_like(sky).float(), sky, measured, 0.05)
    assert (target[sky] == 1).all() and (target[0, :, 10:] == 0.95).all()
    assert (target[1] == 1).all()
    pred = torch.where(sky, 0.7, target).requires_grad_()
    loss, pairs = skyline_ranking_loss(pred, sky, measured, 0.05, 4)
    torch.testing.assert_close(loss, torch.tensor(0.3))
    assert pairs.any() and not pairs[1].any()
    loss.backward()
    assert (pred.grad[pairs] < 0).all() and (pred.grad[~pairs] == 0).all()
    ordered, _ = skyline_ranking_loss(target, sky, measured, 0.05, 4)
    empty, _ = skyline_ranking_loss(pred, sky, torch.zeros_like(sky), 0.05, 4)
    assert ordered.item() == empty.item() == 0
    empty.backward()


def test_vkitti_sky_mask_stays_registered_after_crop_flip_and_resize(tmp_path):
    cfg = recursive_load_config("config/train_sdwt_skyline.yaml")
    vkitti = cfg.dataset.train.dataset_list[1]
    vkitti.dir = "."
    vkitti.resize_to_hw = [176, 608]
    rgb = np.zeros((368, 1232, 3), dtype=np.uint8)
    sky = np.zeros(rgb.shape[:2], dtype=bool)
    sky[25:105, 130:450] = True
    depth = np.broadcast_to(np.arange(100, 1332, dtype=np.uint16), sky.shape).copy()
    depth[sky] = 65535
    labels = rgb.copy()
    labels[sky] = [90, 200, 255]
    def write_raster(kind, name, array):
        path = tmp_path / kind / "Scene02/clone/frames" / kind / "Camera_0" / name
        path.parent.mkdir(parents=True)
        Image.fromarray(array).save(path)
        return path.relative_to(tmp_path).as_posix()

    image_path = write_raster("rgb", "rgb_00000.jpg", rgb)
    depth_path = write_raster("depth", "depth_00000.png", depth)
    write_raster("classSegmentation", "classgt_00000.png", labels)
    split = tmp_path / "split.txt"
    split.write_text(f"{image_path} {depth_path}\n")
    vkitti.filenames = str(split)
    cfg.augmentation.lr_flip_p = 1.
    dataset = get_dataset(vkitti, tmp_path, DatasetMode.TRAIN, load_sky_mask=True,
                          depth_transform=get_depth_normalizer(cfg.depth_normalization),
                          augmentation_args=cfg.augmentation)
    sample = dataset[0]
    assert sample["sky_mask"].shape == (1, 176, 608)
    assert sample["sky_mask"].any()
    assert torch.equal(sample["sky_mask"], sample["known_far_mask"])
