import json

import numpy as np
import pytest
import torch

from polyp import data
from polyp.data import SegDataset, near_duplicates
from polyp.evaluate import dice_iou
from polyp.model import UNet, build
from polyp.train import batch_dice, dice_loss


def test_dice_iou():
    a = np.zeros((10, 10), bool)
    a[:5] = True
    b = np.zeros((10, 10), bool)
    b[:5, :5] = True
    d, i = dice_iou(b, a)
    assert d == pytest.approx(2 * 25 / 75) and i == pytest.approx(25 / 50)
    assert dice_iou(a, a) == (1.0, 1.0)
    assert dice_iou(np.zeros_like(a), np.zeros_like(a)) == (1.0, 1.0)
    assert dice_iou(np.zeros_like(a), a)[0] == 0


def test_losses():
    y = torch.zeros(1, 1, 8, 8)
    y[..., :4, :] = 1
    perfect = (y * 2 - 1) * 20
    assert dice_loss(perfect, y).item() < 0.01 and batch_dice(perfect, y).item() == 1
    assert dice_loss(-perfect, y).item() > 0.9


def test_augmentation_moves_image_and_mask_together():
    X = np.zeros((1, 32, 32, 3), np.uint8)
    X[0, :8, :8] = 255                       # carré blanc en haut à gauche
    Y = np.zeros((1, 32, 32), np.uint8)
    Y[0, :8, :8] = 1
    ds = SegDataset(X, Y, augment=True, seed=1)
    for _ in range(20):
        x, y = ds[0]
        bright = x.mean(0) > x.mean()           # pixels du carré (malgré luminosité/contraste)
        assert torch.equal(bright, y[0].bool())


def test_models_keep_resolution():
    for m in (UNet(base=8), build("resnet_unet_scratch")):
        assert m(torch.zeros(1, 3, 64, 64)).shape == (1, 1, 64, 64)


def test_split_is_disjoint_and_frozen():
    split = json.loads(data.SPLIT_FILE.read_text())
    sets = [set(split[k]) for k in ("train", "val", "test")]
    assert [len(s) for s in sets] == [700, 150, 150]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_near_duplicates():
    rng = np.random.default_rng(0)
    train = rng.integers(0, 255, (5, 64, 64, 3), dtype=np.uint8)
    test = np.stack([train[2], rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)])
    assert near_duplicates(test, train) == [0]
