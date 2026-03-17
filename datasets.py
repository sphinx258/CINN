import glob
import os
import random
from typing import Callable, List

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

import config as c


def to_rgb(image: Image.Image) -> Image.Image:
    rgb_image = Image.new("RGB", image.size)
    rgb_image.paste(image)
    return rgb_image


class Compose:
    def __init__(self, ops: List[Callable]):
        self.ops = ops

    def __call__(self, img):
        for op in self.ops:
            img = op(img)
        return img


class RandomHorizontalFlip:
    def __call__(self, img):
        return img.transpose(Image.FLIP_LEFT_RIGHT) if random.random() < 0.5 else img


class RandomVerticalFlip:
    def __call__(self, img):
        return img.transpose(Image.FLIP_TOP_BOTTOM) if random.random() < 0.5 else img


class RandomCrop:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image):
        w, h = img.size
        th = tw = self.size
        if w < tw or h < th:
            pad_w = max(tw - w, 0)
            pad_h = max(th - h, 0)
            new_img = Image.new('RGB', (w + pad_w, h + pad_h))
            new_img.paste(img, (0, 0))
            img = new_img
            w, h = img.size
        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)
        return img.crop((j, i, j + tw, i + th))


class CenterCrop:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image):
        w, h = img.size
        th = tw = self.size
        if w < tw or h < th:
            pad_w = max(tw - w, 0)
            pad_h = max(th - h, 0)
            new_img = Image.new('RGB', (w + pad_w, h + pad_h))
            new_img.paste(img, (0, 0))
            img = new_img
            w, h = img.size
        i = max((h - th) // 2, 0)
        j = max((w - tw) // 2, 0)
        return img.crop((j, i, j + tw, i + th))


class ToTensor:
    def __call__(self, img: Image.Image):
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=-1)
        arr = arr.transpose(2, 0, 1)
        return torch.from_numpy(arr)


class ImageDataset(Dataset):
    def __init__(self, transforms_=None, mode="train"):
        self.transform = transforms_
        self.mode = mode
        if mode == 'train':
            pattern = os.path.join(c.TRAIN_PATH, f'*.{c.format_train}')
        elif mode == 'val':
            pattern = os.path.join(c.VAL_PATH, f'*.{c.format_val}')
        else:
            pattern = os.path.join(c.TEST_PATH, f'*.{c.format_test}')
        self.files = sorted(glob.glob(pattern))

    def __getitem__(self, index):
        image = Image.open(self.files[index])
        image = to_rgb(image)
        if self.transform is not None:
            image = self.transform(image)
        return image

    def __len__(self):
        return len(self.files)


transform = Compose([
    RandomHorizontalFlip(),
    RandomVerticalFlip(),
    RandomCrop(c.cropsize),
    ToTensor(),
])

transform_val = Compose([
    CenterCrop(c.cropsize_val),
    ToTensor(),
])


def _make_loader(mode: str, batch_size: int, shuffle: bool, drop_last: bool):
    ds = ImageDataset(transforms_=transform if mode == 'train' else transform_val, mode=mode)
    if len(ds) == 0:
        return []
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
        num_workers=0,
        drop_last=drop_last,
    )


trainloader = _make_loader('train', c.batch_size, True, True)
validloader = _make_loader('val', c.batchsize_val, False, True)
testloader = _make_loader('test', c.batchsize_val, False, True)
