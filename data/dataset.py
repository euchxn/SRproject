"""
ResidualDiffusionDataset — loads HR + HAT-cached pairs, computes residual on-the-fly.

Spec reference: §6.
"""

import os
from glob import glob

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import random_augment, random_crop


def load_image(path):
    """
    Load image as (C, H, W) float32 tensor in [0, 1].
    Supports .npy and standard image formats (png, jpg, tif).
    """
    if path.endswith(".npy"):
        img = np.load(path).astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
        if img.ndim == 3 and img.shape[2] == 3:
            img = np.transpose(img, (2, 0, 1))  # HWC → CHW
        return torch.from_numpy(img)
    else:
        img = Image.open(path).convert("RGB")
        img = np.array(img, dtype=np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC → CHW
        return torch.from_numpy(img)


class ResidualDiffusionDataset(Dataset):
    """
    Yields {residual, i_hat, hr} patches for diffusion training.

    Directory layout expected:
        hr_dir/       — HR ground-truth images
        hat_cache_dir/ — HAT-S x4 outputs (same filenames)

    Both directories must contain the same number of files sorted in
    matching order.
    """

    EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"}

    def __init__(self, hr_dir, hat_cache_dir, patch_size=192, augment=True):
        super().__init__()
        self.patch_size = patch_size
        self.augment = augment

        self.hr_paths = sorted(self._gather(hr_dir))
        self.hat_paths = sorted(self._gather(hat_cache_dir))

        assert len(self.hr_paths) == len(self.hat_paths), (
            f"HR ({len(self.hr_paths)}) and HAT cache ({len(self.hat_paths)}) "
            f"image counts do not match."
        )
        assert len(self.hr_paths) > 0, f"No images found in {hr_dir}"

    def _gather(self, directory):
        paths = []
        for ext in self.EXTENSIONS:
            paths.extend(glob(os.path.join(directory, f"*{ext}")))
        return paths

    def __len__(self):
        return len(self.hr_paths)

    def __getitem__(self, idx):
        hr = load_image(self.hr_paths[idx])         # (3, H, W)
        i_hat = load_image(self.hat_paths[idx])      # (3, H, W)

        # Synchronized random crop
        hr_patch, hat_patch = random_crop(hr, i_hat, self.patch_size)

        # Synchronized augmentation
        if self.augment:
            hr_patch, hat_patch = random_augment(hr_patch, hat_patch)

        # Residual (diffusion target)
        residual = hr_patch - hat_patch              # (3, 192, 192)

        return {
            "residual": residual,     # diffusion target
            "i_hat": hat_patch,       # condition for UNet
            "hr": hr_patch,           # for evaluation
        }
