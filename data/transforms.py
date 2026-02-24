"""
Synchronized augmentation utilities for paired HR / HAT images.
All transforms are applied identically to both images.
"""

import random

import torch


def random_crop(img1, img2, patch_size):
    """
    Synchronized random crop of two same-sized images.

    Parameters
    ----------
    img1, img2 : (C, H, W) tensors
    patch_size  : int (HR-resolution crop size, default 192)

    Returns
    -------
    patch1, patch2 : (C, patch_size, patch_size)
    """
    _, H, W = img1.shape
    y = random.randint(0, H - patch_size)
    x = random.randint(0, W - patch_size)
    return (
        img1[:, y : y + patch_size, x : x + patch_size],
        img2[:, y : y + patch_size, x : x + patch_size],
    )


def random_augment(img1, img2):
    """
    Synchronized random flip + 90° rotation.

    Parameters
    ----------
    img1, img2 : (C, H, W) tensors

    Returns
    -------
    aug1, aug2 : augmented tensors (same transform applied to both)
    """
    # Horizontal flip
    if random.random() > 0.5:
        img1 = torch.flip(img1, dims=[2])
        img2 = torch.flip(img2, dims=[2])

    # Vertical flip
    if random.random() > 0.5:
        img1 = torch.flip(img1, dims=[1])
        img2 = torch.flip(img2, dims=[1])

    # Random 90° rotation (k ∈ {0,1,2,3})
    k = random.randint(0, 3)
    if k > 0:
        img1 = torch.rot90(img1, k, dims=[1, 2])
        img2 = torch.rot90(img2, k, dims=[1, 2])

    return img1, img2
