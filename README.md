# HAT-YODA Residual Diffusion SR

This folder implements a two-stage SR pipeline based on `architecture_spec.md`:

- **Stage 1**: frozen, pre-trained HAT-S x4 baseline
- **Stage 2**: residual diffusion UNet + YODA masking sampler

## Setup

```bash
cd /home/modulabs/SRmodel
python3 -m pip install torch torchvision numpy pillow tqdm pyyaml
```

Optional metric dependencies for full evaluation:

```bash
python3 -m pip install scikit-image lpips
```

## Directory Layout

- `models/`: residual UNet, diffusion process, YODA sampler
- `data/`: paired dataset + paired augment helpers
- `scripts/`: cache, train, inference, evaluate
- `configs/default.yaml`: default hyperparameters and run-time settings

## Smoke Test (No HAT Needed)

Run a fast, CPU/GPU-compatible import and shape check to verify code paths
work before downloading/preparing any models.

```bash
python3 scripts/smoke_test.py --device cpu --steps 8 --size 64
```

Expected output:

- Synthetic inference sample output shape
- Diffusion training-loss scalar
- Dataset sample shapes

## Stage 1: cache HAT-S outputs (required before training)

1. Prepare LR image folder, e.g. `datasets/train/lr`.
2. Download/copy HAT weights to `pretrained/HAT-S_SRx4.pth`.
3. Install HAT package (repo required by `from hat.archs.hat_arch import HAT`):

```bash
cd /home/modulabs
git clone https://github.com/XPixelGroup/HAT
cd HAT
python3 -m pip install -e .
```

4. Run caching:

```bash
cd /home/modulabs/SRmodel
python3 scripts/cache_hat.py \
  --lr_dir datasets/train/lr \
  --out_dir datasets/train/hat_cache \
  --ckpt pretrained/HAT-S_SRx4.pth \
  --tile_size 128 --tile_overlap 16 --scale 4
```

## Train residual diffusion

Update paths in `configs/default.yaml` first:

- `data.data_root`: should point to dataset root containing `train/hr` and `train/hat_cache`

Then run:

```bash
cd /home/modulabs/SRmodel
python3 scripts/train.py --config configs/default.yaml
```

For quick smoke sanity checks, reduce `training.total_steps` temporarily in a copy config.

## Inference

After training, run inference on a single LR image or directory.

```bash
python3 scripts/inference.py \
  --input /path/to/lr_image.png \
  --output /path/to/sr_output.png \
  --unet_ckpt outputs/checkpoints/step_0500000.pt \
  --config configs/default.yaml
```

## Evaluate

```bash
python3 scripts/evaluate.py \
  --sr_dir outputs/sr_results \
  --hr_dir datasets/test/hr \
  --hat_dir datasets/test/hat_cache
```

## Notes

- Stage 1 HAT is inference-only and loaded in frozen mode in the scripts above.
- Existing `train.py` defaults to EMA + mixed precision and expects paired HR/HAT data.
- If you only want to validate code quickly, run `smoke_test.py` first.
