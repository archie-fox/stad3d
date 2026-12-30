# STAD-3D v0.4: Sheet-Tangent Anisotropic Diffusion + Normal-Ridge Geodesic Reconstruction

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/archie-fox/stad3d/actions/workflows/ci.yml/badge.svg)](https://github.com/archie-fox/stad3d/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Standalone, zero-weight, zero-mesh, `Z2`-exact 3D ink post-processor and OME-Zarr/TIFF/NPY CLI (MIT) for Vesuvius Challenge 3D ink probability volumes. Improves 3D ink ROC-AUC (`+0.0101` on MIT `Rectina M4`, `+0.0175` on `Lamina 3D`) and lowers blank-papyrus false positives (`6.13% -> 5.29%` `>=64/255` FPR on M4), with modest cross-wrap bleed reduction (`Nbr50` `-3%` on M4, `<1%` on Lamina), using 100% pure-CT structure-tensor normals.

Companion tools: **[vesuvius-lite](https://github.com/archie-fox/vesuvius-lite)** (zero-PyTorch 2.5D CPU ink reading engine) and **[sheet-guard](https://github.com/archie-fox/sheet-guard)** (zero-ML pure-CT wrap-switch detection and `.tifxyz` surface-sheet repair).

## Real Multi-Scroll 3D Results (Before -> After, 100% Pure-CT Normals)

### 1. Four Real Herculaneum Scrolls: Raw 3D Prediction vs `STAD-3D + Ridge-TGR`

![STAD-3D real multi-scroll before and after ink sharpening](assets/stad3d_real_scrolls_before_after.png)

*Zero weights, zero meshes, zero per-model tuning across 4 distinct scrolls (`PHerc0841`, `PHerc0139`, `PHerc1447` lower-2/3, `PHerc0343P`) on external unmodified public models (`evilaliv3/rectina` M4, listed under MIT in upstream root `LICENSE`, and `Lamina` 3D; `stad3d` itself is pure MIT with zero bundled weights or training data). Bridges coherent ink strokes inside the local 2D papyrus sheet plane while suppressing blank-papyrus noise and off-sheet false positives.*

### 2. Orthogonal Cross-Wrap Bleed Suppression (3 Real Scrolls)

![STAD-3D orthogonal cross-wrap bleed suppression](assets/stad3d_xz_bleed_suppression.png)

*Orthogonal cross-sections sliced perpendicular to the stacked papyrus wraps (`PHerc1447` lower-2/3, `PHerc0343P`, `PHerc0814`): the bit-exact `Z2`-invariant normal-ridge factor `ridge(x) = clip(u(x) / u_n_max(x), 0, 1)^2` trims off-sheet bleed skirts (`Nbr50` `-3%` on M4, `<1%` on Lamina) while improving 3D ROC-AUC and blank-papyrus specificity along the true recto sheet.*

## Install & 1-Command CLI (`stad3d sharpen`)

Supports **OME-Zarr v2** (`.zarr` plain arrays and multiscale `0/` groups with `--crop-zyx`), **multi-page 3D TIFF** (`.tif`/`.tiff`), **`.npy`**, and **`.npz`**, with automatic **3D Hann-blended tiled streaming** for arbitrarily large scroll volumes:

```bash
uv pip install "git+https://github.com/archie-fox/stad3d.git@v0.4.0"

# Sharpen an OME-Zarr v2 3D ink volume (best accuracy: STAD diffusion + Normal-Ridge TGR)
stad3d sharpen \
  --pred pred_3d.zarr \
  --ct ct_3d.zarr \
  --voxel-um 8.64 \
  --out sharpened.zarr

# Ultra-fast CPU mode (~0.47 s per 128^3 cube on 2T CPU: Normal-Ridge TGR only)
stad3d sharpen \
  --pred pred_3d.tif \
  --ct ct_3d.tif \
  --out sharpened.tif \
  --mode ridge-tgr

# Crop and sharpen a 128^3 subvolume directly from a full-scroll OME-Zarr v2 store
stad3d sharpen \
  --pred full_pred.zarr \
  --ct full_ct.zarr \
  --crop-zyx 2048,3072,2560 \
  --crop-size 128,128,128 \
  --out crop_sharpened.npy
```

`stad3d refine` is also provided as an alias for `stad3d sharpen`. Pass `--json` before `sharpen` for machine-readable output, `--from-logits` if your volume stores raw logits, or `--tile-size 128 --overlap 32` to bound RAM on large crops.

## Python API

```python
import numpy as np
from stad3d import stad3d_diffuse, stad3d_ridge_tgr, stad3d_refine, stad3d_sharpen_tiled

# probs: (D, H, W) float32 ink probabilities in [0, 1] from any 2.5D/3D ink model
# ct:    (D, H, W) float32 raw CT subvolume (matching shape)

# Best accuracy + lowest bleed/blank-FP (STAD diffusion + Normal-Ridge TGR):
refined = stad3d_refine(probs, ct=ct, diffuse_steps=6, tgr_steps=10, device="cpu")

# Ultra-fast CPU mode (~0.47 s / 128^3 cube on 2T CPU, Normal-Ridge TGR only):
fast = stad3d_ridge_tgr(probs, ct=ct, steps=10, seed_h=0.08, blend=0.25, device="cpu")

# Large volumes with seam-free 3D Hann tiling:
large = stad3d_sharpen_tiled(probs, ct=ct, tile_size=128, overlap=32, device="cpu")
```

## Benchmark Results (12-Cube Multi-Scroll 3D Eval + 7 Blank-Papyrus Cubes)

Evaluated out-of-the-box on **100% public unmodified models** across 12 labeled real-scroll `128^3` cubes (`PHerc1447` lower-2/3, `PHerc0009B`, `PHerc0343P`, `PHerc0814`) plus 7 blank-papyrus control cubes using **100% pure-CT structure-tensor normals** (zero external normal models, zero surface meshes, zero per-model tuning, 2-thread CPU):

| Public Model (Unmodified, MIT) | Variant | 3D ROC-AUC (`Delta`) | Cube W/L/T | 2D ROC-AUC | PR-3D (`Delta`) | Cross-Wrap Bleed (`Nbr50`) | Blank-7 Max Prob | Blank-7 `>=64/255` FPR | 2T CPU ms/cube |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rectina M4** (`evilaliv3/rectina`, root `LICENSE` MIT) | Raw | 0.8624 | - | 0.8747 | 0.7999 | 0.1635 | 0.7803 | 6.13% | - |
| | STAD (`6s`) | 0.8682 (+0.0058) | 12/0/0 | **0.8766** | 0.8068 (+0.0069) | 0.1619 (-0.0016) | 0.7550 | 5.81% | 6,506 ms |
| | Ridge-TGR only (`10s`) | 0.8693 (+0.0069) | 8/3/1 | 0.8754 | 0.8055 (+0.0056) | **0.1585 (-0.0050)** | 0.7626 | 5.71% | **521 ms** |
| | **STAD-3D (`6s + Ridge-TGR`)** | **0.8725 (+0.0101)** | 10/2/0 | 0.8762 | **0.8104 (+0.0105)** | 0.1587 (-0.0048) | **0.7397** | **5.29%** | 7,010 ms |
| **Lamina** (public MIT 3D volume) | Raw | 0.7251 | - | 0.7619 | 0.6577 | 0.1653 | 0.9725 | 32.58% | - |
| | STAD (`6s`) | 0.7374 (+0.0123) | 11/1/0 | 0.7710 | 0.6731 (+0.0154) | **0.1633 (-0.0020)** | 0.9482 | 31.55% | 5,840 ms |
| | Ridge-TGR only (`10s`) | 0.7289 (+0.0038) | 11/0/1 | 0.7658 | 0.6639 (+0.0062) | 0.1654 (+0.0001) | 0.9525 | 31.33% | **455 ms** |
| | **STAD-3D (`6s + Ridge-TGR`)** | **0.7426 (+0.0175)** | **12/0/0** | **0.7761** | **0.6788 (+0.0211)** | 0.1639 (-0.0014) | **0.9273** | **29.70%** | 6,318 ms |

## How It Works

1. **Pure-CT 3D Structure-Tensor Normals (`estimate_sheet_normals`)**: Recovers local papyrus sheet normals `+/-n(x)` directly from raw CT without any surface mesh or neural normal predictor.
2. **Sheet-Tangent Anisotropic Coherence Diffusion (`stad3d_diffuse`)**: Applies Weickert coherence-steered diffusion strictly inside the local 2D tangent plane `(I - n n^T)` with crease gating `|n(x) . n(j)|^4`, bridging fragmented strokes across noisy pixels without smearing across adjacent wraps.
3. **Normal-Ridge-Seeded Tangent Geodesic Reconstruction (`stad3d_ridge_tgr`)**: Real ink sits on a local ridge along the sheet normal (`u(x) >= u_n_max(x)`), whereas cross-wrap bleed sits on the adjacent-sheet skirt (`u(x) < u_n_max(x)`). Weighting geodesic seeds by `ridge(x) = clip(u(x) / u_n_max(x), 0, 1)^2` suppresses bleed skirts and isolated blank-sheet noise while preserving connected strokes (`0.00e+00` bit-exact under arbitrary per-voxel `+/-n` normal sign flips).

## Independent Community Adaptation (`RectoKnife-3D` `LN-STAD`)

- [`lucasan123/rectoknife-3d-ink`](https://github.com/lucasan123/rectoknife-3d-ink) (MIT, commit `e162d6a`, Dec 28, 2026) independently adapted `STAD-3D` as `LN-STAD` (substituting the model's **learned 3D normals** rather than `stad3d`'s pure-CT structure-tensor normals).
- Clean test on unseen `PHerc0841` (`s2+s3`, `56,639` Gold points; `0` training blocks, though `w00` was used for model/step selection): `LN-STAD` improved **5/5 pure-3D models** by `+0.0019` to `+0.0033` (`band_max`) and `+0.0034` to `+0.0073` (`mean3`), and by `+0.0012` to `+0.0017` across 40 random letters (every 95% cluster-bootstrap CI `> 0`).
- *Overlap note:* `RectoKnife-3D` trained on `30` lower-2/3 `PHerc1447` blocks (`z <= 14,336 < 15,942`), so its clean `LN-STAD` proof is strictly on unseen `PHerc0841` (not `PHerc1447`).

## What's New in v0.4.0

- **OME-NGFF v0.4 `coordinateTransformations` + VC3D `meta.json` (`--voxel-um`)**: Emits standard OME-NGFF scale transforms on OME-Zarr v2 outputs and writes VC3D-compatible `meta.json` when `--voxel-um` is provided.
- **CI hygiene & expanded release guard**: Fixed `.venv/` traversal in the repo hygiene test and expanded leak checks. See [CHANGELOG.md](CHANGELOG.md) for earlier releases.

## Running Tests & Lint

```bash
uvx ruff check .
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --group dev pytest -v
```

## License

MIT License. See [LICENSE](LICENSE). The `stad3d` codebase ships pure-MIT code with zero bundled model weights and zero bundled training data. External models evaluated in the benchmark remain under their respective upstream terms (`evilaliv3/rectina` M4 is explicitly listed under MIT in upstream root `LICENSE`, Copyright (c) 2026 Giovanni Pellerano; `stad3d` does not evaluate `rectina-m5` or `rectina-m6`).
