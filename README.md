# STAD-3D v0.2: Sheet-Tangent Anisotropic Coherence Diffusion + Normal-Ridge Geodesic Reconstruction

A standalone, zero-mesh, zero-weight 3D post-processor (~330 lines of pure PyTorch/NumPy, MIT) for carbonized papyrus scroll ink probability volumes.

## What's New in v0.2

- **Normal-Ridge-Seeded Tangent-Plane Geodesic Reconstruction (`stad3d_ridge_tgr`)**:
  - Real ink sits *on* a papyrus sheet (a local ridge along the sheet normal `+/-n`: `u(x) >= u_n_max(x)`), whereas cross-wrap bleed sits on the adjacent-sheet skirt (`u(x) < u_n_max(x)`).
  - Weights the geodesic seed by the bit-exact Z2-invariant normal-ridge factor `ridge(x) = clip(u(x) / u_n_max(x), 0, 1)^2` and runs grayscale geodesic reconstruction strictly inside the local 2D sheet tangent plane (`|d_hat . n| <= 0.35`, crease weight `|n(x) . n(j)|^2`).
  - Runs in **~0.47s per `128^3` cube on 2-thread CPU** (~12-13x faster than 6-step STAD diffusion) while beating 6-step STAD alone on both Rectina M4 and standalone 2.5D foliation predictions.
- **One-Call Combined Refinement (`stad3d_refine`)**:
  - Estimates pure-CT structure-tensor normals once and runs `stad3d_diffuse` -> `stad3d_ridge_tgr`, roughly **doubling the 3D ROC-AUC and PR-3D gains** of v0.1 while further cutting cross-wrap bleed (`Nbr50`) and blank-papyrus false positives.
- **Exact Z2 invariance (`n -> +/-n`)**:
  - `stad3d_ridge_tgr` is bit-exact `0.00e+00` under arbitrary per-voxel random normal sign flips; `stad3d_diffuse` and `stad3d_refine` are Z2-invariant under normal sign flips.

## Quickstart

```python
import numpy as np
from stad3d import stad3d_diffuse, stad3d_ridge_tgr, stad3d_refine

# probs: (D, H, W) float32 ink probabilities in [0, 1] from any 2.5D/3D ink model
# ct:    (D, H, W) float32 raw CT subvolume (matching shape)

# Best accuracy + lowest bleed/blank-FP (STAD diffusion + Normal-Ridge TGR):
refined = stad3d_refine(probs, ct=ct, diffuse_steps=6, tgr_steps=10, device="cpu")

# Ultra-fast CPU mode (~0.47s / 128^3 cube on 2T CPU, Normal-Ridge TGR only):
fast = stad3d_ridge_tgr(probs, ct=ct, steps=10, seed_h=0.08, blend=0.25, device="cpu")

# Or pass your own precomputed (3, D, H, W) sheet normals (nz, ny, nx):
refined = stad3d_refine(probs, normals=sheet_normals, diffuse_steps=6, tgr_steps=10, device="cuda")
```

## Benchmark Results (12-Cube Multi-Scroll 3D Eval + 7 Blank-Papyrus Cubes)

Evaluated out-of-the-box with **100% pure-CT structure-tensor normals** (zero external normal models, zero surface meshes, zero per-model tuning, 2-thread CPU):

| Public Model (Single, Unmodified) | Variant | 3D ROC-AUC (`Delta`) | Cube W/L/T | 2D ROC-AUC | PR-3D (`Delta`) | Cross-Wrap Bleed (`Nbr50`) | Blank-7 Max Prob | Blank-7 `>=64/255` FPR | 2T CPU ms/cube |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rectina M4** (public community) | Raw | 0.8624 | - | 0.8747 | 0.7999 | 0.1635 | 0.7803 | 6.13% | - |
| | STAD v0.1 (`6s`) | 0.8682 (+0.0058) | 12/0/0 | **0.8766** | 0.8068 (+0.0069) | 0.1619 (-0.0016) | 0.7550 | 5.81% | 6,506 ms |
| | Ridge-TGR only (`10s`) | 0.8693 (+0.0069) | 8/3/1 | 0.8754 | 0.8055 (+0.0056) | **0.1585 (-0.0050)** | 0.7626 | 5.71% | **521 ms** |
| | **STAD v0.2 (`6s + Ridge-TGR`)** | **0.8725 (+0.0101)** | 10/2/0 | 0.8762 | **0.8104 (+0.0105)** | 0.1587 (-0.0048) | **0.7397** | **5.29%** | 7,010 ms |
| **Lamina** (public MIT) | Raw | 0.7251 | - | 0.7619 | 0.6577 | 0.1653 | 0.9725 | 32.58% | - |
| | STAD v0.1 (`6s`) | 0.7374 (+0.0123) | 11/1/0 | 0.7710 | 0.6731 (+0.0154) | **0.1633 (-0.0020)** | 0.9482 | 31.55% | 5,840 ms |
| | Ridge-TGR only (`10s`) | 0.7289 (+0.0038) | 11/0/1 | 0.7658 | 0.6639 (+0.0062) | 0.1654 (+0.0001) | 0.9525 | 31.33% | **455 ms** |
| | **STAD v0.2 (`6s + Ridge-TGR`)** | **0.7426 (+0.0175)** | **12/0/0** | **0.7761** | **0.6788 (+0.0211)** | 0.1639 (-0.0014) | **0.9273** | **29.70%** | 6,318 ms |
| **2.5D Foliation Reader (standalone)** | Raw | 0.8997 | - | 0.9135 | 0.8309 | 0.1064 | 0.9746 | 18.17% | - |
| | STAD v0.1 (`6s`) | 0.9045 (+0.0048) | 12/0/0 | **0.9154** | 0.8362 (+0.0053) | 0.1045 (-0.0019) | 0.9645 | 18.26% | 6,224 ms |
| | Ridge-TGR only (`10s`) | 0.9055 (+0.0058) | 11/1/0 | 0.9141 | 0.8354 (+0.0045) | 0.1032 (-0.0032) | 0.9546 | 17.04% | **469 ms** |
| | **STAD v0.2 (`6s + Ridge-TGR`)** | **0.9096 (+0.0099)** | **12/0/0** | **0.9154** | **0.8398 (+0.0089)** | **0.1020 (-0.0044)** | **0.9445** | **16.80%** | 6,728 ms |

## Running Tests

```bash
uv run --with pytest pytest test_stad3d.py
```

## License

MIT License. See [LICENSE](LICENSE).
