# STAD-3D: Sheet-Tangent Anisotropic Coherence Diffusion

A standalone, zero-mesh, zero-weight 3D post-processor (`~200`-line, 198 lines of pure PyTorch/NumPy) for carbonized papyrus scroll ink probability volumes.

## Why STAD-3D?

3D ink detection models produce voxel-wise probability volumes that often suffer from:
- **Fragmented ink strokes** along the papyrus sheet,
- **Isolated false-positive speckles** on blank papyrus, and
- **Cross-wrap bleed** when smoothed with plain isotropic 3D filters.

**STAD-3D** addresses these without requiring a surface mesh or any trained neural weights:
1. **Sheet-tangent-weighted diffusion (reduced cross-wrap bleed)**: Weights each 26-connected neighbor by $(1 - (\hat{\mathbf{d}} \cdot \mathbf{n})^2)^p$ (`p = 4` by default) to prioritize diffusion inside the local papyrus tangent plane $I - \mathbf{n}\mathbf{n}^\top$. Normal-axis neighbors receive zero weight; diagonal neighbors retain a small residual weight (e.g. $(1/2)^4 = 1/16$ at $45^\circ$), so cross-wrap bleed is reduced relative to isotropic smoothing rather than strictly zero.
2. **Crease stopping**: Multiplies neighbor weights by $|\mathbf{n}(\mathbf{x}) \cdot \mathbf{n}(\mathbf{x}+\mathbf{d})|^q$ so diffusion attenuates across sharp folds and sheet dislocations.
3. **Weickert stroke-tangent coherence**: Computes a sign-flip-invariant 2D tangent structure tensor of the ink field and steers diffusion preferentially along the local stroke direction $\mathbf{e}_2 = \mathbf{n} \times \mathbf{e}_1$.
4. **Built-in pure-CT normal estimation**: If you do not already have a sheet normal field, `estimate_sheet_normals(ct)` computes unit normals directly from the raw CT volume via a 3D multi-scale structure tensor (`~0.4s` per `128^3` cube on Apple MPS / GPU, `~1s` on CPU, zero neural weights).

## Quickstart

```python
import numpy as np
from stad3d import stad3d_diffuse

# probs: (D, H, W) float32 ink probabilities in [0, 1] from any 2.5D/3D ink model
# ct:    (D, H, W) float32 raw CT subvolume (matching shape)
refined = stad3d_diffuse(probs, ct=ct, steps=4, lam=0.40, device="cuda")

# Or pass your own precomputed (3, D, H, W) sheet normals (nz, ny, nx):
refined = stad3d_diffuse(probs, normals=sheet_normals, steps=4, lam=0.40, device="cuda")
```

## Benchmark Results (Public Rectina M4, 12-Cube 3D Eval + 7 Blank-Papyrus Cubes)

Evaluated out-of-the-box on **Rectina M4** (public community model) with **pure-CT structure-tensor normals** (zero external normal models, zero tuning), alongside a **plain 3x3x3 isotropic 26-neighbor control** using the same `inv_dist` stencil and step size (`lam=0.40`):

| Variant (Rectina M4) | 3D ROC-AUC | 2D-max ROC-AUC | PR-3D | Rec@1% | Cross-Wrap Bleed (NbrFPR@TPR50, lower better) | Blank-7 Max Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw | 0.8624 | 0.8747 | 0.7999 | 37.14% | 0.1635 | 0.7803 |
| + Isotropic 3x3x3 control (6 steps, `lam=0.40`) | 0.8745 (+0.0121) | 0.8795 (+0.0048) | 0.8149 (+0.0150) | 38.24% (+1.10pp) | 0.1648 (+0.0013) | 0.7228 (-0.0575) |
| + STAD-3D (4 steps default, pure CT) | 0.8667 (+0.0043) | 0.8760 (+0.0013) | 0.8050 (+0.0051) | 37.79% (+0.65pp) | 0.1623 (-0.0012) | 0.7593 (-0.0210) |
| + STAD-3D (6 steps, pure CT) | 0.8682 (+0.0058) | 0.8766 (+0.0019) | 0.8068 (+0.0069) | 38.02% (+0.88pp) | **0.1619 (-0.0016)** | 0.7550 (-0.0253) |

### Per-Cube Spread and 1,000-Resample Bootstrap 95% CIs (12 Cubes)

- **STAD-3D (6 steps) vs Raw**:
  - 3D ROC-AUC: `+0.0058` macro (`12/12` cubes improved; min/med/max `+0.0005 / +0.0041 / +0.0142`; 95% CI `[+0.0034, +0.0084]`)
  - PR-3D: `+0.0069` macro (`11/12` improved; min/med/max `-0.0007 / +0.0050 / +0.0173`; 95% CI `[+0.0040, +0.0101]`)
  - 2D-max ROC-AUC: `+0.0019` macro (`10/12` improved; min/med/max `-0.0019 / +0.0016 / +0.0055`; 95% CI `[+0.0008, +0.0030]`)
  - Rec@1%: `+0.88pp` (`10/12` improved; min/med/max `-1.14 / +0.27 / +4.52 pp`; 95% CI `[+0.13, +1.79] pp`)
  - NbrFPR@TPR50 (bleed): `-0.0016` macro (`11/12` improved; min/med/max `-0.0053 / -0.0018 / +0.0049`; 95% CI `[-0.0030, +0.0001]`)
- **STAD-3D (4 steps default) vs Raw**:
  - 3D ROC-AUC: `+0.0043` macro (`12/12` improved; min/med/max `+0.0005 / +0.0029 / +0.0102`; 95% CI `[+0.0025, +0.0062]`)
  - NbrFPR@TPR50 (bleed): `-0.0012` macro (`10/12` improved; min/med/max `-0.0038 / -0.0014 / +0.0034`; 95% CI `[-0.0022, -0.00004]`)
- **STAD-3D (6 steps) vs Isotropic 3x3x3 control (6 steps)**:
  - Plain isotropic smoothing gains more 3D ROC (`+0.0121` vs `+0.0058`; STAD-3D minus Iso `-0.0063`, 95% CI `[-0.0093, -0.0036]`), PR-3D (`-0.0081`, 95% CI `[-0.0116, -0.0048]`), and 2D-max ROC (`-0.0030`, 95% CI `[-0.0061, -0.0006]`), because 3D averaging smooths noise in all directions.
  - STAD-3D's main advantage over isotropic smoothing is **bleed control**: isotropic smoothing raises mean NbrFPR@TPR50 (`+0.0013`, worst cube `+0.0435`), whereas STAD-3D lowers it (`-0.0016`, `11/12` cubes improved, worst cube `+0.0049`; STAD-3D minus Iso `-0.0029`, 95% CI `[-0.0119, +0.0028]`) and keeps Rec@1% strictly positive across resamples (`[+0.13, +1.79] pp` vs isotropic's `[-0.71, +3.07] pp`).

## Running Tests

```bash
uv run --with pytest pytest
```

## License

MIT License. See [LICENSE](LICENSE).
