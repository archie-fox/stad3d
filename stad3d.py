"""STAD-3D: Sheet-Tangent Anisotropic Coherence Diffusion for 3D Scroll Ink Volumes.

Standalone, zero-mesh, zero-weight post-processor for any 3D ink probability volume.
Applies sheet-tangent-weighted diffusion in the local papyrus plane (I - n n^T)
and preferentially along coherent ink strokes, reducing cross-wrap bleed relative
to isotropic smoothing while bridging fragmented strokes and damping isolated noise.

License: MIT
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# 26-neighbor offsets: (dz, dy, dx, uz, uy, ux, 1 / ||d||)
_NEIGHBORS_26: tuple[tuple[int, int, int, float, float, float, float], ...] = tuple(
    (dz, dy, dx, dz / d, dy / d, dx / d, 1.0 / d)
    for dz in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if not (dz == 0 and dy == 0 and dx == 0)
    for d in [float((dz * dz + dy * dy + dx * dx) ** 0.5)]
)


def _gaussian_smooth_3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian filter for a (1, C, D, H, W) tensor."""
    if sigma <= 0.0:
        return x
    c = x.shape[1]
    r = max(1, int(round(2.5 * sigma)))
    grid = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-0.5 * (grid / sigma) ** 2)
    k1 = k1 / k1.sum()
    y = F.conv3d(F.pad(x, (0, 0, 0, 0, r, r), mode="replicate"), k1.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1), groups=c)
    y = F.conv3d(F.pad(y, (0, 0, r, r, 0, 0), mode="replicate"), k1.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1), groups=c)
    return F.conv3d(F.pad(y, (r, r, 0, 0, 0, 0), mode="replicate"), k1.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1), groups=c)


def _box_smooth_3d(x: torch.Tensor, k: int = 3) -> torch.Tensor:
    p = k // 2
    return F.avg_pool3d(F.pad(x[None, None], (p, p, p, p, p, p), mode="replicate"), kernel_size=k, stride=1)[0, 0]


@torch.no_grad()
def estimate_sheet_normals(
    ct: np.ndarray,
    sigma_deriv: float = 1.0,
    sigma_integ: float = 2.5,
    downsample: int = 2,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Estimate local papyrus sheet unit normals (3, D, H, W) directly from a 3D CT volume.

    Uses a 3D multi-scale structure tensor; the principal eigenvector points along the
    steepest CT intensity gradient (perpendicular to the layered papyrus sheets).
    Sign-flip ambiguity (+/-n) has zero effect on STAD-3D.
    """
    dev = torch.device(device)
    vol = torch.from_numpy(np.ascontiguousarray(ct, dtype=np.float32)).to(dev)
    vol = (vol - vol.mean()) / vol.std().clamp_min(1e-5)
    d, h, w = vol.shape

    s = _gaussian_smooth_3d(vol[None, None], sigma_deriv)[0, 0]
    p = F.pad(s[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    gz = 0.5 * (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1])
    gy = 0.5 * (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1])
    gx = 0.5 * (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2])

    j6 = _gaussian_smooth_3d(torch.stack([gz * gz, gy * gy, gx * gx, gz * gy, gz * gx, gy * gx])[None], sigma_integ)
    j_ds = F.avg_pool3d(j6, downsample, downsample)[0] if (downsample > 1 and min(d, h, w) >= 32 * downsample) else j6[0]

    j_cpu = j_ds.detach().cpu()
    sd, sh, sw = j_cpu.shape[1:]
    mats = torch.empty((sd * sh * sw, 3, 3), dtype=torch.float32)
    jzz, jyy, jxx, jzy, jzx, jyx = (j_cpu[i].reshape(-1) for i in range(6))
    mats[:, 0, 0], mats[:, 1, 1], mats[:, 2, 2] = jzz, jyy, jxx
    mats[:, 0, 1] = mats[:, 1, 0] = jzy
    mats[:, 0, 2] = mats[:, 2, 0] = jzx
    mats[:, 1, 2] = mats[:, 2, 1] = jyx

    _, evecs = torch.linalg.eigh(mats)
    n_ds = evecs[:, :, 2].T.reshape(3, sd, sh, sw)

    if (sd, sh, sw) != (d, h, w):
        n = F.interpolate(n_ds[None].to(dev), size=(d, h, w), mode="nearest")[0]
        j0 = j6[0]
        for _ in range(3):
            qz = j0[0] * n[0] + j0[3] * n[1] + j0[4] * n[2]
            qy = j0[3] * n[0] + j0[1] * n[1] + j0[5] * n[2]
            qx = j0[4] * n[0] + j0[5] * n[1] + j0[2] * n[2]
            qn = torch.sqrt(qz * qz + qy * qy + qx * qx + 1e-12)
            n = torch.stack([qz / qn, qy / qn, qx / qn], dim=0)
        return n.cpu().numpy().astype(np.float32)
    return n_ds.numpy().astype(np.float32)


@torch.no_grad()
def _stroke_tangent_field(u: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sign-flip-invariant stroke tangent e2 and coherence in the sheet plane I - n n^T."""
    p = F.pad(u[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    gz = 0.5 * (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1])
    gy = 0.5 * (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1])
    gx = 0.5 * (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2])

    gn = gz * n[0] + gy * n[1] + gx * n[2]
    gtz, gty, gtx = gz - gn * n[0], gy - gn * n[1], gx - gn * n[2]

    # Smooth 3x3 outer product g_t g_t^T before local frame projection (invariant to per-voxel +/-n flips)
    mzz, myy, mxx = _box_smooth_3d(gtz * gtz), _box_smooth_3d(gty * gty), _box_smooth_3d(gtx * gtx)
    mzy, mzx, myx = _box_smooth_3d(gtz * gty), _box_smooth_3d(gtz * gtx), _box_smooth_3d(gty * gtx)

    use_x = (n[2].abs() < 0.9).to(n.dtype)
    rx, ry = use_x, 1.0 - use_x
    rn = ry * n[1] + rx * n[2]
    t1z, t1y, t1x = -rn * n[0], ry - rn * n[1], rx - rn * n[2]
    t1_norm = torch.sqrt(t1z * t1z + t1y * t1y + t1x * t1x + 1e-12)
    t1z, t1y, t1x = t1z / t1_norm, t1y / t1_norm, t1x / t1_norm
    t2z, t2y, t2x = n[1] * t1x - n[2] * t1y, n[2] * t1z - n[0] * t1x, n[0] * t1y - n[1] * t1z

    j11 = t1z * (mzz * t1z + mzy * t1y + mzx * t1x) + t1y * (mzy * t1z + myy * t1y + myx * t1x) + t1x * (mzx * t1z + myx * t1y + mxx * t1x)
    j22 = t2z * (mzz * t2z + mzy * t2y + mzx * t2x) + t2y * (mzy * t2z + myy * t2y + myx * t2x) + t2x * (mzx * t2z + myx * t2y + mxx * t2x)
    j12 = t1z * (mzz * t2z + mzy * t2y + mzx * t2x) + t1y * (mzy * t2z + myy * t2y + myx * t2x) + t1x * (mzx * t2z + myx * t2y + mxx * t2x)

    tr, diff = j11 + j22, j11 - j22
    disc = torch.sqrt(diff * diff + 4.0 * j12 * j12 + 1e-12)
    lam1, lam2 = 0.5 * (tr + disc), 0.5 * (tr - disc).clamp_min(0.0)
    coh = ((lam1 - lam2) / (lam1 + lam2 + 1e-6)).clamp(0.0, 1.0)

    theta1 = 0.5 * torch.atan2(2.0 * j12, diff)
    c2, s2 = -torch.sin(theta1), torch.cos(theta1)
    e2 = torch.stack([c2 * t1z + s2 * t2z, c2 * t1y + s2 * t2y, c2 * t1x + s2 * t2x], dim=0)
    return e2 / torch.linalg.norm(e2, dim=0, keepdim=True).clamp_min(1e-6), coh


@torch.no_grad()
def stad3d_diffuse(
    probs: np.ndarray,
    ct: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    steps: int = 4,
    lam: float = 0.40,
    tan_power: float = 4.0,
    norm_power: float = 4.0,
    coherence_aniso: float = 0.85,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Apply STAD-3D Sheet-Tangent Anisotropic Coherence Diffusion to a 3D ink volume.

    Args:
        probs: (D, H, W) float32 ink probability volume in [0, 1].
        ct: Optional (D, H, W) raw CT volume; used to estimate sheet normals if `normals` is None.
        normals: Optional (3, D, H, W) unit sheet normals (nz, ny, nx); sign-flip invariant.
        steps: Number of explicit diffusion steps (default: 4; 4-6 recommended for single models).
        lam: Per-step mixing rate in (0, 1] (default: 0.40).
        tan_power: Exponent on `(1 - (d_hat . n)^2)` suppressing normal-axis bleed (default: 4.0).
        norm_power: Exponent on `|n(x) . n(x+d)|` stopping diffusion at creases (default: 4.0).
        coherence_aniso: Stroke-tangent anisotropy in [0, 1] (default: 0.85).
        device: Torch device ('cpu', 'cuda', or 'mps').

    Returns:
        Refined (D, H, W) float32 ink probability volume in [0, 1].
    """
    if steps <= 0 or lam <= 0.0:
        return np.ascontiguousarray(probs, dtype=np.float32)
    if normals is None:
        if ct is None:
            raise ValueError("Provide either `normals` (3, D, H, W) or `ct` (D, H, W).")
        normals = estimate_sheet_normals(ct, device=device)

    dev = torch.device(device)
    u = torch.from_numpy(np.ascontiguousarray(probs, dtype=np.float32)).to(dev).clamp(0.0, 1.0)
    n = torch.from_numpy(np.ascontiguousarray(normals, dtype=np.float32)).to(dev)
    n = n / torch.linalg.norm(n, dim=0, keepdim=True).clamp_min(1e-6)
    d, h, w = u.shape
    n_pad = F.pad(n[None], (1, 1, 1, 1, 1, 1), mode="replicate")[0]

    for _ in range(steps):
        u_pad = F.pad(u[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        e2, coh = _stroke_tangent_field(u, n)
        num, den = torch.zeros_like(u), torch.zeros_like(u)
        for dz, dy, dx, uz, uy, ux, inv_dist in _NEIGHBORS_26:
            sz, sy, sx = slice(1 + dz, 1 + dz + d), slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w)
            dot_n = uz * n[0] + uy * n[1] + ux * n[2]
            w_tan = (1.0 - dot_n * dot_n).clamp_min(0.0).pow(tan_power)
            n_nb = n_pad[:, sz, sy, sx]
            n_dot = (n[0] * n_nb[0] + n[1] * n_nb[1] + n[2] * n_nb[2]).abs().clamp(0.0, 1.0)
            dot_e2 = uz * e2[0] + uy * e2[1] + ux * e2[2]
            aniso = (1.0 - coherence_aniso * coh) + (coherence_aniso * coh) * (dot_e2 * dot_e2)
            w_ij = inv_dist * w_tan * n_dot.pow(norm_power) * aniso
            num.add_(w_ij * u_pad[sz, sy, sx])
            den.add_(w_ij)
        eff_lam = float(lam) * (den > 1e-4).to(u.dtype)
        u = (1.0 - eff_lam) * u + eff_lam * (num / den.clamp_min(1e-6))

    return u.clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
