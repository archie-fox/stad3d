"""STAD-3D v0.3: Sheet-Tangent Anisotropic Coherence Diffusion & Normal-Ridge Geodesic Reconstruction.

Standalone, zero-mesh, zero-weight 3D post-processor for any 3D scroll ink probability volume.
Combines two sheet-tangent, Z2 (normal sign-flip) invariant operators:
  1. `stad3d_diffuse`: Weickert coherence-steered anisotropic diffusion inside the local
     papyrus tangent plane (I - n n^T), bridging fragmented strokes while reducing cross-wrap bleed.
  2. `stad3d_ridge_tgr`: Normal-Ridge-Seeded Tangent-Plane Geodesic Reconstruction, which
     seeds geodesic propagation only from local normal-axis ridges (true ink sheets, not
     adjacent-sheet bleed skirts) and reconstructs connected strokes along the 2D sheet plane,
     simultaneously lifting 3D ROC/PR-AUC, reducing cross-wrap bleed, and cutting blank-sheet noise.
  3. `stad3d_refine` / `stad3d_sharpen_tiled`: One-call pipeline estimating pure-CT normals once
     and applying `stad3d_diffuse` -> `stad3d_ridge_tgr` (with optional 3D Hann tiled streaming).

License: MIT
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

__version__ = "0.3.0"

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
    Sign-flip ambiguity (+/-n) has zero effect on STAD-3D operators.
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


def _resolve_normals(
    ct: np.ndarray | None,
    normals: np.ndarray | None,
    device: torch.device,
) -> torch.Tensor:
    if normals is None:
        if ct is None:
            raise ValueError("Provide either `normals` (3, D, H, W) or `ct` (D, H, W).")
        normals = estimate_sheet_normals(ct, device=device)
    n = torch.from_numpy(np.ascontiguousarray(normals, dtype=np.float32)).to(device)
    return n / torch.linalg.norm(n, dim=0, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def _stroke_tangent_field(u: torch.Tensor, n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sign-flip-invariant stroke tangent e2 and coherence in the sheet plane I - n n^T."""
    p = F.pad(u[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    gz = 0.5 * (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1])
    gy = 0.5 * (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1])
    gx = 0.5 * (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2])

    gn = gz * n[0] + gy * n[1] + gx * n[2]
    gtz, gty, gtx = gz - gn * n[0], gy - gn * n[1], gx - gn * n[2]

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
def _diffuse_tensor(
    u: torch.Tensor,
    n: torch.Tensor,
    *,
    steps: int,
    lam: float,
    tan_power: float,
    norm_power: float,
    coherence_aniso: float,
) -> torch.Tensor:
    if steps <= 0 or lam <= 0.0:
        return u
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
    return u.clamp(0.0, 1.0)


@torch.no_grad()
def _ridge_tgr_tensor(
    u: torch.Tensor,
    n: torch.Tensor,
    *,
    steps: int,
    seed_h: float,
    ridge_power: float,
    tan_sin_thresh: float,
    blend: float,
) -> torch.Tensor:
    """Bit-exact Z2-invariant Normal-Ridge-Seeded Tangent-Plane Geodesic Reconstruction."""
    if steps <= 0 or blend <= 0.0:
        return u
    d, h, w = u.shape
    u_pad = F.pad(u[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    n_pad = F.pad(n[None], (1, 1, 1, 1, 1, 1), mode="replicate")[0]

    # 1. Symmetric +/-n normal-ridge dominance in [0, 1]: 1 on true ink sheet, <1 on bleed skirts.
    u_n_max = torch.zeros_like(u)
    cos2_min = 1.0 - float(tan_sin_thresh) * float(tan_sin_thresh)
    nb_weights: list[tuple[slice, slice, slice, torch.Tensor]] = []
    for dz, dy, dx, uz, uy, ux, _ in _NEIGHBORS_26:
        sz, sy, sx = slice(1 + dz, 1 + dz + d), slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w)
        dot_n = uz * n[0] + uy * n[1] + ux * n[2]
        dot_n2 = dot_n * dot_n
        u_nb = u_pad[sz, sy, sx]
        u_n_max = torch.maximum(u_n_max, torch.where(dot_n2 >= 0.49, u_nb, torch.zeros_like(u_nb)))

        in_plane = ((1.0 - dot_n2).clamp_min(0.0) >= cos2_min).to(torch.float32)
        n_nb = n_pad[:, sz, sy, sx]
        n_dot = (n[0] * n_nb[0] + n[1] * n_nb[1] + n[2] * n_nb[2]).abs().clamp(0.0, 1.0)
        w_ij = (in_plane * (n_dot * n_dot)).to(torch.float16)
        nb_weights.append((sz, sy, sx, w_ij))
    del u_pad, n_pad

    ridge = (u / u_n_max.clamp_min(1e-4)).clamp(0.0, 1.0).pow(float(ridge_power))
    del u_n_max

    # 2. Grayscale geodesic dilation strictly inside the local 2D sheet tangent plane.
    m = torch.minimum(u, (u - float(seed_h)).clamp_min(0.0) * ridge)
    del ridge
    for _ in range(steps):
        m_pad = F.pad(m[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        m_next = m.clone()
        for sz, sy, sx, w_ij_h in nb_weights:
            m_next = torch.maximum(m_next, m_pad[sz, sy, sx] * w_ij_h.to(torch.float32))
        m = torch.minimum(u, m_next)
    del nb_weights

    b = float(np.clip(blend, 0.0, 1.0))
    return ((1.0 - b) * u + b * m).clamp(0.0, 1.0)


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
    """Apply STAD-3D Sheet-Tangent Anisotropic Coherence Diffusion to a 3D ink volume."""
    if steps <= 0 or lam <= 0.0:
        return np.ascontiguousarray(probs, dtype=np.float32)
    dev = torch.device(device)
    n = _resolve_normals(ct, normals, dev)
    u = torch.from_numpy(np.ascontiguousarray(probs, dtype=np.float32)).to(dev).clamp(0.0, 1.0)
    out = _diffuse_tensor(
        u, n, steps=steps, lam=lam, tan_power=tan_power, norm_power=norm_power, coherence_aniso=coherence_aniso
    )
    return out.cpu().numpy().astype(np.float32)


@torch.no_grad()
def stad3d_ridge_tgr(
    probs: np.ndarray,
    ct: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    steps: int = 10,
    seed_h: float = 0.08,
    ridge_power: float = 2.0,
    tan_sin_thresh: float = 0.35,
    blend: float = 0.25,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Apply Normal-Ridge-Seeded Tangent-Plane Geodesic Reconstruction to a 3D ink volume.

    Reconstructs connected strokes along the local 2D papyrus sheet plane seeded exclusively
    from normal-axis ridges (`u >= u_n_max`), suppressing isolated noise and cross-wrap bleed.
    Strictly bit-exact Z2-invariant under arbitrary +/-n normal sign flips.
    """
    if steps <= 0 or blend <= 0.0:
        return np.ascontiguousarray(probs, dtype=np.float32)
    dev = torch.device(device)
    n = _resolve_normals(ct, normals, dev)
    u = torch.from_numpy(np.ascontiguousarray(probs, dtype=np.float32)).to(dev).clamp(0.0, 1.0)
    out = _ridge_tgr_tensor(
        u, n, steps=steps, seed_h=seed_h, ridge_power=ridge_power, tan_sin_thresh=tan_sin_thresh, blend=blend
    )
    return out.cpu().numpy().astype(np.float32)


@torch.no_grad()
def stad3d_refine(
    probs: np.ndarray,
    ct: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    diffuse_steps: int = 4,
    diffuse_lam: float = 0.40,
    tgr_steps: int = 10,
    seed_h: float = 0.08,
    ridge_power: float = 2.0,
    tan_sin_thresh: float = 0.35,
    tgr_blend: float = 0.25,
    tan_power: float = 4.0,
    norm_power: float = 4.0,
    coherence_aniso: float = 0.85,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """One-call STAD-3D v0.2 refinement: pure-CT normals + STAD diffusion + Normal-Ridge TGR."""
    if (diffuse_steps <= 0 or diffuse_lam <= 0.0) and (tgr_steps <= 0 or tgr_blend <= 0.0):
        return np.ascontiguousarray(probs, dtype=np.float32)
    dev = torch.device(device)
    n = _resolve_normals(ct, normals, dev)
    u = torch.from_numpy(np.ascontiguousarray(probs, dtype=np.float32)).to(dev).clamp(0.0, 1.0)
    u = _diffuse_tensor(
        u, n, steps=diffuse_steps, lam=diffuse_lam, tan_power=tan_power, norm_power=norm_power, coherence_aniso=coherence_aniso
    )
    u = _ridge_tgr_tensor(
        u, n, steps=tgr_steps, seed_h=seed_h, ridge_power=ridge_power, tan_sin_thresh=tan_sin_thresh, blend=tgr_blend
    )
    return u.cpu().numpy().astype(np.float32)


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, tile - overlap)
    starts = list(range(0, max(1, length - tile + 1), stride))
    if starts[-1] + tile < length:
        starts.append(length - tile)
    return starts


def _hann_1d(n: int) -> np.ndarray:
    if n <= 2:
        return np.ones(n, dtype=np.float32)
    return np.maximum(np.hanning(n).astype(np.float32), 1e-3)


def stad3d_sharpen_tiled(
    probs: np.ndarray,
    ct: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    *,
    mode: str = "refine",
    tile_size: int = 128,
    overlap: int = 32,
    diffuse_steps: int = 6,
    diffuse_lam: float = 0.40,
    tgr_steps: int = 10,
    seed_h: float = 0.08,
    ridge_power: float = 2.0,
    tan_sin_thresh: float = 0.35,
    tgr_blend: float = 0.25,
    tan_power: float = 4.0,
    norm_power: float = 4.0,
    coherence_aniso: float = 0.85,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Apply STAD-3D sharpening in single-pass or 3D Hann-blended overlapping tiles for large volumes."""
    if probs.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) probabilities, got shape {probs.shape}")
    if ct is not None and ct.shape != probs.shape:
        raise ValueError(f"CT shape {ct.shape} does not match probs shape {probs.shape}")
    if normals is not None and normals.shape != (3, *probs.shape):
        raise ValueError(f"Normals shape {normals.shape} does not match (3, {probs.shape})")
    if ct is None and normals is None:
        raise ValueError("Provide either `normals` (3, D, H, W) or `ct` (D, H, W).")
    if mode not in ("refine", "ridge-tgr", "diffuse"):
        raise ValueError(f"Unsupported mode {mode!r} (expected 'refine', 'ridge-tgr', or 'diffuse')")

    def _run_patch(p_sub: np.ndarray, ct_sub: np.ndarray | None, n_sub: np.ndarray | None) -> np.ndarray:
        if mode == "ridge-tgr":
            return stad3d_ridge_tgr(
                p_sub,
                ct=ct_sub,
                normals=n_sub,
                steps=tgr_steps,
                seed_h=seed_h,
                ridge_power=ridge_power,
                tan_sin_thresh=tan_sin_thresh,
                blend=tgr_blend,
                device=device,
            )
        if mode == "diffuse":
            return stad3d_diffuse(
                p_sub,
                ct=ct_sub,
                normals=n_sub,
                steps=diffuse_steps,
                lam=diffuse_lam,
                tan_power=tan_power,
                norm_power=norm_power,
                coherence_aniso=coherence_aniso,
                device=device,
            )
        return stad3d_refine(
            p_sub,
            ct=ct_sub,
            normals=n_sub,
            diffuse_steps=diffuse_steps,
            diffuse_lam=diffuse_lam,
            tgr_steps=tgr_steps,
            seed_h=seed_h,
            ridge_power=ridge_power,
            tan_sin_thresh=tan_sin_thresh,
            tgr_blend=tgr_blend,
            tan_power=tan_power,
            norm_power=norm_power,
            coherence_aniso=coherence_aniso,
            device=device,
        )

    d, h, w = probs.shape
    ts = int(tile_size)
    ov = max(0, min(int(overlap), ts - 1)) if ts > 0 else 0
    if ts <= 0 or (d <= ts and h <= ts and w <= ts):
        return _run_patch(probs, ct, normals)

    zs = _tile_starts(d, ts, ov)
    ys = _tile_starts(h, ts, ov)
    xs = _tile_starts(w, ts, ov)

    acc = np.zeros((d, h, w), dtype=np.float32)
    wsum = np.zeros((d, h, w), dtype=np.float32)

    for z0 in zs:
        z1 = min(d, z0 + ts)
        wz = _hann_1d(z1 - z0)[:, None, None]
        for y0 in ys:
            y1 = min(h, y0 + ts)
            wy = _hann_1d(y1 - y0)[None, :, None]
            for x0 in xs:
                x1 = min(w, x0 + ts)
                wx = _hann_1d(x1 - x0)[None, None, :]
                win = wz * wy * wx
                p_sub = probs[z0:z1, y0:y1, x0:x1]
                ct_sub = ct[z0:z1, y0:y1, x0:x1] if ct is not None else None
                n_sub = normals[:, z0:z1, y0:y1, x0:x1] if normals is not None else None
                out_sub = _run_patch(p_sub, ct_sub, n_sub)
                acc[z0:z1, y0:y1, x0:x1] += out_sub * win
                wsum[z0:z1, y0:y1, x0:x1] += win

    return np.clip(acc / np.maximum(wsum, 1e-6), 0.0, 1.0).astype(np.float32)
