"""Unit tests for standalone STAD-3D."""

from __future__ import annotations

import numpy as np
import pytest

from stad3d import estimate_sheet_normals, stad3d_diffuse


def test_reduced_cross_sheet_bleed_and_stroke_bridging() -> None:
    """Sheet-tangent-weighted diffusion reduces bleed across z while bridging a 1-voxel stroke gap."""
    d, h, w = 16, 32, 32
    probs = np.zeros((d, h, w), dtype=np.float32)
    # Ink stroke along x on sheet z=8 with a 1-voxel break at x=16
    probs[8, 15:18, 6:16] = 0.9
    probs[8, 15:18, 17:26] = 0.9

    # Uniform sheet normal along z: n = (1, 0, 0)
    normals = np.zeros((3, d, h, w), dtype=np.float32)
    normals[0] = 1.0

    out = stad3d_diffuse(probs, normals=normals, steps=4, lam=0.40)

    # Cross-wrap suppression: minimal leakage at z=7/9 (1 vox) and near-zero at z=5/11 (adjacent wrap)
    assert float(out[7].max()) < 0.08
    assert float(out[9].max()) < 0.08
    assert float(out[5].max()) < 1e-3
    assert float(out[11].max()) < 1e-3
    # Gap at (z=8, y=16, x=16) is strongly bridged (>5x adjacent-slice leakage)
    assert float(out[8, 16, 16]) > 0.30
    assert float(out[8, 16, 16]) > 5.0 * float(out[7].max())


def test_exact_normal_sign_flip_invariance() -> None:
    """Random per-voxel sign flips n -> -n must produce identical STAD-3D output."""
    rng = np.random.default_rng(42)
    d, h, w = 16, 20, 24
    probs = rng.uniform(0.0, 1.0, size=(d, h, w)).astype(np.float32)
    normals = rng.normal(size=(3, d, h, w)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=0, keepdims=True) + 1e-8

    signs = rng.choice([-1.0, 1.0], size=(1, d, h, w)).astype(np.float32)
    out_pos = stad3d_diffuse(probs, normals=normals, steps=3, lam=0.40)
    out_flip = stad3d_diffuse(probs, normals=normals * signs, steps=3, lam=0.40)

    np.testing.assert_allclose(out_pos, out_flip, atol=1e-5, rtol=1e-5)


def test_pure_ct_structure_tensor_recovers_tilted_sheet_normal() -> None:
    """Pure-CT 3D structure tensor accurately recovers tilted layered papyrus normals."""
    d, h, w = 48, 48, 48
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    n_true = np.array([0.6, -0.5, 0.6245], dtype=np.float32)
    n_true /= np.linalg.norm(n_true)

    phase = (2.0 * np.pi / 8.0) * (n_true[0] * zz + n_true[1] * yy + n_true[2] * xx)
    ct = np.cos(phase).astype(np.float32)

    n_est = estimate_sheet_normals(ct, sigma_deriv=1.0, sigma_integ=2.5, downsample=2)
    # Check interior away from borders
    interior = n_est[:, 10:-10, 10:-10, 10:-10]
    cos_sim = np.abs(
        interior[0] * n_true[0] + interior[1] * n_true[1] + interior[2] * n_true[2]
    )
    assert float(cos_sim.mean()) > 0.99


def test_isolated_blank_noise_suppression_and_bounds() -> None:
    """Isolated false-positive spike on a blank sheet is strongly damped and bounded in [0, 1]."""
    d, h, w = 16, 24, 24
    probs = np.zeros((d, h, w), dtype=np.float32)
    probs[8, 12, 12] = 0.95
    normals = np.zeros((3, d, h, w), dtype=np.float32)
    normals[0] = 1.0

    out = stad3d_diffuse(probs, normals=normals, steps=4, lam=0.40)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
    assert float(out[8, 12, 12]) < 0.30


def test_ct_only_mode_and_edge_cases() -> None:
    """ct-only mode runs cleanly on non-cubic volumes; steps=0 is identity; missing both raises."""
    rng = np.random.default_rng(7)
    ct = rng.normal(size=(16, 20, 24)).astype(np.float32)
    probs = rng.uniform(0.0, 1.0, size=(16, 20, 24)).astype(np.float32)

    out = stad3d_diffuse(probs, ct=ct, steps=2, lam=0.40)
    assert out.shape == probs.shape
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    out_noop = stad3d_diffuse(probs, steps=0)
    np.testing.assert_array_equal(out_noop, probs)

    with pytest.raises(ValueError, match="Provide either"):
        stad3d_diffuse(probs, steps=2)
