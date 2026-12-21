"""Unit tests for standalone STAD-3D v0.2 (Diffusion + Normal-Ridge TGR)."""

from __future__ import annotations

import numpy as np
import pytest

from stad3d import estimate_sheet_normals, stad3d_diffuse, stad3d_refine, stad3d_ridge_tgr


def test_reduced_cross_sheet_bleed_and_stroke_bridging() -> None:
    """Sheet-tangent diffusion reduces bleed across z while bridging a 1-voxel stroke gap."""
    d, h, w = 16, 32, 32
    probs = np.zeros((d, h, w), dtype=np.float32)
    probs[8, 15:18, 6:16] = 0.9
    probs[8, 15:18, 17:26] = 0.9

    normals = np.zeros((3, d, h, w), dtype=np.float32)
    normals[0] = 1.0

    out = stad3d_diffuse(probs, normals=normals, steps=4, lam=0.40)

    assert float(out[7].max()) < 0.08
    assert float(out[9].max()) < 0.08
    assert float(out[5].max()) < 1e-3
    assert float(out[11].max()) < 1e-3
    assert float(out[8, 16, 16]) > 0.30
    assert float(out[8, 16, 16]) > 5.0 * float(out[7].max())


def test_exact_normal_sign_flip_invariance() -> None:
    """Random per-voxel sign flips n -> -n produce identical STAD-3D, TGR, and refine outputs."""
    rng = np.random.default_rng(42)
    d, h, w = 16, 20, 24
    probs = rng.uniform(0.0, 1.0, size=(d, h, w)).astype(np.float32)
    normals = rng.normal(size=(3, d, h, w)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=0, keepdims=True) + 1e-8

    signs = rng.choice([-1.0, 1.0], size=(1, d, h, w)).astype(np.float32)
    out_d_pos = stad3d_diffuse(probs, normals=normals, steps=3, lam=0.40)
    out_d_flip = stad3d_diffuse(probs, normals=normals * signs, steps=3, lam=0.40)
    np.testing.assert_allclose(out_d_pos, out_d_flip, atol=1e-5, rtol=1e-5)

    # Normal-Ridge TGR is bit-exact Z2=0.00e+00 under arbitrary per-voxel sign flips
    out_t_pos = stad3d_ridge_tgr(probs, normals=normals, steps=6, seed_h=0.08, blend=0.25)
    out_t_flip = stad3d_ridge_tgr(probs, normals=normals * signs, steps=6, seed_h=0.08, blend=0.25)
    assert float(np.max(np.abs(out_t_pos - out_t_flip))) == 0.0

    # Global sign flip on full refine pipeline is Z2-invariant
    out_r_pos = stad3d_refine(probs, normals=normals, diffuse_steps=2, tgr_steps=6)
    out_r_neg = stad3d_refine(probs, normals=-normals, diffuse_steps=2, tgr_steps=6)
    np.testing.assert_allclose(out_r_pos, out_r_neg, atol=1e-5, rtol=1e-5)


def test_ridge_tgr_suppresses_bleed_skirt_and_isolated_speckle() -> None:
    """Normal-Ridge TGR preserves connected in-sheet stroke while suppressing normal bleed and isolated blobs."""
    d, h, w = 16, 32, 32
    probs = np.zeros((d, h, w), dtype=np.float32)
    # True ink stroke on sheet z=8 with bright core (0.85) and connected faint tail (0.30)
    probs[8, 16, 4:14] = 0.85
    probs[8, 16, 14:22] = 0.30
    # Cross-wrap bleed skirt at z=9 directly above bright stroke (0.35 < 0.85 -> non-ridge)
    probs[9, 16, 4:14] = 0.35
    # Isolated blank speckle on sheet z=8 far from stroke (0.20)
    probs[8, 4, 4] = 0.20

    normals = np.zeros((3, d, h, w), dtype=np.float32)
    normals[0] = 1.0

    out = stad3d_ridge_tgr(probs, normals=normals, steps=10, seed_h=0.08, ridge_power=2.0, blend=0.50)

    # Connected faint ink tail (0.30) is preserved via tangent geodesic propagation from bright core
    assert float(out[8, 16, 18]) == pytest.approx(0.30, abs=1e-4)
    # Bleed skirt at z=9 is suppressed relative to its raw value 0.35 (ridge = (0.35/0.85)^2 = 0.17)
    assert float(out[9, 16, 8]) < 0.22
    # Isolated speckle at (8, 4, 4) is damped below raw 0.20
    assert float(out[8, 4, 4]) < 0.17
    # Strictly sub-identity (cannot hallucinate probability where raw probs == 0)
    assert float(out[probs == 0.0].max()) == 0.0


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


def test_pure_ct_structure_tensor_recovers_tilted_sheet_normal() -> None:
    """Pure-CT 3D structure tensor accurately recovers tilted layered papyrus normals."""
    d, h, w = 48, 48, 48
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    n_true = np.array([0.6, -0.5, 0.6245], dtype=np.float32)
    n_true /= np.linalg.norm(n_true)

    phase = (2.0 * np.pi / 8.0) * (n_true[0] * zz + n_true[1] * yy + n_true[2] * xx)
    ct = np.cos(phase).astype(np.float32)

    n_est = estimate_sheet_normals(ct, sigma_deriv=1.0, sigma_integ=2.5, downsample=2)
    interior = n_est[:, 10:-10, 10:-10, 10:-10]
    cos_sim = np.abs(interior[0] * n_true[0] + interior[1] * n_true[1] + interior[2] * n_true[2])
    assert float(cos_sim.mean()) > 0.99


def test_ct_only_mode_and_edge_cases() -> None:
    """ct-only mode runs cleanly on non-cubic volumes; steps=0 is identity; missing both raises."""
    rng = np.random.default_rng(7)
    ct = rng.normal(size=(16, 20, 24)).astype(np.float32)
    probs = rng.uniform(0.0, 1.0, size=(16, 20, 24)).astype(np.float32)

    out = stad3d_refine(probs, ct=ct, diffuse_steps=2, tgr_steps=4)
    assert out.shape == probs.shape
    assert out.dtype == np.float32
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    np.testing.assert_array_equal(stad3d_diffuse(probs, steps=0), probs)
    np.testing.assert_array_equal(stad3d_ridge_tgr(probs, steps=0), probs)
    np.testing.assert_array_equal(stad3d_refine(probs, diffuse_steps=0, tgr_steps=0), probs)

    with pytest.raises(ValueError, match="Provide either"):
        stad3d_refine(probs, diffuse_steps=2, tgr_steps=4)
