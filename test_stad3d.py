"""Unit and CLI tests for standalone STAD-3D v0.4 (Diffusion + Normal-Ridge TGR + OME-Zarr/TIFF/NPY CLI)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

import stad3d
from stad3d import (
    estimate_sheet_normals,
    stad3d_diffuse,
    stad3d_refine,
    stad3d_ridge_tgr,
    stad3d_sharpen_tiled,
)
from stad3d_cli import load_volume_3d, main, save_zarr_v2_volume

REPO_ROOT = Path(__file__).resolve().parent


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
    probs[8, 16, 4:14] = 0.85
    probs[8, 16, 14:22] = 0.30
    probs[9, 16, 4:14] = 0.35
    probs[8, 4, 4] = 0.20

    normals = np.zeros((3, d, h, w), dtype=np.float32)
    normals[0] = 1.0

    out = stad3d_ridge_tgr(probs, normals=normals, steps=10, seed_h=0.08, ridge_power=2.0, blend=0.50)

    assert float(out[8, 16, 18]) == pytest.approx(0.30, abs=1e-4)
    assert float(out[9, 16, 8]) < 0.22
    assert float(out[8, 4, 4]) < 0.17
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


def test_sharpen_tiled_matches_full_volume_without_seams() -> None:
    """3D Hann-blended tiling closely reproduces full-volume refinement on larger volumes."""
    d, h, w = 40, 44, 48
    zz, yy, xx = np.meshgrid(np.arange(d), np.arange(h), np.arange(w), indexing="ij")
    ct = np.cos((2.0 * np.pi / 8.0) * zz).astype(np.float32)
    probs = np.zeros((d, h, w), dtype=np.float32)
    probs[20, 12:32, 10:38] = 0.85
    probs[21, 12:32, 10:38] = 0.30

    full = stad3d_sharpen_tiled(probs, ct=ct, mode="refine", tile_size=0, diffuse_steps=3, tgr_steps=6)
    tiled = stad3d_sharpen_tiled(
        probs, ct=ct, mode="refine", tile_size=28, overlap=12, diffuse_steps=3, tgr_steps=6
    )
    assert tiled.shape == probs.shape
    # Interior matches tightly with zero border artifacts
    interior_diff = float(np.abs(full[8:-8, 8:-8, 8:-8] - tiled[8:-8, 8:-8, 8:-8]).max())
    assert interior_diff < 0.05

    out_tgr = stad3d_sharpen_tiled(probs, ct=ct, mode="ridge-tgr", tile_size=28, overlap=10, tgr_steps=6)
    assert float(out_tgr[21, 20, 20]) < float(probs[21, 20, 20])

    with pytest.raises(ValueError, match="Unsupported mode"):
        stad3d_sharpen_tiled(probs, ct=ct, mode="bogus")


def _synthetic_sheet_volume(shape: tuple[int, int, int] = (24, 32, 32)) -> tuple[np.ndarray, np.ndarray]:
    d, h, w = shape
    zz = np.arange(d, dtype=np.float32)[:, None, None]
    ct = (128.0 + 40.0 * np.cos((2.0 * np.pi / 8.0) * zz)).astype(np.float32)
    ct = np.broadcast_to(ct, shape).copy()
    probs = np.full(shape, 0.02, dtype=np.float32)
    z0 = d // 2
    probs[z0, 8:24, 6:26] = 0.90
    probs[z0 + 1, 8:24, 6:26] = 0.35
    return ct, probs


def test_cli_sharpen_npy_and_tiff_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ct, probs = _synthetic_sheet_volume((24, 32, 32))

    # 1. NPY float32 round-trip via `stad3d sharpen`
    pred_npy = tmp_path / "pred.npy"
    ct_npy = tmp_path / "ct.npy"
    out_npy = tmp_path / "out.npy"
    np.save(pred_npy, probs)
    np.save(ct_npy, ct)

    rc = main(
        [
            "--json",
            "sharpen",
            "--pred",
            str(pred_npy),
            "--ct",
            str(ct_npy),
            "--out",
            str(out_npy),
            "--diffuse-steps",
            "2",
            "--tgr-steps",
            "6",
            "--threads",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["command"] == "sharpen"
    assert payload["version"] == stad3d.__version__
    assert payload["shape"] == [24, 32, 32]
    assert out_npy.is_file()
    out_arr = np.load(out_npy)
    assert out_arr.dtype == np.float32
    assert float(out_arr[13, 16, 16]) < float(probs[13, 16, 16])

    # 2. Multi-page 3D TIFF uint8 round-trip (auto-preserves uint8) via alias `refine`
    pred_tif = tmp_path / "pred_u8.tif"
    ct_tif = tmp_path / "ct_u8.tif"
    out_tif = tmp_path / "out_u8.tif"
    tifffile.imwrite(str(pred_tif), np.rint(probs * 255.0).astype(np.uint8))
    tifffile.imwrite(str(ct_tif), np.clip(ct, 0, 255).astype(np.uint8))

    rc_tif = main(
        [
            "--json",
            "refine",
            "--pred",
            str(pred_tif),
            "--ct",
            str(ct_tif),
            "--out",
            str(out_tif),
            "--mode",
            "ridge-tgr",
            "--tgr-steps",
            "6",
            "--threads",
            "2",
        ]
    )
    assert rc_tif == 0
    payload_tif = json.loads(capsys.readouterr().out)
    assert payload_tif["out_dtype"] == "uint8"
    loaded_tif = tifffile.imread(str(out_tif))
    assert loaded_tif.shape == (24, 32, 32)
    assert loaded_tif.dtype == np.uint8


def test_cli_sharpen_ome_zarr_v2_and_crop(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ct, probs = _synthetic_sheet_volume((32, 40, 40))

    pred_zarr = tmp_path / "pred.zarr"
    ct_zarr = tmp_path / "ct.zarr"
    out_zarr = tmp_path / "sharpened.zarr"
    save_zarr_v2_volume(np.rint(probs * 255.0).astype(np.uint8), pred_zarr, chunks=(16, 20, 20), ome_group=True)
    save_zarr_v2_volume(np.clip(ct, 0, 255).astype(np.uint8), ct_zarr, chunks=(16, 20, 20), ome_group=True)

    rc = main(
        [
            "--json",
            "sharpen",
            "--pred",
            str(pred_zarr),
            "--ct",
            str(ct_zarr),
            "--out",
            str(out_zarr),
            "--crop-zyx",
            "16,20,20",
            "--crop-size",
            "20,24,24",
            "--diffuse-steps",
            "2",
            "--tgr-steps",
            "6",
            "--zarr-chunks",
            "16,16,16",
            "--voxel-um",
            "8.64",
            "--threads",
            "2",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["input_format"] == "zarr_v2"
    assert payload["shape"] == [20, 24, 24]
    assert (out_zarr / ".zgroup").is_file()
    assert (out_zarr / "0" / ".zarray").is_file()
    zattrs = json.loads((out_zarr / ".zattrs").read_text(encoding="utf-8"))
    ct = zattrs["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert ct == [{"type": "scale", "scale": [8.64, 8.64, 8.64]}]
    vc3d_meta = json.loads((out_zarr / "meta.json").read_text(encoding="utf-8"))
    assert vc3d_meta["voxelsize"] == pytest.approx(8.64)
    assert vc3d_meta["slices"] == 20

    arr_back, info_back = load_volume_3d(out_zarr)
    assert arr_back.shape == (20, 24, 24)
    assert arr_back.dtype == np.uint8
    assert info_back["is_ome_group"] is True


def test_release_hygiene_version_assets_and_zero_leak() -> None:
    assert stad3d.__version__ == "0.4.0"
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.4.0"' in pyproject

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    referenced = re.findall(r"!\[[^\]]*\]\((assets/[^)]+\.png)\)", readme)
    assert "assets/stad3d_real_scrolls_before_after.png" in referenced
    assert "assets/stad3d_xz_bleed_suppression.png" in referenced
    for rel in referenced:
        p = REPO_ROOT / rel
        assert p.is_file(), f"Missing README asset: {rel}"
        with Image.open(p) as im:
            assert im.mode == "RGB"
            assert im.size[0] >= 500 and im.size[1] >= 300

    # Zero-leak guard (skip virtualenvs/caches; no embargo tokens, non-MIT mentions, or private paths)
    skip_dirs = {".git", ".venv", "venv", ".pytest_cache", ".ruff_cache", "__pycache__"}
    forbidden = [
        re.compile(r"\bGF\s*" + "v12" + r"\b", re.IGNORECASE),
        re.compile(r"\bBU(?:" + "1[89][0-9]|2[0-9][0-9]" + r")\b", re.IGNORECASE),
        re.compile(r"\bWave-?(?:" + "28|29|3[0-9]|4[0-9]" + r")\b", re.IGNORECASE),
        re.compile(r"\bIR-" + "Poisson" + r"\b", re.IGNORECASE),
        re.compile("02" + "57"),
        re.compile(r"\b" + "S" + "06" + r"\b"),
        re.compile("Foli" + "ation" + r"\s+" + "Reader", re.IGNORECASE),
        re.compile("SG-" + "VMC|vmc_" + "demix", re.IGNORECASE),
        re.compile("Umb" + "Frame|Cal" + "Logit|Atlas" + "TopoNet", re.IGNORECASE),
        re.compile("mineral_" + "crust|FLP\\s*" + "v[1-9]|reader[-_ ]" + "v5|mg" + "255", re.IGNORECASE),
        re.compile("CC-BY-" + "NC|Co-Authored-" + "By:", re.IGNORECASE),
        re.compile(r"/(?:Users|home)/[^/\s]+/"),
    ]
    for p in sorted(REPO_ROOT.rglob("*")):
        rel_parts = p.relative_to(REPO_ROOT).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        if p.is_file() and p.suffix in (".py", ".md", ".toml", ".yml"):
            text = p.read_text(encoding="utf-8")
            for pat in forbidden:
                m = pat.search(text)
                assert m is None, f"Forbidden token {m.group(0)!r} in {p.name}"
