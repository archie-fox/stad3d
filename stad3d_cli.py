"""Command-line interface for STAD-3D v0.4 (`stad3d sharpen`).

Supports 3D OME-Zarr v2 (`.zarr` plain arrays and multiscale groups), multi-page
3D TIFF (`.tif`/`.tiff`), `.npy`, and `.npz` inputs/outputs with optional
`--crop-zyx` windowing and automatic 3D Hann-blended tiled streaming.

License: MIT
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from stad3d import __version__, stad3d_sharpen_tiled


def _resolve_zarr_array_dir(store_path: Path, level: str = "0") -> Path:
    if (store_path / ".zarray").is_file():
        return store_path
    level_dir = store_path / str(level)
    if (level_dir / ".zarray").is_file():
        return level_dir
    raise FileNotFoundError(
        f"No Zarr v2 .zarray metadata found in {store_path} or {level_dir}"
    )


def _build_compressor(cfg: dict[str, Any] | None):
    if not cfg:
        return None
    import numcodecs

    return numcodecs.get_codec(cfg)


def load_zarr_v2_volume(
    store_path: str | Path,
    *,
    level: str = "0",
    crop_zyx: tuple[int, int, int] | None = None,
    crop_size: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a 3D Zarr v2 / OME-Zarr v2 volume (or bounded crop) using pure Python + numcodecs."""
    arr_dir = _resolve_zarr_array_dir(Path(store_path), level=level)
    meta = json.loads((arr_dir / ".zarray").read_text(encoding="utf-8"))
    shape = tuple(int(s) for s in meta["shape"])
    if len(shape) != 3:
        raise ValueError(f"Expected 3D Zarr array, got shape {shape}")
    chunks = tuple(int(c) for c in meta["chunks"])
    dtype = np.dtype(meta["dtype"])
    order = str(meta.get("order", "C"))
    sep = str(meta.get("dimension_separator", "."))
    fill_val = meta.get("fill_value", 0)
    fill_val = 0 if fill_val is None else fill_val
    codec = _build_compressor(meta.get("compressor"))

    if crop_zyx is not None:
        if crop_size is None:
            crop_size = (128, 128, 128)
        starts = []
        stops = []
        for idx in range(3):
            half = int(crop_size[idx]) // 2
            s0 = max(0, min(shape[idx] - int(crop_size[idx]), int(crop_zyx[idx]) - half))
            s0 = max(0, s0)
            s1 = min(shape[idx], s0 + int(crop_size[idx]))
            starts.append(s0)
            stops.append(s1)
        z0, y0, x0 = starts
        z1, y1, x1 = stops
    else:
        z0, y0, x0 = 0, 0, 0
        z1, y1, x1 = shape

    out = np.full((z1 - z0, y1 - y0, x1 - x0), fill_val, dtype=dtype)
    cz, cy, cx = chunks
    for iz in range(z0 // cz, math.ceil(z1 / cz)):
        for iy in range(y0 // cy, math.ceil(y1 / cy)):
            for ix in range(x0 // cx, math.ceil(x1 / cx)):
                key = sep.join((str(iz), str(iy), str(ix)))
                chunk_path = arr_dir / key
                if not chunk_path.is_file():
                    continue
                raw = chunk_path.read_bytes()
                if codec is not None:
                    raw = codec.decode(raw)
                chunk_arr = np.frombuffer(raw, dtype=dtype).reshape(chunks, order=order)

                gz0, gz1 = iz * cz, (iz + 1) * cz
                gy0, gy1 = iy * cy, (iy + 1) * cy
                gx0, gx1 = ix * cx, (ix + 1) * cx

                iz0, iz1 = max(z0, gz0), min(z1, gz1)
                iy0, iy1 = max(y0, gy0), min(y1, gy1)
                ix0, ix1 = max(x0, gx0), min(x1, gx1)

                out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = chunk_arr[
                    iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0
                ]

    info = {
        "format": "zarr_v2",
        "full_shape": list(shape),
        "crop_bounds_zyx": [[z0, z1], [y0, y1], [x0, x1]],
        "chunks": list(chunks),
        "dtype": str(dtype),
        "level": level if arr_dir != Path(store_path) else None,
        "is_ome_group": arr_dir != Path(store_path),
    }
    return out, info


def save_zarr_v2_volume(
    arr: np.ndarray,
    out_path: str | Path,
    *,
    chunks: tuple[int, int, int] = (64, 64, 64),
    ome_group: bool = False,
    dimension_separator: str = "/",
    voxel_um: float | None = None,
) -> Path:
    """Write a 3D array as a valid Zarr v2 (or OME-Zarr v2 `0/` multiscale group) store."""
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array for Zarr output, got shape {arr.shape}")
    out_root = Path(out_path)
    out_root.mkdir(parents=True, exist_ok=True)

    if ome_group:
        scale_val = float(voxel_um) if (voxel_um is not None and float(voxel_um) > 0.0) else 1.0
        (out_root / ".zgroup").write_text(json.dumps({"zarr_format": 2}, indent=2) + "\n", encoding="utf-8")
        (out_root / ".zattrs").write_text(
            json.dumps(
                {
                    "multiscales": [
                        {
                            "version": "0.4",
                            "name": out_root.stem,
                            "axes": [
                                {"name": "z", "type": "space"},
                                {"name": "y", "type": "space"},
                                {"name": "x", "type": "space"},
                            ],
                            "datasets": [
                                {
                                    "path": "0",
                                    "coordinateTransformations": [
                                        {"type": "scale", "scale": [scale_val, scale_val, scale_val]}
                                    ],
                                }
                            ],
                        }
                    ]
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if voxel_um is not None and float(voxel_um) > 0.0:
            (out_root / "meta.json").write_text(
                json.dumps(
                    {
                        "name": out_root.stem,
                        "type": "vol",
                        "width": int(arr.shape[2]),
                        "height": int(arr.shape[1]),
                        "slices": int(arr.shape[0]),
                        "voxelsize": float(voxel_um),
                        "format": "zarr",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        arr_dir = out_root / "0"
        arr_dir.mkdir(parents=True, exist_ok=True)
    else:
        arr_dir = out_root

    cz, cy, cx = (min(int(c), int(s)) for c, s in zip(chunks, arr.shape))
    arr_c = np.ascontiguousarray(arr)
    compressor_cfg: dict[str, Any] | None = None
    codec = None
    try:
        import numcodecs

        codec = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.BITSHUFFLE)
        compressor_cfg = codec.get_config()
    except Exception:
        try:
            import numcodecs

            codec = numcodecs.GZip(level=4)
            compressor_cfg = codec.get_config()
        except Exception:
            codec = None
            compressor_cfg = None

    zarray = {
        "chunks": [cz, cy, cx],
        "compressor": compressor_cfg,
        "dimension_separator": dimension_separator,
        "dtype": arr_c.dtype.str,
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": [int(s) for s in arr_c.shape],
        "zarr_format": 2,
    }
    (arr_dir / ".zarray").write_text(json.dumps(zarray, indent=2) + "\n", encoding="utf-8")

    d, h, w = arr_c.shape
    for iz in range(math.ceil(d / cz)):
        for iy in range(math.ceil(h / cy)):
            for ix in range(math.ceil(w / cx)):
                buf = np.zeros((cz, cy, cx), dtype=arr_c.dtype)
                z0, z1 = iz * cz, min(d, (iz + 1) * cz)
                y0, y1 = iy * cy, min(h, (iy + 1) * cy)
                x0, x1 = ix * cx, min(w, (ix + 1) * cx)
                buf[: z1 - z0, : y1 - y0, : x1 - x0] = arr_c[z0:z1, y0:y1, x0:x1]
                payload = buf.tobytes(order="C")
                if codec is not None:
                    payload = codec.encode(payload)
                chunk_p = arr_dir / dimension_separator.join((str(iz), str(iy), str(ix)))
                chunk_p.parent.mkdir(parents=True, exist_ok=True)
                chunk_p.write_bytes(payload)
    return out_root


def load_volume_3d(
    path: str | Path,
    *,
    key: str | None = None,
    zarr_level: str = "0",
    crop_zyx: tuple[int, int, int] | None = None,
    crop_size: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load a 3D volume from `.zarr` (OME-Zarr v2 / Zarr v2), multi-page `.tif`/`.tiff`, `.npy`, or `.npz`."""
    p = Path(path)
    if p.is_dir() and ((p / ".zarray").is_file() or (p / str(zarr_level) / ".zarray").is_file()):
        return load_zarr_v2_volume(p, level=zarr_level, crop_zyx=crop_zyx, crop_size=crop_size)

    suf = p.suffix.lower()
    if suf == ".npy":
        arr = np.load(p, allow_pickle=False)
        fmt = "npy"
    elif suf == ".npz":
        with np.load(p, allow_pickle=False) as data:
            if key is not None:
                arr = data[key]
            else:
                preferred = ("prob", "probs", "volume", "pred", "ct_zyx", "ct", "ct_canonical")
                chosen = next((k for k in preferred if k in data.files), data.files[0])
                arr = data[chosen]
        fmt = "npz"
    elif suf in (".tif", ".tiff"):
        try:
            import tifffile

            arr = np.asarray(tifffile.imread(str(p)))
        except ImportError:
            from PIL import Image, ImageSequence

            with Image.open(p) as im:
                arr = np.stack([np.asarray(f) for f in ImageSequence.Iterator(im)], axis=0)
        fmt = "tiff"
    else:
        raise ValueError(f"Unsupported 3D volume format: {p} (expected .zarr, .tif/.tiff, .npy, or .npz)")

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D (D, H, W) volume in {p}, got shape {arr.shape}")

    full_shape = list(arr.shape)
    if crop_zyx is not None:
        csize = crop_size or (128, 128, 128)
        slices = []
        bounds = []
        for idx in range(3):
            s0 = max(0, min(arr.shape[idx] - int(csize[idx]), int(crop_zyx[idx]) - int(csize[idx]) // 2))
            s0 = max(0, s0)
            s1 = min(arr.shape[idx], s0 + int(csize[idx]))
            slices.append(slice(s0, s1))
            bounds.append([s0, s1])
        arr = np.ascontiguousarray(arr[slices[0], slices[1], slices[2]])
    else:
        bounds = [[0, int(arr.shape[0])], [0, int(arr.shape[1])], [0, int(arr.shape[2])]]

    return arr, {
        "format": fmt,
        "full_shape": full_shape,
        "crop_bounds_zyx": bounds,
        "dtype": str(arr.dtype),
        "is_ome_group": False,
    }


def save_volume_3d(
    prob: np.ndarray,
    out_path: str | Path,
    *,
    out_dtype: str = "float32",
    ome_group: bool = False,
    zarr_chunks: tuple[int, int, int] = (64, 64, 64),
    voxel_um: float | None = None,
) -> Path:
    """Save a refined 3D probability volume to `.zarr`, multi-page `.tif`/`.tiff`, `.npy`, or `.npz`."""
    p_clip = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0)
    if out_dtype == "uint8":
        out_arr: np.ndarray = np.rint(p_clip * 255.0).astype(np.uint8)
    elif out_dtype == "uint16":
        out_arr = np.rint(p_clip * 65535.0).astype(np.uint16)
    elif out_dtype == "float32":
        out_arr = p_clip.astype(np.float32)
    else:
        raise ValueError(f"Unsupported out_dtype {out_dtype!r} (expected float32, uint8, or uint16)")

    out_p = Path(out_path)
    suf = out_p.suffix.lower()
    if suf == ".zarr":
        return save_zarr_v2_volume(out_arr, out_p, chunks=zarr_chunks, ome_group=ome_group, voxel_um=voxel_um)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    if suf == ".npy":
        np.save(out_p, out_arr)
    elif suf == ".npz":
        np.savez_compressed(out_p, prob=out_arr)
    elif suf in (".tif", ".tiff"):
        import tifffile

        tifffile.imwrite(str(out_p), out_arr, compression="zlib")
    else:
        raise ValueError(f"Unsupported output path {out_p} (expected .zarr, .tif/.tiff, .npy, or .npz)")
    return out_p


def _to_unit_probabilities(arr: np.ndarray, *, from_logits: bool = False) -> tuple[np.ndarray, str]:
    orig_dtype = str(arr.dtype)
    if from_logits:
        x = np.clip(arr.astype(np.float32), -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-x))).astype(np.float32), "float32"
    if arr.dtype == np.uint8:
        return (arr.astype(np.float32) / 255.0), "uint8"
    if arr.dtype == np.uint16:
        return (arr.astype(np.float32) / 65535.0), "uint16"
    return np.clip(arr.astype(np.float32), 0.0, 1.0), ("float32" if orig_dtype != "uint8" else "uint8")


def _parse_int3(raw: str | None, flag_name: str) -> tuple[int, int, int] | None:
    if raw is None:
        return None
    parts = [s.strip() for s in raw.split(",") if s.strip()]
    if len(parts) == 1:
        v = int(parts[0])
        return (v, v, v)
    if len(parts) != 3:
        raise ValueError(f"{flag_name} expects 3 comma-separated ints (Z,Y,X), got {raw!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _cmd_sharpen(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    if args.threads and args.threads > 0:
        torch.set_num_threads(int(args.threads))

    crop_zyx = _parse_int3(args.crop_zyx, "--crop-zyx")
    crop_size = _parse_int3(args.crop_size, "--crop-size") if args.crop_size else (128, 128, 128)
    zarr_chunks = _parse_int3(args.zarr_chunks, "--zarr-chunks") or (64, 64, 64)

    pred_raw, pred_info = load_volume_3d(
        args.pred,
        key=args.pred_key,
        zarr_level=args.zarr_level,
        crop_zyx=crop_zyx,
        crop_size=crop_size,
    )
    probs, inferred_out_dtype = _to_unit_probabilities(pred_raw, from_logits=args.from_logits)

    ct_arr: np.ndarray | None = None
    if args.ct:
        ct_arr, _ = load_volume_3d(
            args.ct,
            key=args.ct_key,
            zarr_level=args.zarr_level,
            crop_zyx=crop_zyx,
            crop_size=crop_size,
        )

    normals_arr: np.ndarray | None = None
    if args.normals:
        normals_arr = np.load(args.normals, allow_pickle=False).astype(np.float32)

    if ct_arr is None and normals_arr is None:
        raise ValueError("Provide either --ct <volume> or --normals <normals.npy>.")

    refined = stad3d_sharpen_tiled(
        probs,
        ct=ct_arr,
        normals=normals_arr,
        mode=args.mode,
        tile_size=args.tile_size,
        overlap=args.overlap,
        diffuse_steps=args.diffuse_steps,
        diffuse_lam=args.diffuse_lam,
        tgr_steps=args.tgr_steps,
        seed_h=args.seed_h,
        ridge_power=args.ridge_power,
        tan_sin_thresh=args.tan_sin_thresh,
        tgr_blend=args.tgr_blend,
        device=args.device,
    )

    out_dtype = inferred_out_dtype if args.out_dtype == "auto" else args.out_dtype
    ome_group = bool(args.ome_zarr or pred_info.get("is_ome_group", False))
    out_p = save_volume_3d(
        refined,
        args.out,
        out_dtype=out_dtype,
        ome_group=ome_group,
        zarr_chunks=zarr_chunks,
        voxel_um=args.voxel_um,
    )

    elapsed_s = round(time.perf_counter() - t0, 3)
    report: dict[str, Any] = {
        "command": "sharpen",
        "version": __version__,
        "mode": args.mode,
        "pred": str(args.pred),
        "ct": str(args.ct) if args.ct else None,
        "out": str(out_p),
        "shape": list(refined.shape),
        "input_format": pred_info["format"],
        "out_dtype": out_dtype,
        "tile_size": int(args.tile_size),
        "overlap": int(args.overlap),
        "diffuse_steps": int(args.diffuse_steps),
        "tgr_steps": int(args.tgr_steps),
        "raw_mean": round(float(probs.mean()), 5),
        "raw_p995": round(float(np.percentile(probs, 99.5)), 5),
        "refined_mean": round(float(refined.mean()), 5),
        "refined_p995": round(float(np.percentile(refined, 99.5)), 5),
        "elapsed_s": elapsed_s,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[stad3d v{__version__}] sharpened {tuple(refined.shape)} ({args.mode}) -> {out_p} "
            f"in {elapsed_s:.2f}s (p995 {report['raw_p995']:.3f} -> {report['refined_p995']:.3f})"
        )
    return 0


def _add_sharpen_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pred", required=True, help="3D ink prediction volume (.zarr, .tif/.tiff, .npy, .npz).")
    p.add_argument("--ct", default=None, help="Matching 3D CT volume (.zarr, .tif/.tiff, .npy, .npz).")
    p.add_argument("--normals", default=None, help="Optional precomputed (3, D, H, W) sheet normals .npy.")
    p.add_argument("--out", required=True, help="Output sharpened 3D volume (.zarr, .tif/.tiff, .npy, .npz).")
    p.add_argument(
        "--mode",
        choices=("refine", "ridge-tgr", "diffuse"),
        default="refine",
        help="Operator mode: refine (STAD + Normal-Ridge TGR, default), ridge-tgr (ultra-fast CPU), or diffuse.",
    )
    p.add_argument("--diffuse-steps", type=int, default=6, help="STAD diffusion steps (default: 6).")
    p.add_argument("--diffuse-lam", type=float, default=0.40, help="STAD diffusion step weight (default: 0.40).")
    p.add_argument("--tgr-steps", type=int, default=10, help="Normal-Ridge TGR dilation steps (default: 10).")
    p.add_argument("--seed-h", type=float, default=0.08, help="Geodesic h-dome seed subtraction (default: 0.08).")
    p.add_argument("--ridge-power", type=float, default=2.0, help="Normal-ridge sharpness exponent (default: 2.0).")
    p.add_argument("--tan-sin-thresh", type=float, default=0.35, help="Tangent-plane |d.n| threshold (default: 0.35).")
    p.add_argument("--tgr-blend", type=float, default=0.25, help="Blend weight for Normal-Ridge TGR (default: 0.25).")
    p.add_argument("--tile-size", type=int, default=128, help="3D Hann tile size for large volumes (0=full volume, default: 128).")
    p.add_argument("--overlap", type=int, default=32, help="3D tile overlap in voxels (default: 32).")
    p.add_argument("--pred-key", default=None, help="Array key when reading --pred .npz.")
    p.add_argument("--ct-key", default=None, help="Array key when reading --ct .npz.")
    p.add_argument("--zarr-level", default="0", help="OME-Zarr multiscale resolution level (default: 0).")
    p.add_argument("--crop-zyx", default=None, help="Optional Z,Y,X crop center for large Zarr/TIFF/NPY volumes.")
    p.add_argument("--crop-size", default="128,128,128", help="Crop D,H,W shape for --crop-zyx (default: 128,128,128).")
    p.add_argument("--zarr-chunks", default="64,64,64", help="Output Zarr chunk size D,H,W (default: 64,64,64).")
    p.add_argument("--ome-zarr", action="store_true", help="Write Zarr output as an OME-Zarr v2 `0/` multiscale group.")
    p.add_argument("--voxel-um", type=float, default=None, help="Optional isotropic voxel pitch in microns for OME-NGFF scale & VC3D meta.json.")
    p.add_argument("--from-logits", action="store_true", help="Apply sigmoid to raw logit input predictions.")
    p.add_argument(
        "--out-dtype",
        choices=("auto", "float32", "uint8", "uint16"),
        default="auto",
        help="Output dtype (default: auto preserves uint8/uint16 input or writes float32).",
    )
    p.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu", help="Compute device (default: cpu).")
    p.add_argument("--threads", type=int, default=2, help="PyTorch CPU thread count (default: 2).")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stad3d",
        description="Zero-weight, Z2-exact 3D sheet-tangent ink sharpening and cross-wrap bleed suppression.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--json", action="store_true", help="Print JSON summary to stdout.")
    sub = parser.add_subparsers(dest="command", required=True)

    ps = sub.add_parser(
        "sharpen",
        aliases=["refine"],
        help="Sharpen a 3D ink prediction volume (.zarr, .tif/.tiff, .npy, .npz) using pure-CT STAD-3D + Ridge-TGR.",
    )
    _add_sharpen_args(ps)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command in ("sharpen", "refine"):
        return _cmd_sharpen(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
