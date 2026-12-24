# Changelog

## v0.4.0

- Emit OME-NGFF v0.4 `coordinateTransformations` scale transforms on OME-Zarr v2 outputs and optional VC3D `meta.json` via `--voxel-um`.
- Skip virtualenvs and caches during release hygiene tests so `uv run pytest` passes cleanly in CI.
- Expand release hygiene checks and update docs to v0.4.0.

## v0.3.0

- Add `stad3d sharpen` / `stad3d refine` CLI for OME-Zarr v2, multi-page 3D TIFF, `.npy`, and `.npz` with `--crop-zyx` windowing.
- Add seam-free 3D Hann-blended tiled streaming (`stad3d_sharpen_tiled`).
- Add real multi-scroll recto and cross-wrap bleed suppression galleries and public benchmark table.

## v0.2.0

- Add bit-exact `Z2`-invariant Normal-Ridge-Seeded Tangent Geodesic Reconstruction (`stad3d_ridge_tgr`) and `stad3d_refine`.
