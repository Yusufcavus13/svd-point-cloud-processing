# Applications of SVD in Point Cloud Processing

A from-scratch implementation of **Singular Value Decomposition (SVD)** and its application to several 3D point cloud processing tasks. Built as the term project for **BLG202E – Numerical Methods in Computer Engineering** at Istanbul Technical University.

No library SVD or eigendecomposition routines are used — the decomposition is implemented from the ground up using two classical numerical methods and validated against NumPy at machine precision.

## Overview

SVD factorizes a matrix as `X = U S Vᵀ` and is one of the most fundamental tools in numerical linear algebra. This project implements it from scratch and uses it to extract geometric structure (orientation, curvature, alignment) from raw `(x, y, z)` point clouds via local Principal Component Analysis (PCA).

## SVD Implementation

Two eigenvalue decomposition approaches were implemented on `M = AᵀA` to recover the right singular vectors and singular values:

- **Power Iteration with Hotelling's Deflation** — extracts eigenpairs one at a time; simple but accumulates error across deflation steps (reconstruction error ≈ `9.4e-6`).
- **QR Algorithm** — Gram–Schmidt QR decomposition driving QR iteration; finds all eigenvalues simultaneously and is far more stable (reconstruction error ≈ `3.1e-15`, essentially machine precision).

Both were validated against `numpy.linalg.svd`; the QR method is used as the default for all downstream tasks.

## Applications

| Task | Description |
|------|-------------|
| **Oriented Bounding Boxes (OBB)** | PCA on the covariance matrix yields principal axes; points are projected onto this frame for a tight, rotation-aware box (vs. a naive axis-aligned box). |
| **Surface Normals** | PCA over each point's 30 nearest neighbors (KDTree); the least-variance eigenvector is the normal, sign-corrected to point outward. |
| **Curvature** | Estimated per point as `λ₃ / (λ₁ + λ₂ + λ₃)` from the local PCA eigenvalues; highlights edges and sharp bends. |
| **ICP Alignment** | Iterative Closest Point registration using the Kabsch algorithm (SVD of the cross-covariance) to solve for the optimal rigid transform. Converges in ~28 iterations on the test scans. |

## Tech Stack

- **Python**, **NumPy** — core numerical implementation
- **Open3D** — point cloud I/O and visualization
- **SciPy** (`KDTree`) — nearest-neighbor queries

## Project Structure

```
.
├── svd.py              # From-scratch SVD (Power Iteration + QR) + NumPy validation
├── common.py           # Point cloud I/O and PCA helpers
├── obb.py              # Task 1 — Oriented Bounding Boxes
├── surface-normals.py  # Task 2 — Surface normal estimation
├── curvature.py        # Task 3 — Curvature estimation
├── icp.py              # Task 4 — ICP registration (Kabsch step)
├── report.pdf          # Full write-up with derivations and results
└── output/             # Generated point clouds (.pcd) and result renders (.png)
```

## Usage

```bash
pip install numpy scipy open3d
```

Place input point clouds under `data/pca/` (surfaces and boxes) and `data/icp/` (two scans to align), then run any task:

```bash
python svd.py              # Compare both SVD methods against NumPy
python obb.py              # Oriented bounding boxes
python surface-normals.py  # Surface normals
python curvature.py        # Curvature
python icp.py              # ICP alignment
```

Each script opens an Open3D viewer and writes its result to `output/`.

## Results

Rendered outputs are in `output/` — OBB fits, direction-coded surface normals, a blue-to-red curvature map on the Stanford bunny, and before/after ICP alignment of two bunny scans. See [`report.pdf`](report.pdf) for the full analysis.

## References

1. J. Shlens, *A Tutorial on Principal Component Analysis*, arXiv:1404.1100, 2014.
2. P. Besl and N. D. McKay, *A Method for Registration of 3-D Shapes*, IEEE TPAMI, 1992.

---

*Yusuf Çavuş — Istanbul Technical University*
