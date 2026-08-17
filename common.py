# Name: Yusuf Çavuş
# Student ID: 150230013

import numpy as np
import open3d as o3d
from scipy.spatial import KDTree
from svd import custom_svd

def load_point_cloud(path):
    pcd = o3d.io.read_point_cloud(path)
    points = np.asarray(pcd.points)
    return points, pcd

def save_point_cloud(path, points, colors=None):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors, dtype=np.float64))
    o3d.io.write_point_cloud(path, pcd)

def compute_pca(points):
    centroid = np.mean(points, axis=0)
    centered = points - centroid
    cov = np.dot(centered.T, centered)
    U, S, Vt = custom_svd(cov)
    eigenvalues = S ** 2
    eigenvectors = Vt.T
    return centroid, eigenvalues, eigenvectors
