# Name: Yusuf Çavuş
# Student ID: 150230013

import numpy as np
import open3d as o3d
import os
import glob
from scipy.spatial import KDTree
from common import load_point_cloud, save_point_cloud, compute_pca

def compute_curvature(points, k=30):
    num_points = len(points)
    k = min(k, num_points - 1)
    curvatures = np.zeros(num_points)
    
    tree = KDTree(points)
    
    for i in range(num_points):
        distances, indices = tree.query(points[i], k=k)
        neighbors = points[indices]
        
        _, eigenvalues, _ = compute_pca(neighbors)
        
        sum_lambdas = np.sum(eigenvalues)
        if sum_lambdas > 1e-10:
            sigma = eigenvalues[-1] / sum_lambdas
        else:
            sigma = 0.0
            
        curvatures[i] = sigma
            
    return curvatures

def map_curvature_to_colors(curvatures):
    min_c = np.min(curvatures)
    max_c = np.max(curvatures)
    
    if max_c > min_c:
        normalized_c = (curvatures - min_c) / (max_c - min_c)
    else:
        normalized_c = np.zeros_like(curvatures)
        
    colors = np.zeros((len(curvatures), 3))
    
    for i, val in enumerate(normalized_c):
        if val < 0.5:
            t = val * 2.0
            colors[i] = [0, t, 1 - t]
        else:
            t = (val - 0.5) * 2.0
            colors[i] = [t, 1 - t, 0]
            
    return colors

def main():
    print("--- Task 3: Curvature Values ---")
    
    os.makedirs("output", exist_ok=True)
    file_path = "data/pca/bunny.pcd"
    
    if not os.path.exists(file_path):
        all_pcd = sorted(glob.glob("data/pca/*.pcd"))
        candidates = [f for f in all_pcd if not any(s in os.path.basename(f).lower() for s in ["box", "scene", "table"])]
        if not candidates:
            print("Error: Could not find surface point cloud in data/pca/")
            return
        file_path = candidates[0]
        
    print(f"Processing {file_path}...")
    points, pcd = load_point_cloud(file_path)
    
    curvatures = compute_curvature(points, k=30)
    
    colors = map_curvature_to_colors(curvatures)
    pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(colors, dtype=np.float64))
    
    print("Visualizing Curvature. Close the window to exit.")
    o3d.visualization.draw_geometries([pcd], window_name="Curvature")
    
    save_point_cloud("output/curvature_bunny.pcd", points, colors)
    print("Saved result to output/curvature_bunny.pcd\n")

if __name__ == "__main__":
    main()
