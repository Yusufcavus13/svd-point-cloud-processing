# Name: Yusuf Çavuş
# Student ID: 150230013

import numpy as np
import open3d as o3d
import os
import glob
from scipy.spatial import KDTree
from common import load_point_cloud, save_point_cloud, compute_pca

def estimate_normals(points, k=30):
    num_points = len(points)
    k = min(k, num_points - 1)
    normals = np.zeros_like(points)
    
    tree = KDTree(points)
    global_centroid = np.mean(points, axis=0)
    
    for i in range(num_points):
        distances, indices = tree.query(points[i], k=k)
        neighbors = points[indices]
        
        _, eigenvalues, eigenvectors = compute_pca(neighbors)
        
        # smallest eigenvalue direction is the surface normal
        normal = eigenvectors[:, -1]
        
        direction_vector = points[i] - global_centroid
        if np.dot(normal, direction_vector) < 0:
            normal = -normal
            
        norm = np.linalg.norm(normal)
        if norm > 1e-10:
            normals[i] = normal / norm
            
    return normals

def get_normal_line_points(points, normals, scale=0.015, subsample_step=15):
    sub_points = points[::subsample_step]
    sub_normals = normals[::subsample_step]
    
    endpoints = sub_points + sub_normals * scale
    
    colors = (sub_normals + 1.0) / 2.0
    
    sampled_points = []
    sampled_colors = []
    
    for i in range(len(sub_points)):
        p1 = sub_points[i]
        p2 = endpoints[i]
        color = colors[i]
        
        for t in np.linspace(0, 1, 10):
            sampled_points.append(p1 + t * (p2 - p1))
            sampled_colors.append(color)
            
    return np.array(sampled_points), np.array(sampled_colors)

def main():
    print("--- Task 2: Surface Normals ---")
    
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
    
    normals = estimate_normals(points, k=30)
    pcd.normals = o3d.utility.Vector3dVector(normals)
    
    point_colors = (normals + 1.0) / 2.0
    pcd.colors = o3d.utility.Vector3dVector(point_colors)
    
    bbox_size = np.max(points, axis=0) - np.min(points, axis=0)
    scale = np.max(bbox_size) * 0.08
    step = max(1, len(points) // 500)
    
    sampled_points, sampled_colors = get_normal_line_points(points, normals, scale=scale, subsample_step=step)
    
    lines_pcd = o3d.geometry.PointCloud()
    lines_pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(sampled_points, dtype=np.float64))
    lines_pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(sampled_colors, dtype=np.float64))
    
    merged_pcd = pcd + lines_pcd
    
    print("Visualizing Surface Normals. Close the window to exit.")
    o3d.visualization.draw_geometries([pcd, lines_pcd], window_name="Surface Normals")
    
    print("Saving result...")
    save_point_cloud("output/surface_normals_bunny.pcd", np.asarray(merged_pcd.points), np.asarray(merged_pcd.colors))
    print("Saved result to output/surface_normals_bunny.pcd\n")

if __name__ == "__main__":
    main()
