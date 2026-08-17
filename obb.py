# Name: Yusuf Çavuş
# Student ID: 150230013

import numpy as np
import open3d as o3d
import os
import glob
from common import load_point_cloud, save_point_cloud, compute_pca

def compute_obb(points):
    centroid, eigenvalues, eigenvectors = compute_pca(points)
    R = eigenvectors
    
    centered_points = points - centroid
    projected_points = np.dot(centered_points, R)
    
    min_extents = np.min(projected_points, axis=0)
    max_extents = np.max(projected_points, axis=0)
    
    obb_center_projected = (max_extents + min_extents) / 2.0
    obb_center = np.dot(obb_center_projected, R.T) + centroid
    
    extents = max_extents - min_extents
    
    return obb_center, R, extents

def get_obb_box_points(center, R, extents):
    h = extents / 2.0
    
    # box corners
    corners_local = np.array([
        [-h[0], -h[1], -h[2]],
        [ h[0], -h[1], -h[2]],
        [-h[0],  h[1], -h[2]],
        [ h[0],  h[1], -h[2]],
        [-h[0], -h[1],  h[2]],
        [ h[0], -h[1],  h[2]],
        [-h[0],  h[1],  h[2]],
        [ h[0],  h[1],  h[2]]
    ])
    
    corners_global = np.dot(corners_local, R.T) + center
    
    lines = [
        [0, 1], [1, 3], [3, 2], [2, 0], # Bottom face
        [4, 5], [5, 7], [7, 6], [6, 4], # Top face
        [0, 4], [1, 5], [2, 6], [3, 7]  # Vertical edges
    ]
    
    box_points = []
    for line in lines:
        p1 = corners_global[line[0]]
        p2 = corners_global[line[1]]
        for t in np.linspace(0, 1, 100):
            box_points.append(p1 + t * (p2 - p1))
            
    return np.array(box_points)

def main():
    print("--- Task 1: Oriented Bounding Boxes (OBB) ---")
    
    os.makedirs("output", exist_ok=True)
    box_files = glob.glob("data/pca/box_*.pcd")
    if not box_files:
        all_pcd = glob.glob("data/pca/*.pcd")
        box_files = [f for f in all_pcd if not any(s in os.path.basename(f).lower() for s in ["scene", "table", "bunny"])]
    box_files.sort()
    
    if not box_files:
        print("Error: Could not find box point cloud files in data/pca/")
        return
    
    obb_colors = [
        [1.0, 0.0, 0.0],
        [0.0, 0.8, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.8, 0.0],
        [0.8, 0.0, 0.8],
        [0.0, 0.8, 0.8],
        [1.0, 0.5, 0.0],
        [0.5, 0.0, 0.0],
    ]
    
    for idx, file_path in enumerate(box_files):
        print(f"Processing {file_path}...")
        
        points, pcd = load_point_cloud(file_path)
        
        if len(points) == 0:
            continue
            
        center, R, extents = compute_obb(points)
        box_points_array = get_obb_box_points(center, R, extents)
        
        color = obb_colors[idx % len(obb_colors)]
        
        box_pcd = o3d.geometry.PointCloud()
        box_pcd.points = o3d.utility.Vector3dVector(np.ascontiguousarray(box_points_array, dtype=np.float64))
        box_pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (len(box_points_array), 1)))
        
        if not pcd.has_colors():
            pcd.colors = o3d.utility.Vector3dVector(np.tile([0.5, 0.5, 0.5], (len(points), 1)))
        
        merged_pcd = pcd + box_pcd
        
        print(f"Visualizing Box {idx+1}. Close the window to process the next box.")
        o3d.visualization.draw_geometries([pcd, box_pcd], window_name=f"OBB - {os.path.basename(file_path)}")
        
        out_path = f"output/obb_{os.path.basename(file_path)}"
        o3d.io.write_point_cloud(out_path, merged_pcd)
        print(f"Saved result to {out_path}\n")

if __name__ == "__main__":
    main()
