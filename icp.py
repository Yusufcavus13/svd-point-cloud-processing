# Name: Yusuf Çavuş
# Student ID: 150230013

import numpy as np
import open3d as o3d
import os
import glob
from scipy.spatial import KDTree
from svd import custom_svd
from common import load_point_cloud, save_point_cloud

def kabsch_algorithm(P, Q):
    centroid_P = np.mean(P, axis=0)
    centroid_Q = np.mean(Q, axis=0)
    
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q
    
    H = np.dot(P_centered.T, Q_centered)
    
    U, S, Vt = custom_svd(H)
    
    R = np.dot(Vt.T, U.T)
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = np.dot(Vt.T, U.T)
        
    t = centroid_Q - np.dot(centroid_P, R.T)
    
    return R, t

def apply_transformation(P, R, t):
    return np.dot(P, R.T) + t

def icp(source_points, target_points, max_iterations=50, tolerance=1e-5):
    P = np.copy(source_points)
    Q = np.copy(target_points)
    
    target_tree = KDTree(Q)
    
    prev_error = float('inf')
    
    for i in range(max_iterations):
        distances, indices = target_tree.query(P)
        
        Q_matched = Q[indices]
        
        R, t = kabsch_algorithm(P, Q_matched)
        
        P = apply_transformation(P, R, t)
        
        distances_new, _ = target_tree.query(P)
        error = np.mean(distances_new)
        print(f"Iteration {i+1}: Alignment Error = {error:.6f}")
        
        if abs(prev_error - error) < tolerance:
            print("Converged!")
            break
            
        prev_error = error
        
    return P

def main():
    print("--- Task 4: Aligning Two Point Clouds (ICP) ---")
    
    os.makedirs("output", exist_ok=True)
    target_path = "data/icp/bun000_target.pcd"
    source_path = "data/icp/bun045_initial_align.pcd"
    
    if not os.path.exists(target_path) or not os.path.exists(source_path):
        icp_files = sorted(glob.glob("data/icp/*.pcd"))
        if len(icp_files) < 2:
            print("Error: Need at least 2 point cloud files in data/icp/")
            return
        target_path = None
        source_path = None
        for f in icp_files:
            name = os.path.basename(f).lower()
            if "target" in name:
                target_path = f
            elif "initial" in name or "source" in name or "align" in name:
                source_path = f
        if target_path is None:
            target_path = icp_files[0]
        if source_path is None:
            source_path = icp_files[1]
        
    print(f"Loading Target: {target_path}")
    print(f"Loading Source: {source_path}")
    
    target_pts, target_pcd = load_point_cloud(target_path)
    source_pts, source_pcd = load_point_cloud(source_path)
    
    target_colors = np.tile([0.0, 0.651, 0.929], (len(target_pts), 1))
    target_pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(target_colors, dtype=np.float64))
    
    source_colors = np.tile([1.0, 0.706, 0.0], (len(source_pts), 1))
    source_pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(source_colors, dtype=np.float64))
    
    print("\nVisualizing Initial Alignment. Close the window to start ICP.")
    o3d.visualization.draw_geometries([target_pcd, source_pcd], window_name="Initial Alignment")
    
    # Run ICP
    print("\nRunning ICP...")
    aligned_points = icp(source_pts, target_pts, max_iterations=50)
    
    aligned_pcd = o3d.geometry.PointCloud()
    aligned_pcd.points = o3d.utility.Vector3dVector(aligned_points)
    
    aligned_colors = np.tile([1.0, 0.706, 0.0], (len(aligned_points), 1))
    aligned_pcd.colors = o3d.utility.Vector3dVector(np.ascontiguousarray(aligned_colors, dtype=np.float64))
    
    print("\nVisualizing Aligned Result. Close the window to exit.")
    o3d.visualization.draw_geometries([target_pcd, aligned_pcd], window_name="Aligned Point Clouds")
    
    # Save result
    all_pts = np.vstack([target_pts, aligned_points])
    all_cols = np.vstack([target_colors, aligned_colors])
    save_point_cloud("output/icp_aligned_bunny.pcd", all_pts, all_cols)
    print("Saved merged result to output/icp_aligned_bunny.pcd\n")

if __name__ == "__main__":
    main()
