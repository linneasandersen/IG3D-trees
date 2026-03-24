import open3d as o3d
import numpy as np
import os

def load_ply_with_echoes(file_path):
    print(f"Loading {file_path}...")
    pcd_tensor = o3d.t.io.read_point_cloud(file_path)

    print("Available attributes:", pcd_tensor.point.items)
    
    # Verify num_echo exists
    if 'num_echo' not in pcd_tensor.point:
        raise ValueError("Error: 'num_echo' attribute not found in the PLY file.")
        
    return pcd_tensor

def save_extracted_trees(points_np, echoes_np, output_path):
    print(f"Saving {len(points_np)} tree points to {output_path}...")
    
    # Rebuild a Tensor point cloud from the NumPy arrays
    pcd = o3d.t.geometry.PointCloud()
    pcd.point['positions'] = o3d.core.Tensor(points_np, dtype=o3d.core.Dtype.Float32)
    pcd.point['num_echo'] = o3d.core.Tensor(echoes_np.reshape(-1, 1), dtype=o3d.core.Dtype.UInt8)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    o3d.t.io.write_point_cloud(output_path, pcd)
    print("Save complete!")
    

def save_clustered_cloud(points_np, echoes_np, labels_np, output_path):
    print(f"Saving clustered point cloud to {output_path}...")
    
    # Build a new Tensor point cloud
    pcd = o3d.t.geometry.PointCloud()
    pcd.point['positions'] = o3d.core.Tensor(points_np, dtype=o3d.core.Dtype.Float32)
    pcd.point['num_echo'] = o3d.core.Tensor(echoes_np.reshape(-1, 1), dtype=o3d.core.Dtype.UInt8)
    
    # Add the cluster_id as a custom attribute!
    pcd.point['cluster_id'] = o3d.core.Tensor(labels_np.reshape(-1, 1), dtype=o3d.core.Dtype.Int32)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    o3d.t.io.write_point_cloud(output_path, pcd)
    print("Intermediate clustered cloud saved successfully!")