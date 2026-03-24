import open3d as o3d
import numpy as np

def horizontal_cpu_clustering(points_np, eps, min_points):
    print("Bypassing choked GPU. Running Open3D CPU DBSCAN clustering...")
    
    # Flatten Z to 0 for the "horizontal cut-off"
    flat_points = points_np.copy()
    flat_points[:, 2] = 0.0 
    
    pcd_flat = o3d.geometry.PointCloud()
    pcd_flat.points = o3d.utility.Vector3dVector(flat_points)
    
    # Run standard Open3D CPU DBSCAN
    # Because you downsampled, this will be very fast!
    labels = np.array(pcd_flat.cluster_dbscan(eps=eps, min_points=min_points, print_progress=True))
    
    max_label = labels.max()
    print(f"CPU Clustering found {max_label + 1} distinct objects.")
    
    return labels