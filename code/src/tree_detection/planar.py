import open3d as o3d
import numpy as np

def remove_planar_surfaces(pcd_tensor, distance_threshold, downsample = True):
    print("Running planar segmentation (Ground/Building removal)...")
    
    pcd_legacy = pcd_tensor.to_legacy()
    
    # RANSAC to find the dominant plane
    _, inliers = pcd_legacy.segment_plane(distance_threshold=distance_threshold,
                                          ransac_n=3,
                                          num_iterations=2000)
    
    # Get the outliers (trees, cars, noise)
    all_indices = np.arange(len(pcd_legacy.points))
    outliers = np.setdiff1d(all_indices, inliers)
    
    # Slice the original Tensor to protect the num_echo data
    outlier_tensor_indices = o3d.core.Tensor(outliers, dtype=o3d.core.Dtype.Int64)
    non_planar_tensor = pcd_tensor.select_by_index(outlier_tensor_indices)

    if downsample:
        print(f"Points before downsampling: {len(non_planar_tensor.point['positions'])}")
        
        voxel_size = 0.1 # 10 centimeters
        non_planar_tensor = non_planar_tensor.voxel_down_sample(voxel_size=voxel_size)
        
        print(f"Points after downsampling: {len(non_planar_tensor.point['positions'])}")

    # Extract to pure NumPy arrays to prep for the GPU transfer
    points = non_planar_tensor.point['positions'].numpy()
    echoes = non_planar_tensor.point['num_echo'].numpy().flatten()
    
    print(f"Removed planes. {len(points)} messy points remain.")
    return points, echoes