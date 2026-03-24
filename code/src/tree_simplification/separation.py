import numpy as np
from scipy.spatial.distance import cdist

def separate_connected_crowns(points_np, labels_np, min_tree_distance=3.0):
    """
    Finds multiple peaks within a single cluster and splits the cluster 
    if connected tree crowns are detected.
    """
    print("Scanning for connected tree crowns (super-clusters)...")
    
    new_labels = np.copy(labels_np)
    current_max_label = np.max(new_labels)
    unique_trees = np.unique(labels_np)
    
    split_count = 0
    
    for cluster_id in unique_trees:
        mask = labels_np == cluster_id
        cluster_points = points_np[mask]
        
        # 1. Sort points by Height (Z) descending to find peaks
        sorted_indices = np.argsort(cluster_points[:, 2])[::-1]
        sorted_points = cluster_points[sorted_indices]
        
        peaks = []
        cluster_z_min = np.min(cluster_points[:, 2])
        cluster_z_max = np.max(cluster_points[:, 2])
        height_threshold = cluster_z_min + 0.6 * (cluster_z_max - cluster_z_min) # Peak must be in top 40% of tree
        
        # 2. Find local maxima (peaks) that are far apart
        for pt in sorted_points:
            # Ignore low-hanging branches as potential peaks
            if pt[2] < height_threshold: 
                continue
                
            xy_pt = pt[:2]
            
            if not peaks:
                peaks.append(pt)
            else:
                # Check horizontal distance to all existing peaks
                xy_peaks = np.array(peaks)[:, :2]
                distances = np.linalg.norm(xy_peaks - xy_pt, axis=1)
                
                # If this high point is far enough from other tops, it's a new tree!
                if np.min(distances) > min_tree_distance:
                    peaks.append(pt)
                    
        # 3. If multiple peaks were found, slice the points!
        if len(peaks) > 1:
            split_count += (len(peaks) - 1)
            
            # Get the XY coordinates of our peaks
            xy_peaks = np.array(peaks)[:, :2]
            xy_cluster = cluster_points[:, :2]
            
            # Calculate distance from every point to every peak
            dist_matrix = cdist(xy_cluster, xy_peaks)
            
            # Assign each point to the closest peak
            closest_peak_indices = np.argmin(dist_matrix, axis=1)
            
            # Reassign labels
            new_cluster_labels = np.zeros(len(cluster_points))
            for i in range(len(peaks)):
                if i == 0:
                    new_cluster_labels[closest_peak_indices == i] = cluster_id # Keep original ID
                else:
                    current_max_label += 1
                    new_cluster_labels[closest_peak_indices == i] = current_max_label
                    
            new_labels[mask] = new_cluster_labels

    print(f"Separation complete! Split {split_count} overlapping crowns.")
    return new_labels