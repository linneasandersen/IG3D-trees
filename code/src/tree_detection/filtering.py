import cupy as cp
import cudf

def extract_trees_gpu(points_np, echoes_np, labels_gpu, config):
    print("Running GPU geometric and porosity filters...")
    
    # Build the GPU DataFrame directly in VRAM
    df = cudf.DataFrame({
        'x': points_np[:, 0],
        'y': points_np[:, 1],
        'z': points_np[:, 2],
        'num_echo': echoes_np,
        'cluster_id': labels_gpu
    })
    
    # 1. Drop Noise
    df = df[df['cluster_id'] != -1]
    
    # 2. Calculate relative Z (height from bottom of the cluster)
    z_min = df.groupby('cluster_id')['z'].transform('min')
    df['relative_z'] = df['z'] - z_min
    
    # 3. Mark points in the height interval and multi-echo points
    df['in_interval'] = (df['relative_z'] >= config.HEIGHT_LOW) & (df['relative_z'] <= config.HEIGHT_HIGH)
    df['is_multi_echo'] = df['num_echo'] > 1
    
    # 4. Group by cluster and calculate features entirely on the GPU
    features = df.groupby('cluster_id').agg({
        'z': ['count', 'std'],
        'in_interval': 'sum',
        'is_multi_echo': 'sum'
    })
    
    # Flatten cuDF MultiIndex columns
    features.columns = ['total_points', 'roughness', 'interval_points', 'multi_echo_count']
    features = features.reset_index()
    
    # 5. Calculate Ratios
    features['density_ratio'] = features['interval_points'] / features['total_points']
    features['echo_ratio'] = features['multi_echo_count'] / features['total_points']
    
    # 6. Apply the Vosselman Paper Thresholds
    tree_mask = (
        (features['roughness'] > config.MIN_ROUGHNESS) &
        (features['density_ratio'] < config.MAX_DENSITY_RATIO) &
        (features['echo_ratio'] > config.MIN_ECHO_RATIO)
    )
    
    # Extract the winning IDs
    valid_tree_ids = features[tree_mask]['cluster_id']
    print(f"Filter passed {len(valid_tree_ids)} objects as verified trees.")
    
    # Filter the main DataFrame and pull back to the CPU (NumPy) for saving
    final_tree_df = df[df['cluster_id'].isin(valid_tree_ids)]
    
    final_points_np = final_tree_df[['x', 'y', 'z']].to_cupy().get()
    final_echoes_np = final_tree_df['num_echo'].to_cupy().get()
    final_labels_np = final_tree_df['cluster_id'].to_cupy().get()
    
    return final_points_np, final_echoes_np, final_labels_np