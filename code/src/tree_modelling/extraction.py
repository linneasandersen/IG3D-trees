import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

def determine_crown_shape(d_bottom, d_middle, d_top):
    """
    Applies the paper's logic to classify crown shape based on 3 tier diameters.
    """
    # Calculate the overall average to check the +/- 10% rule
    d_avg = np.mean([d_bottom, d_middle, d_top])
    
    # 1. Check Cylindrical (+/- 10% variance)
    if (abs(d_bottom - d_avg) <= 0.1 * d_avg) and \
       (abs(d_middle - d_avg) <= 0.1 * d_avg) and \
       (abs(d_top - d_avg) <= 0.1 * d_avg):
        return "Cylindrical"
        
    # 2. Check Spherical (Middle is the widest)
    elif (d_middle > d_bottom) and (d_middle > d_top):
        return "Spherical"
        
    # 3. Check Conical (Bottom is widest, tapers up)
    elif (d_bottom > d_middle) and (d_middle > d_top):
        return "Conical"
        
    # 4. Check Inverse Conical (Top is widest, tapers down)
    elif (d_top > d_middle) and (d_middle > d_bottom):
        return "Inverse Conical"
        
    else:
        # Fallback for highly irregular trees that don't fit the perfect profiles
        return "Irregular"

def extract_tree_parameters(points_np, labels_np, slice_thickness=0.5, radius_jump_threshold=1.5):
    print(f"Extracting parameters and determining crown shapes using {slice_thickness}m slices...")
    
    unique_trees = np.unique(labels_np)
    tree_metrics = []
    
    for tree_id in unique_trees:
        tree_points = points_np[labels_np == tree_id]
        if len(tree_points) < 10:
            continue
            
        z_min = np.min(tree_points[:, 2])
        z_max = np.max(tree_points[:, 2])
        total_height = z_max - z_min
        
        # --- 1. SLICING ---
        slices = []
        z_current = z_min
        while z_current < z_max:
            mask = (tree_points[:, 2] >= z_current) & (tree_points[:, 2] < z_current + slice_thickness)
            slice_points = tree_points[mask]
            
            if len(slice_points) >= 2:
                max_distance = np.max(pdist(slice_points[:, :2]))
                radius = max_distance / 2.0
            else:
                radius = 0.0
                
            slices.append({'z_level': z_current - z_min, 'radius': radius})
            z_current += slice_thickness
            
        slice_df = pd.DataFrame(slices)
        
        # --- 2. BASE HEIGHT (The Jump) ---
        slice_df['radius_diff'] = slice_df['radius'].diff()
        crown_start_idx = 0 
        
        for i in range(1, len(slice_df)):
            prev_r = slice_df.loc[i-1, 'radius']
            curr_r = slice_df.loc[i, 'radius']
            if prev_r > 0 and (curr_r / prev_r > radius_jump_threshold) and slice_df.loc[i, 'z_level'] < (total_height * 0.6):
                crown_start_idx = i
                break
                
        base_height = slice_df.loc[crown_start_idx, 'z_level']
        crown_length = total_height - base_height
        
        stem_slices = slice_df.iloc[:crown_start_idx]
        crown_slices = slice_df.iloc[crown_start_idx:]
        
        stem_diameter = (stem_slices['radius'].mean() * 2) if not stem_slices.empty else 0.0
        crown_width = (crown_slices['radius'].mean() * 2) if not crown_slices.empty else 0.0
        
        # --- 3. CROWN SHAPE DETERMINATION (NEW!) ---
        crown_shape = "Unknown"
        
        if len(crown_slices) >= 3:
            # THE FIX: Safely get the indices for the 3 chunks without triggering the Numpy warning
            indices = np.array_split(range(len(crown_slices)), 3)
            
            # Use .iloc to pull the chunks safely
            d_bottom = crown_slices.iloc[indices[0]]['radius'].mean() * 2
            d_middle = crown_slices.iloc[indices[1]]['radius'].mean() * 2
            d_top = crown_slices.iloc[indices[2]]['radius'].mean() * 2
            
            crown_shape = determine_crown_shape(d_bottom, d_middle, d_top)
            
        elif len(crown_slices) > 0:
            # If the tree is too small/squat for 3 tiers, default to Spherical
            crown_shape = "Spherical"

        # --- 4. SAVE TO DICTIONARY ---
        tree_metrics.append({
            'Tree_ID': tree_id,
            'Total_Height_m': round(total_height, 2),
            'Base_Height_m': round(base_height, 2),
            'Crown_Length_m': round(crown_length, 2),
            'Stem_Diameter_m': round(stem_diameter, 3),
            'Crown_Width_m': round(crown_width, 2),
            'Crown_Shape': crown_shape  # The new shape classification!
        })
        
    final_df = pd.DataFrame(tree_metrics)
    print(f"Successfully extracted parameters and shapes for {len(final_df)} trees.")
    return final_df