import argparse
import open3d as o3d
import numpy as np
import config
from src.loader import load_ply_with_echoes, save_extracted_trees, save_clustered_cloud
from src.tree_detection.planar import remove_planar_surfaces
from src.tree_detection.clustering import horizontal_cpu_clustering
from src.tree_detection.filtering import extract_trees_gpu
from src.tree_simplification.simplification import generate_tree_meshes, save_meshes
from src.tree_simplification.separation import separate_connected_crowns
from src.tree_modelling.extraction import extract_tree_parameters

def main(run_detect, run_simplify, run_model):
    # Initialize variables to pass data between pipeline steps if run concurrently
    tree_points, tree_echoes, labels, separated_labels = None, None, None, None

    # ==========================================
    # PHASE 1: TREE DETECTION
    # ==========================================
    if run_detect:
        print("\n--- Tree Detection Pipeline ---")
        pcd_tensor = load_ply_with_echoes(config.INPUT_FILE)
        
        points_np, echoes_np = remove_planar_surfaces(pcd_tensor, config.RANSAC_DISTANCE_THRESHOLD)
        tree_labels_all = horizontal_cpu_clustering(points_np, config.DBSCAN_EPS, config.DBSCAN_MIN_POINTS)
        
        save_clustered_cloud(points_np, echoes_np, tree_labels_all, config.CLUSTERED_OUTPUT_FILE)
        
        tree_points, tree_echoes, labels = extract_trees_gpu(points_np, echoes_np, tree_labels_all, config)
        
        # We use save_clustered_cloud here so the 'cluster_id' is saved to the hard drive for Phase 2
        save_clustered_cloud(tree_points, tree_echoes, labels, config.OUTPUT_FILE)
        print("--- Tree Detection Completed Successfully ---")


    # ==========================================
    # PHASE 2: TREE SIMPLIFICATION
    # ==========================================
    if run_simplify:
        print("\n--- Tree Simplification Pipeline ---")
        
        # If we didn't just run Phase 1, load the data from the hard drive
        if tree_points is None or labels is None:
            print(f"Loading intermediate data from {config.OUTPUT_FILE}...")
            pcd = o3d.t.io.read_point_cloud(config.OUTPUT_FILE)
            tree_points = pcd.point['positions'].numpy()
            labels = pcd.point['cluster_id'].numpy().flatten()
            
        separated_labels = separate_connected_crowns(tree_points, labels, min_tree_distance=3.0)
        
        # Save the freshly separated trees so Phase 3 can run independently later
        save_clustered_cloud(tree_points, np.zeros(len(tree_points)), separated_labels, "results/separated_trees.ply")
        
        meshes = generate_tree_meshes(tree_points, separated_labels, alpha=0.5)
        save_meshes(meshes, config.MESHES_OUTPUT_FILE)
        print("--- Tree Simplification Completed Successfully ---")


    # ==========================================
    # PHASE 3: TREE MODELLING
    # ==========================================
    if run_model:
        print("\n--- Tree Modelling Pipeline ---")
        
        # If we didn't just run Phase 2, load the separated trees from the hard drive
        if tree_points is None or separated_labels is None:
            print("Loading intermediate data from results/separated_trees.ply...")
            pcd = o3d.t.io.read_point_cloud("results/separated_trees.ply")
            tree_points = pcd.point['positions'].numpy()
            separated_labels = pcd.point['cluster_id'].numpy().flatten()
            
        tree_parameters_df = extract_tree_parameters(tree_points, separated_labels, slice_thickness=0.5)
        tree_parameters_df.to_csv(config.PARAM_PATH, index=False)
        print(f"Final tree parameters saved to {config.PARAM_PATH}")
        print("--- Tree Modelling Completed Successfully ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the LiDAR Tree Extraction Pipeline.")
    
    parser.add_argument('--detect', action='store_true', help="Run the Tree Detection phase")
    parser.add_argument('--simplify', action='store_true', help="Run the Tree Simplification phase")
    parser.add_argument('--model', action='store_true', help="Run the Tree Modelling phase")
    parser.add_argument('--all', action='store_true', help="Run the entire pipeline (Default)")
    
    args = parser.parse_args()
    
    if not (args.detect or args.simplify or args.model):
        args.all = True

    if args.all:
        args.detect = args.simplify = args.model = True
        
    main(args.detect, args.simplify, args.model)