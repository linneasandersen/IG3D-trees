import open3d as o3d
import numpy as np

def generate_tree_meshes(points_np, labels_np, alpha=0.5):
    print(f"Generating 3D Alpha Shapes with alpha = {alpha}...")
    
    tree_meshes = []
    unique_trees = np.unique(labels_np)
    
    for tree_id in unique_trees:
        tree_points = points_np[labels_np == tree_id]
        
        # Skip tiny clusters that definitely aren't trees
        if len(tree_points) < 20:
            continue
            
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(tree_points)
        
        try:
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
            
            # THE FIX: Only keep the mesh if it actually generated vertices!
            if len(mesh.vertices) > 0:
                mesh.compute_vertex_normals()
                tree_meshes.append(mesh)
            else:
                # Silently ignore the empty ones instead of spamming the terminal
                pass 
                
        except Exception as e:
            pass
            
    print(f"Successfully simplified {len(tree_meshes)} trees into solid 3D meshes.")
    return tree_meshes

def save_meshes(meshes, output_folder="results/meshes/"):
    import os
    os.makedirs(output_folder, exist_ok=True)
    
    print(f"Saving {len(meshes)} meshes to {output_folder}...")
    for i, mesh in enumerate(meshes):
        o3d.io.write_triangle_mesh(f"{output_folder}/tree_{i}.ply", mesh)
    print("Mesh saving complete!")