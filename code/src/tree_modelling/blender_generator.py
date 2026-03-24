import bpy
import csv
import math
import os

# 1. Enable the Weber & Penn (Sapling) Add-on
bpy.ops.preferences.addon_enable(module="add_curve_sapling")

# Paths
csv_path = "../results/Z0_tree_parameters.csv"
output_dir = "../results/generated_trees"
os.makedirs(output_dir, exist_ok=True)

# 2. Clear the default Blender scene (delete the default cube)
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# 3. Read the CSV and generate trees
with open(csv_path, mode='r') as file:
    reader = csv.DictReader(file)
    
    for row in reader:
        tree_id = row['Tree_ID']
        height = float(row['Total_Height_m'])
        stem_radius = float(row['Stem_Diameter_m']) / 2.0
        crown_shape = row['Crown_Shape']
        
        print(f"Generating Tree {tree_id} (Height: {height}m, Shape: {crown_shape})...")
        
        # Map our simple shapes to Sapling's internal shape presets
        # 0: Conical, 1: Spherical, 2: Hemispherical, 3: Cylindrical, 4: Tapered Cylindrical, 5: Inverse Conical
        shape_dict = {
            "Conical": 0,
            "Spherical": 1,
            "Cylindrical": 3,
            "Inverse Conical": 5,
            "Irregular": 1 # Default to spherical if irregular
        }
        sapling_shape = shape_dict.get(crown_shape, 1)
        
        # 4. Generate the Weber & Penn Tree!
        # This single operator creates the trunk, branches, and leaves mathematically
        bpy.ops.curve.tree_add(
            do_update=True,
            chooseSet='0',         # Default tree preset
            scale=height / 10.0,   # Sapling base scale adjustment
            baseSize=stem_radius,  # Trunk thickness
            shape=sapling_shape,   # The 3D crown envelope
            useLeaves=True,        # Generate leaves
            leafScale=0.15,
            leafLeaves=15          # Leaves per branch
        )
        
        # The generated tree (Curve object) is now the active object
        tree_obj = bpy.context.active_object
        
        # Convert the mathematical curve into a solid 3D Mesh
        bpy.ops.object.convert(target='MESH')
        
        # 5. Export to OBJ
        export_path = os.path.join(output_dir, f"tree_model_{tree_id}.obj")
        bpy.ops.wm.obj_export(
            filepath=export_path,
            export_selected_objects=True
        )
        
        # 6. Delete the tree from the scene to free up memory for the next one
        bpy.ops.object.delete()

print(f"All trees successfully generated and saved to {output_dir}")