# File Paths
INPUT_FILE = "../data/raw/Z0.ply"
CLUSTERED_OUTPUT_FILE = "../results/clustered_objects.ply"
OUTPUT_FILE = "../data/results/Z0_extracted_trees.ply"
MESHES_OUTPUT_FILE = "../data/results/Z0_meshes.ply"
PARAM_PATH = "../results/Z0_tree_parameters.csv"

# Planar Segmentation (Open3D CPU)
RANSAC_DISTANCE_THRESHOLD = 0.15

# Clustering (cuML GPU)
DBSCAN_EPS = 0.5
DBSCAN_MIN_POINTS = 20

# Voxel/Porosity Filtering (cuDF GPU)
HEIGHT_LOW = 1.5
HEIGHT_HIGH = 3.0
MIN_ROUGHNESS = 0.5
MAX_DENSITY_RATIO = 0.6
MIN_ECHO_RATIO = 0.05