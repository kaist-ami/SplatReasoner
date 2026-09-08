import os
import glob
import argparse
from pathlib import Path
import open3d as o3d
from tqdm import tqdm
import numpy as np

# def glb_to_pointcloud_ply(glb_path, output_path):
#     # Load .glb mesh
#     mesh = o3d.io.read_triangle_mesh(glb_path)

#     # Ensure mesh has vertex normals and colors if needed
#     mesh.compute_vertex_normals()

#     # Extract vertices only as a point cloud
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = mesh.vertices
    
#     pcd.normals = mesh.vertex_normals

#     # If vertex colors exist, use them
#     if mesh.has_vertex_colors():
#         pcd.colors = mesh.vertex_colors
#     else:
#         # assign default gray color (optional)
#         num_points = np.asarray(pcd.points).shape[0]
#         gray = np.ones((num_points, 3)) * 0.5  # RGB: (0.5, 0.5, 0.5)
#         pcd.colors = o3d.utility.Vector3dVector(gray)

#     # Save as point cloud .ply (no faces)
#     o3d.io.write_point_cloud(output_path, pcd)


def glb_to_pointcloud_ply(glb_path, output_path):
    # Load .glb mesh
    mesh = o3d.io.read_triangle_mesh(glb_path)

    # Ensure mesh has vertex normals and colors if needed
    mesh.compute_vertex_normals()

    # Extract vertices only as a point cloud
    vertices = np.asarray(mesh.vertices)
    normals = np.asarray(mesh.vertex_normals)

    # rot_x_90 = np.array([
    #     [1, 0,  0],  # x stays x
    #     [0, 0, -1],  # z -> y
    #     [0, 1,  0],  # y -> z
    # ], dtype=np.float64)

    # # habitat -> blender
    # vertices_b = (rot_x_90 @ vertices.T).T
    # normals_b = (rot_x_90 @ normals.T).T

    pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(vertices_b)
    # pcd.normals = o3d.utility.Vector3dVector(normals_b)
    pcd.points = o3d.utility.Vector3dVector(vertices)
    pcd.normals = o3d.utility.Vector3dVector(normals)

    # If vertex colors exist, use them
    if mesh.has_vertex_colors():
        pcd.colors = mesh.vertex_colors
    else:
        # assign default gray color (optional)
        # num_points = vertices_b.shape[0]
        num_points = vertices.shape[0]
        gray = np.ones((num_points, 3)) * 0.5  # RGB: (0.5, 0.5, 0.5)
        pcd.colors = o3d.utility.Vector3dVector(gray)

    # Save as point cloud .ply (no faces)
    o3d.io.write_point_cloud(output_path, pcd)


if __name__ == "__main__":
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frames-root",
        default=str(release_root / "data" / "frames" / "hm3d-v0"),
    )
    parser.add_argument(
        "--hm3d-root",
        default=str(release_root / "data" / "raw" / "hm3d" / "val"),
    )
    parser.add_argument("--scene", action="append", dest="scenes")
    args = parser.parse_args()

    root_path = args.frames_root
    folders = [name for name in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, name))]
    folders.sort()
    if args.scenes:
        selected = set(args.scenes)
        folders = [name for name in folders if name in selected]

    from_path = args.hm3d_root
    from_folders = [name for name in os.listdir(from_path) if os.path.isdir(os.path.join(from_path, name))]
    

    for f in tqdm(folders):
        scene_name = f.split("-")[-1]
        from_folder = next(
            (name for name in from_folders if scene_name in name),
            None,
        )
        if from_folder is None:
            raise FileNotFoundError(f"No HM3D mesh directory found for {scene_name}")
        
        matches = glob.glob(os.path.join(from_path, from_folder, "*.basis.glb"))
        if not matches:
            raise FileNotFoundError(f"No .basis.glb found in {from_folder}")
        from_glb = matches[0]
        glb_to_pointcloud_ply(from_glb, os.path.join(root_path, f, "points3d.ply"))
