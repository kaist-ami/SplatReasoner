import os
import argparse
from pathlib import Path
import open3d as o3d
from tqdm import tqdm
import numpy as np


def mesh_to_pointcloud_ply(mesh_path, output_path):
    # Load mesh
    mesh = o3d.io.read_triangle_mesh(mesh_path)

    mesh.compute_vertex_normals()

    # Extract vertices only
    pcd = o3d.geometry.PointCloud()
    pcd.points = mesh.vertices

    pcd.normals = mesh.vertex_normals

    # Optional: Use vertex colors if available
    if mesh.has_vertex_colors():
        pcd.colors = mesh.vertex_colors
    else:
        num_points = np.asarray(pcd.points).shape[0]
        gray = np.ones((num_points, 3)) * 0.5
        pcd.colors = o3d.utility.Vector3dVector(gray)
    
    # Save as .ply
    o3d.io.write_point_cloud(output_path, pcd)


if __name__ == "__main__":
    release_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frames-root",
        default=str(release_root / "data" / "frames" / "scannet-v0"),
    )
    parser.add_argument(
        "--scans-root",
        default=str(release_root / "data" / "raw" / "scannet"),
        help="path containing scene folders, scans/, or datasets/scans/",
    )
    parser.add_argument("--scene", action="append", dest="scenes")
    args = parser.parse_args()

    root_path = args.frames_root
    folders = [name for name in os.listdir(root_path) if os.path.isdir(os.path.join(root_path, name))]
    
    folders.sort()
    if args.scenes:
        selected = set(args.scenes)
        folders = [name for name in folders if name in selected]

    from_path = args.scans_root

    for f in tqdm(folders):
        scene_name = f.split("-")[-1]
        filename = f"{scene_name}_vh_clean_2.ply"
        candidates = (
            Path(from_path) / scene_name / filename,
            Path(from_path) / "scans" / scene_name / filename,
            Path(from_path) / "datasets" / "scans" / scene_name / filename,
        )
        mesh_path = next((path for path in candidates if path.is_file()), None)
        output_path = os.path.join(root_path, f, "points3d.ply")
        if mesh_path is None:
            raise FileNotFoundError(
                f"No ScanNet mesh found for {scene_name} below {from_path}"
            )
        mesh_to_pointcloud_ply(str(mesh_path), output_path)
