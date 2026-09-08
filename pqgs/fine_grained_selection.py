#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import torch
from scene import Scene
import os
import copy

from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from eval_scannet.utils import smooth, colormap_saving, vis_mask_save, polygon_to_mask, stack_mask, show_result
import eval_scannet.colormaps
from pathlib import Path

from eval_scannet.openclip_encoder import OpenCLIPNetwork

import time

import faiss

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import colorcet as cc

from evaluation import colormaps

import cv2
import sys

from src.conceptgraph.utils.general_utils import (
    ObjectClasses,
    measure_time,
    filter_detections,
)

from omegaconf import OmegaConf

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

import hdbscan

from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


from collections import defaultdict

from plyfile import PlyData, PlyElement

from camera_sampling.dbscan import dbscan_clustering, dbscan_merge
from camera_sampling.ransac import ransac_sampling

from gaussian_renderer import count_render

import torch
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes
import scipy.ndimage as ndi

import json

from pathlib import Path
from glob import glob
import shutil


os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"


COLORMAP_OPTIONS = colormaps.ColormapOptions(
    colormap="turbo",
    normalize=True,
    colormap_min=-1.0,
    colormap_max=1.0,
)

Y00 = 0.28209479177387814

def save_color_legend(colors, filename="legend.png"):
    """
    colors: list of [R,G,B] values in [0,1] range
    """
    patches = [mpatches.Patch(color=c, label=f"index {i}") for i, c in enumerate(colors)]

    fig, ax = plt.subplots()
    ax.axis("off")
    legend = ax.legend(handles=patches, loc="center", frameon=True)

    # 그림을 legend 크기에 맞게 저장
    fig.savefig(filename, bbox_inches="tight", pad_inches=0.1, dpi=150)
    plt.close(fig)


def glasbey_colors(n, device="cpu"):
    # cc.glasbey: 256개 hex ("#RRGGBB") 리스트
    hex_colors = cc.glasbey[:n]
    arr = np.array([[int(h[1:3],16), int(h[3:5],16), int(h[5:7],16)] for h in hex_colors], dtype=np.float32) / 255.0
    return [torch.tensor(c, device=device) for c in arr]


def read_ply_file(ply_path):
    ply_data = PlyData.read(ply_path)
    vertices = ply_data['vertex']
    points = np.vstack([vertices['x'], vertices['y'], vertices['z']]).T
    if {'red', 'green', 'blue'}.issubset(vertices.data.dtype.names):
        colors = np.vstack([vertices['red'], vertices['green'], vertices['blue']]).T / 255.0
    else:
        colors = np.ones_like(points) * 0.5
    return points, colors

def save_ply(gaussians, path):
    xyz = gaussians._xyz.detach().cpu().numpy()
    normals = np.zeros_like(xyz)
    f_dc = gaussians._features_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    f_rest = gaussians._features_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
    opacities = gaussians._opacity.detach().cpu().numpy()
    scale = gaussians._scaling.detach().cpu().numpy()
    rotation = gaussians._rotation.detach().cpu().numpy()

    dtype_full = [(attribute, 'f4') for attribute in gaussians.construct_list_of_attributes()]

    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(path)


def calculate_frustum(cam, near=0.2, far=0.5):
    R = cam.R # (3, 3)
    R = np.transpose(R)  # R is stored transposed due to 'glm' in CUDA code
    t = cam.T # (3,)

    R_c2w = R.T
    t_c2w = -R.T @ t.reshape(3)

    cam2world = np.eye(4, dtype=np.float64)

    cam2world[:3,:3] = np.asarray(R_c2w, dtype=np.float64)
    cam2world[:3, 3] = np.asarray(t_c2w, dtype=np.float64).reshape(3)

    K_raw = cam.intrinsics  # (4, )
    fx, fy, cx, cy = K_raw
    K = np.array([[fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0]], dtype=float)  # (3, 3)

    inv_K = np.linalg.inv(K)
    
    width = cam.image_width
    height = cam.image_height


    planes_cam = [
        (np.array([ fx,  0,  cx], dtype=np.float64), 0.0),          # Left
        (np.array([-fx,  0,  width - cx], dtype=np.float64), 0.0),        # Right
        (np.array([ 0,  fy,  cy], dtype=np.float64), 0.0),          # Top
        (np.array([ 0, -fy,  height -cy], dtype=np.float64), 0.0),        # Bottom
        (np.array([0,0, 1], dtype=np.float64), -near),              # Near
        (np.array([0,0,-1], dtype=np.float64),  far)                # Far
    ]

    planes_world = []
    for n_c, d_c in planes_cam:
        n_w = R_c2w @ n_c
        d_w = d_c - n_w.dot(t_c2w)

        # (optional) normalization
        l = np.linalg.norm(n_w)
        n_w, d_w = n_w / l, d_w / l
        planes_world.append((n_w, d_w))

    pix_corners = np.array([[0,   0,   1],
                            [width,   0,   1],
                            [width,   height,   1],
                            [0,   height,   1]], dtype=np.float64)

    rays = (inv_K @ pix_corners.T).T   # (4,3), z=1
    near_c = rays * (near)  # (4,3)
    far_c  = rays * (far)   # (4,3)

    near_w = (R_c2w @ near_c.T).T + t_c2w
    far_w = (R_c2w @ far_c.T).T + t_c2w
    C_w = t_c2w.reshape(1, 3)

    frustum_world = np.vstack([C_w, near_w, far_w])  # [C, n0..n3, f0..f3] = (9,3)

    return frustum_world, planes_world

def calcuate_is_in_frustum(points, planes_world, log=False):
    inside = np.ones(len(points), dtype=bool)
    for n, d in planes_world:
        inside &= (points @ n + d >= 0)
    
    if log:
        print(f"In-frustum points: {inside.sum()} / {len(points)}")

    return inside


if __name__ == "__main__":
    # Set up command line argument parser
    
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--include_feature", action="store_true")
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--semantic_model", default='dino', type=str)
    parser.add_argument("--img_label", type=str, nargs="*", default=None)
    parser.add_argument("--question_id", type=str, default=None)
    parser.add_argument("--question_history", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default='output_hm3d_render')
    parser.add_argument("--semantic_type", type=str, default="label", choices=["label", "embedding"])
    parser.add_argument("--embedding_type", type=str, default="clip", choices=["clip", "gtr"])

    parser.add_argument("-cf", "--cfg_file", help="cfg file path", default="", type=str)
    
    parser.add_argument("--save_cam_index", type=str, default="-1")

    parser.add_argument("--save_cluster", action="store_true")    
    parser.add_argument("--save_frustum", action="store_true")    

    # for sentence
    parser.add_argument("--thr", type=float, default=0.8)

    parser.add_argument("--feature_version", type=str, default="arxiv", choices=["cvpr", "arxiv"])
    parser.add_argument("--save_gaussian_format", type=str, default="all", choices=["all", "part"])
    parser.add_argument("--search_version", type=str, default="similarity", choices=["similarity", "pq_search"])
    parser.add_argument(
        "--pq_index",
        type=str,
        default=str(
            Path(__file__).resolve().parent.parent
            / "data"
            / "assets"
            / "index_1105_128_1024.faiss"
        ),
    )
    parser.add_argument(
        "--negative_text_features",
        type=str,
        default=str(
            Path(__file__).resolve().parent.parent
            / "data"
            / "assets"
            / "text_negative.npy"
        ),
    )
    

    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    safe_state(args.quiet)

    img_labels = args.img_label
    
    makedirs(os.path.join(args.save_dir, args.question_id, "gaussians"), exist_ok=True)

    if args.save_cluster:
        makedirs(os.path.join(args.save_dir, args.question_id, "gaussians_cluster_select"), exist_ok=True)

        cam_ids_path = os.path.join(args.save_dir, args.question_id, "cams", "cam_ids.json")
        with open(cam_ids_path, "r") as f:
            cam_ids = json.load(f)
        
        save_cam_index = int(args.save_cam_index)

        # save cluster instance
        instance_list = glob(os.path.join(args.save_dir, args.question_id, "gaussians_cluster", "*.ply"))
        instance_list.sort()

        instance_all_path = instance_list[-1]
        instance_list = instance_list[:-1]

        target_instance = Path(instance_list[save_cam_index])
        
        save_instance = target_instance.parent.parent / "gaussians_cluster_select" / "instance.ply"
        shutil.copy(target_instance, save_instance)

        # save cluster npy (index file)
        npy_list = glob(os.path.join(args.save_dir, args.question_id, "gaussians_cluster", "*.npy"))
        npy_list.sort()

        target_npy = Path(npy_list[save_cam_index])
        
        save_npy = target_npy.parent.parent / "gaussians_cluster_select" / "instance_all_indexes.npy"
        shutil.copy(target_npy, save_npy)

        # save all gaussians
        save_all = target_npy.parent.parent / "gaussians_cluster_select" / "instance_all.ply"
        shutil.copy(instance_all_path, save_all)


    elif args.save_frustum:
        device = "cuda"
        clip_model = OpenCLIPNetwork(device)
        clip_model.set_positives(img_labels)


        if args.semantic_type == "label":
            args.model_path = os.path.join(args.model_path, "pqgs_label_200_feature1_topk1")

            pq_index = None

            cfg = OmegaConf.load(args.cfg_file)
            OmegaConf.resolve(cfg)

            cfg_cg = OmegaConf.load(cfg.concept_graph_config_path)
            OmegaConf.resolve(cfg_cg)


            obj_classes = ObjectClasses(
                classes_file_path="",
                bg_classes=cfg_cg["bg_classes"],
                skip_bg=cfg_cg["skip_bg"],
                class_set=cfg["class_set"],
            )
        
        elif args.semantic_type == "embedding":
            # FIXME: worse version
            if args.feature_version == "cvpr":
                args.model_path = os.path.join(args.model_path, "pqgs_image_1_pq_openclip_topk45_weight_128")
            
            # FIXME: original version
            elif args.feature_version == "arxiv":
                args.model_path = os.path.join(args.model_path, "pqgs_image_1_pq_openclip_fix_topk45_weight_128")
            
            pq_index = faiss.read_index(args.pq_index)

            cfg = None
            cfg_cg = None
            obj_classes = None

        # negative_text_features = torch.from_numpy(np.load('assets/text_negative.npy')).to(torch.float32)  # [num_text, 512]

        dataset = model.extract(args)
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, shuffle=False)

        checkpoint = os.path.join(args.model_path, 'chkpnt0.pth')

        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, args, mode='test')

        with torch.no_grad():
            start_time = time.time()

            render_path = os.path.join(args.save_dir, args.question_id, "images")
            makedirs(render_path, exist_ok=True)
            
            bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
            background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

            features = gaussians._language_feature.clone().cuda()  # 전체 label 정보 걸려있는 Gaussians
            zero_mask = torch.all(features == -1, dim=-1)  # background 제거

        
            # activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()
            if args.search_version == "similarity":
                leaf_lang_feat = torch.from_numpy(pq_index.sa_decode(features[~zero_mask].cpu().numpy())).to("cuda")
                activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()
                for label_index in range(len(img_labels)):
                    _activation_features = clip_model.get_activation(leaf_lang_feat, label_index)
                    activation_features[~zero_mask] = _activation_features

                thr = args.thr

                label = "cluster"
                _label = "cluster"

                # activation_threshold = torch.where(activation_features.squeeze() > thr)[0]
                activation_threshold = (activation_features.squeeze() > thr)
                activation_threshold_index = activation_threshold.nonzero(as_tuple=True)[0]
            
            elif args.search_version == "pq_search":
                pq_index.nprobe = pq_index.nlist
                pq_index.add_sa_codes(features[~zero_mask].detach().cpu().numpy())

                query_text_feats = clip_model.encode_text(img_labels, device)
                query_text_feats = F.normalize(query_text_feats, dim=1, p=2)
                
                negative_text_features = torch.from_numpy(
                    np.load(args.negative_text_features)
                ).to(torch.float32)
                negative_text_features = F.normalize(negative_text_features, dim=1, p=2).to("cuda")

                activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()

                for label_index in range(len(img_labels)):
                    dist_pos, ids_pos = pq_index.search(query_text_feats[label_index:label_index + 1].detach().cpu().numpy().astype(np.float32), pq_index.ntotal)
                    dist_neg, ids_neg = pq_index.search(negative_text_features.detach().cpu().numpy().astype(np.float32), pq_index.ntotal)      

                    sorted_dist = np.take_along_axis(dist_pos, np.argsort(ids_pos, axis=1), axis=1)
                    sorted_dist_neg = np.take_along_axis(dist_neg, np.argsort(ids_neg, axis=1), axis=1)

                    pos_vals = torch.from_numpy(sorted_dist).transpose(1, 0).to("cuda")
                    neg_vals = torch.from_numpy(sorted_dist_neg).transpose(1, 0).to("cuda")

                    sims = torch.stack((pos_vals.repeat(1, len(negative_text_features)), neg_vals), dim=-1)
                    softmax = torch.softmax(10 * sims, dim=-1)

                    best_id = softmax[..., 0].argmin(dim=1)
                    score = torch.gather(
                        softmax, 1,
                        best_id[..., None, None].expand(best_id.shape[0], len(negative_text_features), 2)
                    )[:, 0, 0]

                    score = score.unsqueeze(-1)
                    activation_features[~zero_mask] = score
                
                label = "cluster"
                _label = "cluster"

                activation_threshold = (activation_features.squeeze() > args.thr)
                activation_threshold_index = activation_threshold.nonzero(as_tuple=True)[0]

            # features_colormap = colormaps.apply_colormap(activation_features.float(), colormap_options=COLORMAP_OPTIONS)  # 각 label마다 colormap 설정
            # features_colormap = (features_colormap.unsqueeze(1) - 0.5) / 0.28209479177387814
            rgb = torch.tensor([1.0, 0.0, 0.0], device=device)
            rgb_sh = (rgb - 0.5) / Y00
            
            # gaussians._features_dc[activation_threshold] = rgb_sh.unsqueeze(0).expand(activation_threshold_index.shape[0], 1, -1)
            # gaussians._features_rest[activation_threshold] = torch.zeros_like(gaussians._features_rest)[activation_threshold].cuda()

            _gaussians = GaussianModel(dataset.sh_degree)
            _gaussians._xyz          = gaussians._xyz[activation_threshold].clone()
            _gaussians._features_dc  = gaussians._features_dc[activation_threshold].clone()
            _gaussians._features_rest = gaussians._features_rest[activation_threshold].clone()
            _gaussians._opacity      = gaussians._opacity[activation_threshold].clone()
            _gaussians._scaling      = gaussians._scaling[activation_threshold].clone()
            _gaussians._rotation     = gaussians._rotation[activation_threshold].clone()

            _gaussians._features_dc = rgb_sh.unsqueeze(0).expand(_gaussians.get_xyz.shape[0], 1, -1)
            _gaussians._features_rest = torch.zeros_like(_gaussians._features_rest).cuda()

            cam_ids_path = os.path.join(args.save_dir, args.question_id, "cams", "cam_ids.json")
            with open(cam_ids_path, "r") as f:
                cam_ids = json.load(f)
            
            save_cam_index = int(args.save_cam_index)
            selected_cam_id = cam_ids[save_cam_index]['cam_id']

            if save_cam_index == -1:
                save_ply(_gaussians, os.path.join(args.save_dir, args.question_id, "gaussians", "instance.ply"))
            else:
                selected_cam_id = cam_ids[save_cam_index]['cam_id']
                cams = scene.getTrainCameras()
                selected_cam = cams[selected_cam_id]

                render_pkg = count_render(selected_cam, _gaussians, pipeline, background)
                ids, contribution, render_mask = (
                    render_pkg['per_pixel_gaussian_ids'].detach(),
                    render_pkg['per_pixel_gaussian_contributions'].detach(),
                    render_pkg['render'].detach()
                )

                # ver1 - use splatting function
                fianl_indexes = torch.unique(ids)
                fianl_indexes = fianl_indexes[fianl_indexes != -1]
                
                # ver2 - use my own implementation of frustum
                # frustum_world, planes_world = calculate_frustum(selected_cam, near=selected_cam.znear, far=selected_cam.zfar)
                # inside = calcuate_is_in_frustum(_gaussians.get_xyz, planes_world, log=False)
                if args.save_gaussian_format == "part":
                    _gaussians_save = GaussianModel(dataset.sh_degree)
                    _gaussians_save._xyz          = _gaussians._xyz[fianl_indexes].clone()
                    _gaussians_save._features_dc  = _gaussians._features_dc[fianl_indexes].clone()
                    _gaussians_save._features_rest = _gaussians._features_rest[fianl_indexes].clone()
                    _gaussians_save._opacity      = _gaussians._opacity[fianl_indexes].clone()
                    _gaussians_save._scaling      = _gaussians._scaling[fianl_indexes].clone()
                    _gaussians_save._rotation     = _gaussians._rotation[fianl_indexes].clone()

                    save_ply(_gaussians_save, os.path.join(args.save_dir, args.question_id, "gaussians", "instance.ply"))

                # torchvision.utils.save_image(render_mask, os.path.join("temp.png"))
                elif args.save_gaussian_format == "all":
                    save_indexes = activation_threshold_index[fianl_indexes]
                    
                    _gaussians_save = copy.deepcopy(gaussians)
                    red = torch.tensor([1.0, 0.0, 0.0], device=device)
                    red_sh = (red - 0.5) / Y00
                    _gaussians_save._features_dc[save_indexes] = red_sh.unsqueeze(0).expand(save_indexes.shape[0], 1, -1)
                    _gaussians_save._features_rest[save_indexes] = torch.zeros_like(_gaussians_save._features_rest)[save_indexes].cuda()

                    np.save(os.path.join(args.save_dir, args.question_id, "gaussians", "instance_all_indexes.npy"), save_indexes.detach().cpu().numpy())
                    # save_ply(_gaussians_save, os.path.join(args.save_dir, args.question_id, "gaussians", "instance_all.ply"))
