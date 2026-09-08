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

from plyfile import PlyData

from camera_sampling.dbscan import dbscan_clustering, dbscan_merge
from camera_sampling.ransac import ransac_sampling

from gaussian_renderer import count_render
from scene.cameras import Camera, NovelCamera

from scipy.spatial.transform import Rotation as R, Slerp
from scipy.interpolate import CubicSpline

import torch
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes
import scipy.ndimage as ndi

import json

from plyfile import PlyData, PlyElement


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

def draw_frustum(frustum_world, points, colors, elev=30, azim=-60, save_name="temp.png"):
    
    all_pts = np.vstack([frustum_world, np.vstack(points)]) 
    x_min, y_min, z_min = all_pts.min(axis=0)
    x_max, y_max, z_max = all_pts.max(axis=0)

    edges = [(0,i) for i in range(1,5)] + [(i,i+4) for i in range(1,5)] + \
            [(1,2),(2,3),(3,4),(4,1),(5,6),(6,7),(7,8),(8,5)]
    
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')

    # Top view
    ax.set_proj_type('ortho')        # 정사영 (Matplotlib >= 3.2)
    ax.view_init(elev=elev, azim=azim)
    # ax.view_init(elev=30, azim=-60)
    # ax.view_init(elev=90, azim=-90)  # z축 위에서 내려다보는 시점 → XY 평면
    # ax.view_init(elev=0, azim=-90)   # +Y 방향에서 XZ 평면 바라보기
    # ax.view_init(elev=0, azim=0)     # +X 방향에서 YZ 평면 바라보기
    
    
    # ax.scatter(pts_w[inside,0],  pts_w[inside,1],  pts_w[inside,2],  s=8, label='inside')
    # ax.scatter(pts_w[~inside,0], pts_w[~inside,1], pts_w[~inside,2], s=8, alpha=0.3, label='outside')
    ax.scatter(points[0][:,0], points[0][:,1], points[0][:,2],
           s=2, c=colors[0], alpha=0.02, marker='o', edgecolors='none', linewidths=0, depthshade=False, zorder=1)
    
    if len(points) > 0:
        for (p, c) in zip(points[1:], colors[1:]): 
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=3, c=c, alpha=1, marker='o', edgecolors='none', linewidths=0, depthshade=False, zorder=100)
            

    # X = frustum_world
    # for i, j in edges:
    #     ax.plot([frustum_world[i,0], frustum_world[j,0]],
    #             [frustum_world[i,1], frustum_world[j,1]],
    #             [frustum_world[i,2], frustum_world[j,2]], 'k', lw=1.0, zorder=10)
    

    margin = 0.05
    x_pad = (x_max - x_min) * margin
    y_pad = (y_max - y_min) * margin
    z_pad = (z_max - z_min) * margin

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_zlim(z_min - z_pad, z_max + z_pad)

    # ax.set_box_aspect([1,1,1])
    ax.set_box_aspect([x_max-x_min, y_max-y_min, z_max-z_min])

    ax.set_axis_off()        # 축 전체 끄기 (눈금, 틱, 라벨 포함)            
    ax.grid(False)           # 그리드 끄기 (일부 버전에선 필요)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])  # 틱 강제로 제거
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')  # 축 이름 제거

    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    plt.close(fig)


def draw_frustum_multiple_cams(cameras, points, colors, elev=30, azim=-60, save_name="temp.png"):
    all_frustum_world = np.array([c for c, k in cameras])
    all_frustum_world = all_frustum_world.reshape(-1, 3)
    all_pts = np.vstack([all_frustum_world, np.vstack(points)])
    x_min, y_min, z_min = all_pts.min(axis=0)
    x_max, y_max, z_max = all_pts.max(axis=0)

    edges = [(0,i) for i in range(1,5)] + [(i,i+4) for i in range(1,5)] + \
            [(1,2),(2,3),(3,4),(4,1),(5,6),(6,7),(7,8),(8,5)]
    
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, projection='3d')

    # Top view
    ax.set_proj_type('ortho')        # 정사영 (Matplotlib >= 3.2)
    ax.view_init(elev=elev, azim=azim)

    ax.scatter(points[0][:,0], points[0][:,1], points[0][:,2],
        s=2, c=colors[0], alpha=0.02, marker='o', edgecolors='none', linewidths=0, depthshade=False, zorder=1)
    
    
    if len(points) > 0:
        for (p, c) in zip(points[1:], colors[1:]): 
            ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=3, c=c, alpha=1, marker='o', edgecolors='none', linewidths=0, depthshade=False, zorder=100)
            

    # X = frustum_world
    for frustum_world, color in cameras:
        for i, j in edges:
            ax.plot([frustum_world[i,0], frustum_world[j,0]],
                    [frustum_world[i,1], frustum_world[j,1]],
                    [frustum_world[i,2], frustum_world[j,2]], color=color, lw=1.0, zorder=10)

    margin = 0.05
    x_pad = (x_max - x_min) * margin
    y_pad = (y_max - y_min) * margin
    z_pad = (z_max - z_min) * margin

    ax.set_xlim(x_min - x_pad, x_max + x_pad)
    ax.set_ylim(y_min - y_pad, y_max + y_pad)
    ax.set_zlim(z_min - z_pad, z_max + z_pad)

    # ax.set_box_aspect([1,1,1])
    ax.set_box_aspect([x_max-x_min, y_max-y_min, z_max-z_min])

    ax.set_axis_off()        # 축 전체 끄기 (눈금, 틱, 라벨 포함)            
    ax.grid(False)           # 그리드 끄기 (일부 버전에선 필요)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])  # 틱 강제로 제거
    ax.set_xlabel(''); ax.set_ylabel(''); ax.set_zlabel('')  # 축 이름 제거

    plt.tight_layout()
    plt.savefig(save_name, dpi=300)
    plt.close(fig)    


def calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz):
    ids, contribution, render_mask = (
        render_pkg['per_pixel_gaussian_ids'].detach(),
        render_pkg['per_pixel_gaussian_contributions'].detach(),
        render_pkg['render'].detach()
    )

    binary_mask = (render_mask > 0.0)[0, ...].to(render_mask.dtype)
    binary_mask_bool = (binary_mask != 0)
    mask_idx = binary_mask_bool.squeeze(0).nonzero(as_tuple=True)

    # Gaussians count
    topk = 1

    masked_contribution = contribution[mask_idx]  # [N, 100]
    masked_ids = ids[mask_idx]  # [N, 100]

    weights, indices = torch.topk(masked_contribution, topk, dim=1)  # [N, topk]
    ray_ids = torch.gather(masked_ids, 1, indices)  # [N, topk]

    unique_ray_ids = torch.unique(ray_ids)
    
    visible_mask = torch.isin(new_idx, unique_ray_ids)  # visible_mask.shape[0] == new_idx.shape[0]
    
    intersection = new_idx[visible_mask]
    visible_count = intersection.shape[0]

    # volumetric significance
    scaling_act = _scaling[new_idx, ...]
    opacity_act = _opacity[new_idx, ...]
    xyz_act = _xyz[new_idx, ...]

    scaling_visible = _scaling[intersection, ...]
    opacity_visible = _opacity[intersection, ...]
    xyz_visible = _xyz[intersection, ...]

    act_vol_sig = scaling_act.prod(dim=1, keepdim=True) * opacity_act
    visible_vol_sig = scaling_visible.prod(dim=1, keepdim=True) * opacity_visible

    # print(f"[{j}th camera] all activations / visible_count count: {new_idx.shape[0]} / {visible_count}")
    # print(f"[{j}th camera] volume: {visible_vol_sig.sum() / act_vol_sig.sum()}")

    vol_sig_ratio = visible_vol_sig.sum() / act_vol_sig.sum()
    xyz_ratio = xyz_visible.shape[0] / xyz_act.shape[0]

    return vol_sig_ratio, xyz_ratio, visible_count


def calcuate_splatting_normalized(render_pkg, new_idx, _scaling, _opacity, _xyz, gaussian_labels):
    ids, contribution, render_mask = (
        render_pkg['per_pixel_gaussian_ids'].detach(),
        render_pkg['per_pixel_gaussian_contributions'].detach(),
        render_pkg['render'].detach()
    )

    binary_mask = (render_mask > 0.0)[0, ...].to(render_mask.dtype)
    binary_mask_bool = (binary_mask != 0)
    mask_idx = binary_mask_bool.squeeze(0).nonzero(as_tuple=True)

    # Gaussians count
    topk = 1

    masked_contribution = contribution[mask_idx]  # [N, 100]
    masked_ids = ids[mask_idx]  # [N, 100]

    weights, indices = torch.topk(masked_contribution, topk, dim=1)  # [N, topk]
    ray_ids = torch.gather(masked_ids, 1, indices)  # [N, topk]

    unique_ray_ids = torch.unique(ray_ids)
    
    visible_mask = torch.isin(new_idx, unique_ray_ids)  # visible_mask.shape[0] == new_idx.shape[0]
    
    intersection = new_idx[visible_mask]
    visible_count = intersection.shape[0]

    # normalized score
    _gaussian_labels = torch.from_numpy(gaussian_labels).to(new_idx.device)
    _gaussian_new_idx = _gaussian_labels[new_idx]
    tgt_labels = torch.unique(_gaussian_new_idx)

    total_vol_sig_ratio = 0
    total_xyz_ratio = 0

    for tgt_label in tgt_labels:
        update_new_idx = _gaussian_new_idx == tgt_label
        _new_idx = new_idx[update_new_idx]

        # volumetric significance
        scaling_act = _scaling[_new_idx, ...]
        opacity_act = _opacity[_new_idx, ...]
        xyz_act = _xyz[_new_idx, ...]

        _visible_mask = visible_mask & update_new_idx
        _intersection = new_idx[_visible_mask]

        scaling_visible = _scaling[_intersection, ...]
        opacity_visible = _opacity[_intersection, ...]
        xyz_visible = _xyz[_intersection, ...]

        act_vol_sig = scaling_act.prod(dim=1, keepdim=True) * opacity_act
        visible_vol_sig = scaling_visible.prod(dim=1, keepdim=True) * opacity_visible

    # print(f"[{j}th camera] all activations / visible_count count: {new_idx.shape[0]} / {visible_count}")
    # print(f"[{j}th camera] volume: {visible_vol_sig.sum() / act_vol_sig.sum()}")

        vol_sig_ratio = visible_vol_sig.sum() / act_vol_sig.sum()
        xyz_ratio = xyz_visible.shape[0] / xyz_act.shape[0]

        total_vol_sig_ratio += vol_sig_ratio
        total_xyz_ratio += xyz_ratio

    return total_vol_sig_ratio, total_xyz_ratio, visible_count


def extract_boundary(mask, thickness=5, keep_white_region=False):
    # mask: (H, W)
    if mask.dtype == torch.bool:
        mask_f = mask.float()
    else:
        mask_f = mask

    assert mask.dim() == 2

    m = mask.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    pad = thickness // 2

    # erosion (min-pool == 1 - max-pool(1-x))
    eroded = 1 - F.max_pool2d(1 - m, kernel_size=thickness,
                                stride=1, padding=pad)

    # 원래 mask에서 erosion을 빼면 안쪽 boundary만 남음
    boundary = (m - eroded).clamp(min=0.0)

    boundary = boundary[0, 0]  # (H, W)

    H, W = mask.shape

    rgb = torch.zeros(3, H, W, dtype=torch.float32, device=mask.device)

    if keep_white_region:
        # 전체 영역 흰색으로 채우기
        rgb[0] = mask_f
        rgb[1] = mask_f
        rgb[2] = mask_f

    # boundary는 빨간색(1,0,0)으로 강조
    idx = boundary > 0
    rgb[0, idx] = 1.0  # R
    rgb[1, idx] = 0.0  # G
    rgb[2, idx] = 0.0  # B

    return rgb


def extract_outer_boundary_ver1(mask, threshold=0.5, thickness=5):
    assert mask.dim() == 2

    # 1. binary mask로 만들기
    if mask.dtype == torch.bool:
        mask_bin = mask
    else:
        mask_bin = mask > threshold

    # 2. hole 채우기 (내부 구멍 제거해서 바깥 외곽선만 남도록)
    filled_np = binary_fill_holes(mask_bin.cpu().numpy())  # (H, W) bool
    filled = torch.from_numpy(filled_np.astype(np.float32)).to(mask.device)  # (H, W), 0/1

    # 3. filled를 기준으로 erosion 수행
    m = filled.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    pad = thickness // 2

    # erosion: min-pool == 1 - max_pool2d(1 - m)
    eroded = 1 - F.max_pool2d(1 - m, kernel_size=thickness,
                              stride=1, padding=pad)

    # 4. 바깥쪽 boundary = filled - eroded
    boundary = (m - eroded).clamp(min=0.0)[0, 0]  # (H, W)

    H, W = mask.shape
    rgb = torch.zeros(3, H, W, dtype=torch.float32, device=mask.device)

    # 5. boundary를 빨간색으로만 표시
    idx = boundary > 0
    rgb[0, idx] = 1.0  # R
    rgb[1, idx] = 0.0  # G
    rgb[2, idx] = 0.0  # B

    return rgb

def _morph_close(mask_bool: torch.Tensor, k: int = 5) -> torch.Tensor:
    """
    mask_bool: (H, W) bool
    k: odd kernel size
    """
    assert mask_bool.dim() == 2
    assert k % 2 == 1

    m = mask_bool.float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    pad = k // 2

    # dilation
    dilated = F.max_pool2d(m, kernel_size=k, stride=1, padding=pad)
    # erosion: 1 - max_pool(1 - dilated)
    closed = 1 - F.max_pool2d(1 - dilated, kernel_size=k, stride=1, padding=pad)

    return (closed[0, 0] > 0.5)


def extract_outer_boundary_ver2(mask, threshold=0.5, thickness=5,
                           close_kernel=7, min_area=100):
    """
    mask: (H, W) bool or float tensor
    threshold: float mask일 때 foreground 기준
    thickness: boundary 두께 (odd 권장)
    close_kernel: closing용 kernel 크기 (odd, 커질수록 더 공격적으로 메움)
    min_area: 이 픽셀 수 이하的小 component는 제거
    return: (3, H, W) float RGB tensor (검은 배경 + 빨간 외곽선)
    """
    assert mask.dim() == 2
    assert thickness >= 1
    assert thickness % 2 == 1
    assert close_kernel % 2 == 1

    H, W = mask.shape

    # 1. binary mask
    if mask.dtype == torch.bool:
        mask_bin = mask
    else:
        mask_bin = mask > threshold

    # 2. morphological closing으로 작은 틈 메우기
    if close_kernel > 1:
        mask_bin = _morph_close(mask_bin, k=close_kernel)

    # 3. hole fill (안쪽 구멍 메우기)
    mask_np = mask_bin.cpu().numpy().astype(np.bool_)
    mask_np = binary_fill_holes(mask_np)

    # 4. largest component만 남기기 (작은 조각 제거)
    labeled, nlab = ndi.label(mask_np)
    if nlab > 0:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0  # background
        max_lab = sizes.argmax()
        clean_np = (labeled == max_lab)
    else:
        clean_np = mask_np

    # 너무 작은 경우 그냥 전부 0 처리
    if clean_np.sum() < min_area:
        clean_np[:] = False

    filled = torch.from_numpy(clean_np.astype(np.float32)).to(mask.device)  # (H, W)

    # 5. filled 기준으로 boundary 추출
    m = filled.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    pad = thickness // 2

    eroded = 1 - F.max_pool2d(1 - m,
                              kernel_size=thickness,
                              stride=1,
                              padding=pad)

    # max_pool padding 영향으로 커졌으면 crop
    eroded = eroded[:, :, :H, :W]

    boundary = (m - eroded).clamp(min=0.0)[0, 0]  # (H, W)

    # 6. RGB 빨간 라인
    rgb = torch.zeros(3, H, W, dtype=torch.float32, device=mask.device)
    idx = boundary > 0
    rgb[0, idx] = 1.0

    return rgb

def extract_outer_boundary(mask,
                           threshold=0.5,
                           thickness=5,
                           close_kernel=7,
                           min_area=100,
                           keep_largest_only=False):
    """
    여러 물체가 있는 binary mask에서:
      - 각 물체 내부 hole은 메우고
      - 작은 component는 제거하고
      - 각 물체의 바깥 boundary를 빨간색으로 표시

    mask: (H, W) bool or float tensor
    """
    assert mask.dim() == 2
    assert thickness % 2 == 1
    if close_kernel is not None:
        assert close_kernel % 2 == 1

    H, W = mask.shape

    # 1. binary mask
    if mask.dtype == torch.bool:
        mask_bin = mask
    else:
        mask_bin = mask > threshold

    # 2. morphological closing (옵션, 경계 살짝 메우기)
    if close_kernel is not None and close_kernel > 1:
        m = mask_bin.float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        pad = close_kernel // 2
        # dilation
        dil = F.max_pool2d(m, kernel_size=close_kernel, stride=1, padding=pad)
        # erosion
        clo = 1 - F.max_pool2d(1 - dil, kernel_size=close_kernel, stride=1, padding=pad)
        mask_bin = (clo[0, 0] > 0.5)

    # 3. hole fill (각 component 내부 구멍 메우기)
    mask_np = mask_bin.cpu().numpy().astype(np.bool_)
    mask_np = ndi.binary_fill_holes(mask_np)

    # 4. connected components
    labeled, nlab = ndi.label(mask_np)

    #   4-1. 작은 component 제거, 여러 개 남김
    keep = np.zeros_like(mask_np, dtype=bool)
    if nlab > 0:
        areas = np.bincount(labeled.ravel())
        for lab in range(1, nlab + 1):
            if areas[lab] >= min_area:
                keep |= (labeled == lab)

    #   4-2. 옵션: 가장 큰 것만 쓰고 싶을 때
    if keep_largest_only and nlab > 0:
        areas = np.bincount(labeled.ravel())
        areas[0] = 0
        max_lab = areas.argmax()
        keep = (labeled == max_lab)

    filled = torch.from_numpy(keep.astype(np.float32)).to(mask.device)  # (H, W)

    # 5. boundary 추출 (모든 남은 물체에 대해 동시에)
    m = filled.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    pad = thickness // 2

    eroded = 1 - F.max_pool2d(1 - m,
                              kernel_size=thickness,
                              stride=1,
                              padding=pad)
    eroded = eroded[:, :, :H, :W]

    boundary = (m - eroded).clamp(min=0.0)[0, 0]  # (H, W)

    # 6. RGB 빨간 경계
    rgb = torch.zeros(3, H, W, dtype=torch.float32, device=mask.device)
    idx = boundary > 0
    rgb[0, idx] = 1.0

    return rgb


def render_set(views, gaussians, pipeline, background, args, label, save_folder="images", save_cams=False):
    render_path = os.path.join(args.save_dir, args.question_id, save_folder)

    if save_cams:
        cam_path = os.path.join(args.save_dir, args.question_id, "cams")
        cam_ids = list(views.keys())

        cam_save_name = os.path.join(cam_path, "cam_ids.json")
        cam_save_list = []

        _views = list(views.values())
        
        for idx, view in enumerate(tqdm(_views, desc="Rendering progress")):
            output = render(view, gaussians, pipeline, background, args)

            rendering = output["render"]
            
            _label = label.replace(" ", "_")
            
            img_save_name = f"{_label}_{idx:05d}.png"
            torchvision.utils.save_image(rendering, os.path.join(render_path, img_save_name))

            # cam_save_list.append({"cam_id": cam_ids[idx], "cam": view, "image_name": img_save_name})
            cam_save_list.append({"cam_id": cam_ids[idx], "image_name": img_save_name})
            with open(cam_save_name, "w") as f:
                json.dump(cam_save_list, f, indent=2)
        
        with open(cam_save_name, "w") as f:
            json.dump(cam_save_list, f, indent=2)

    else:
        for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
            output = render(view, gaussians, pipeline, background, args)

            rendering = output["render"]
            
            _label = label.replace(" ", "_")
            torchvision.utils.save_image(rendering, os.path.join(render_path, f"{_label}_{idx:05d}.png"))


def render_visual_set(views, gaussians, _gaussians, pipeline, background, args, label, save_folder="images"):
    render_path = os.path.join(args.save_dir, args.question_id, save_folder)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):        
        output = render(view, gaussians, pipeline, background, args)
        rendering = output["render"]

        output_mask = render(view, _gaussians, pipeline, background, args)
        rendering_mask = output_mask["render"]

        boundary = extract_outer_boundary(
            rendering_mask[0],
            threshold=0.5,
            thickness=11,
            close_kernel=151,   # 경계 많이 끊겨 있으면 키워보세요
            # close_kernel=11,   # 경계 많이 끊겨 있으면 키워보세요
            min_area=500       # 작은 잡다한 blob 날리기
        )

        # boundary = extract_outer_boundary_ver1(
        #     rendering_mask[0],
        #     threshold=0.5,
        #     thickness=11,
        # )

        boundary_mask = (boundary[0] > 0.5)

        _rendering = rendering.clone()
        _rendering[:, boundary_mask] = torch.tensor(
            [1.0, 0.0, 0.0], device=rendering.device
        ).unsqueeze(1)  # (3,1) -> broadcast

        
        _label = label.replace(" ", "_")
        torchvision.utils.save_image(_rendering, os.path.join(render_path, f"{_label}_{idx:05d}.png"))


def render_perturb_all_set(views, gaussians, pipeline, background, args, label, save_folder="images", save_cams=False):
    render_path = os.path.join(args.save_dir, args.question_id, save_folder)

    if save_cams:
        cam_path = os.path.join(args.save_dir, args.question_id, "cams")
        # cam_ids = list(views.keys())
        cam_save_name = os.path.join(cam_path, "novel_cam_ids.json")
        cam_save_list = []

        # _views = list(views.values())

        for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
            for v in view:
                id = list(v.keys())[0]
                novel_view = list(v.values())[0]
                novel_id = int(str(id).split(".")[-1])

                output = render(novel_view, gaussians, pipeline, background, args)
                rendering = output["render"]
                _label = label.replace(" ", "_")
                img_save_name = f"{_label}_{idx:05d}_{novel_id:02d}.png"
                torchvision.utils.save_image(rendering, os.path.join(render_path, img_save_name))
                
                np.save(os.path.join(cam_path, f"{id}.npy"), novel_view, allow_pickle=True)

                cam_save_list.append({"cam_id": id, "image_name": img_save_name})
                with open(cam_save_name, "w") as f:
                    json.dump(cam_save_list, f, indent=2)


    else:
        for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
            for v in view:
                id = list(v.keys())[0]
                novel_view = list(v.values())[0]
                novel_id = int(str(id).split(".")[-1])

                output = render(novel_view, gaussians, pipeline, background, args)
                rendering = output["render"]
                _label = label.replace(" ", "_")
                torchvision.utils.save_image(rendering, os.path.join(render_path, f"{_label}_{idx:05d}_{novel_id:02d}.png"))



def render_act_set(cluster_idx, camera_idx, view, gaussians, pipeline, background, args, label, save_folder="masks", save_image=True):
    render_path = os.path.join(args.save_dir, args.question_id, save_folder)

    # for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
    output = render(view, gaussians, pipeline, background, args)

    rendering = output["render"]
    
    _label = label.replace(" ", "_")
    if save_image:
        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{_label}_{cluster_idx}_{camera_idx:05d}.png"))

    return rendering


def render_set_test(views, gaussians, pipeline, background, args, label, save_folder="images"):
    render_path = os.path.join("test_novel")
    os.makedirs(render_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        output = render(view, gaussians, pipeline, background, args)

        rendering = output["render"]
        
        _label = label.replace(" ", "_")
        torchvision.utils.save_image(rendering, os.path.join(render_path, f"{_label}_{idx:05d}.png"))


def cam_interp(cams, num_out, device, pos_mode="cubic"):
    ### camera interpolation
    # pos_mode = "cubic"
    
    # cams = scene.getTrainCameras()
    for c in cams:
        R_stack = np.stack([np.transpose(c.R) for c in cams], axis=0)  # (N, 3, 3), w2c
        T_stack = np.stack([c.T for c in cams])  # (N, 3)  # w2c

    R_c2w = np.transpose(R_stack, (0, 2, 1))
    T_c2w = -np.einsum('nij, nj->ni', R_c2w, T_stack)

    N = R_stack.shape[0]
    
    t_key = np.arange(N, dtype=np.float64)
    t_new = np.linspace(0, N - 1, num_out, dtype=np.float64)

    rot_key = R.from_matrix(R_c2w)
    slerp = Slerp(t_key, rot_key)
    rot_new = slerp(t_new).as_matrix()

    if pos_mode == "linear" or N < 3:
        pos_new = np.zeros((num_out, 3), dtype=np.float64)
        for d in range(3):
            pos_new[:, d] = np.interp(t_new, t_key, T_c2w[:, d])
    else:  # cubic
        pos_new = np.zeros((num_out, 3), dtype=np.float64)
        for d in range(3):
            cs = CubicSpline(t_key, T_c2w[:, d])
            pos_new[:, d] = cs(t_new)
    
    R_w2c = np.transpose(rot_new, (0, 2, 1))
    T_w2c = -np.einsum('nij, nj->ni', R_w2c, pos_new)

    R_w2c = np.transpose(R_w2c, (0, 2, 1))

    new_cams = []
    for i in range(num_out):
        new_cams.append(
            NovelCamera(colmap_id=i, R=R_w2c[i], T=T_w2c[i], 
                FoVx=cams[0].FoVx, FoVy=cams[0].FoVy, 
                uid=i, 
                image_height=cams[0].image_height, image_width=cams[0].image_width,
                intrinsics=cams[0].intrinsics,
                data_device=device,
            )
        )
    
    return new_cams


def look_at_c2w(cam_pos, target, up=np.array([0,1,0], dtype=np.float64)):
    f = target - cam_pos; f /= (np.linalg.norm(f)+1e-8)
    # up과 거의 평행이면 대체 up
    if abs(np.dot(f, up)) > 0.999: up = np.array([0,0,1], dtype=np.float64)
    r = np.cross(up, f); r /= (np.linalg.norm(r)+1e-8)
    u = np.cross(f, r)
    return np.stack([r, u, f], axis=1)  # C2W: [right, up, forward]

def rot_axis(axis, ang_rad):
    axis = axis/(np.linalg.norm(axis)+1e-8)
    return R.from_rotvec(axis*ang_rad).as_matrix()


# newly set rotation to see the center of activations
def cam_simple_perturb(cam, cluster_center, device):
    R = np.transpose(cam.R)
    T = cam.T

    R_c2w = np.transpose(R)
    T_c2w = -np.einsum('ij, j->i', R_c2w, T)

    tilt_deg = 0.0
    zoom_ratio = 1.0
    
    world_up = np.array([0,0,-1], dtype=np.float64)

    base = look_at_c2w(T_c2w, cluster_center, world_up)
    right = base[:, 0]

    rel = T_c2w - cluster_center
    dist = np.linalg.norm(rel)
    rel_dir = rel / (dist + 1e-8)
    rel_tilt = rot_axis(right, np.deg2rad(tilt_deg)) @ rel_dir
    new_pos = cluster_center + rel_tilt * (dist * zoom_ratio)

    new_rot = look_at_c2w(new_pos, cluster_center, world_up)

    R_new_w2c = new_rot.T
    T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)

    R_new_w2c = R_new_w2c.T
    
    i = 0
    new_cam = NovelCamera(colmap_id=i, R=R_new_w2c, T=T_new_w2c, 
        FoVx=cam.FoVx, FoVy=cam.FoVy, 
        uid=i, 
        image_height=cam.image_height, image_width=cam.image_width,
        intrinsics=cam.intrinsics,
        data_device=device,
    )
    
    return new_cam


# keep original rotation direction
def cam_simple_ver2_perturb(cam, cluster_center, tilt_deg, zoom_ratio, device):
    _R = np.transpose(cam.R)
    _T = cam.T

    R_c2w = np.transpose(_R)
    T_c2w = -np.einsum('ij, j->i', R_c2w, _T)

    # tilt_deg = 0.0
    # zoom_ratio = 1.0

    rel = T_c2w - cluster_center
    dist = np.linalg.norm(rel)
    rel_dir = rel / (dist + 1e-8)

    right_axis = R_c2w[:, 0]  # 카메라의 right축 (+X)
    tilt_rot = R.from_rotvec(right_axis * np.deg2rad(tilt_deg)).as_matrix()
    rel_tilt = tilt_rot @ rel_dir

    new_pos = cluster_center + rel_tilt * (dist * zoom_ratio)

    ### tilt slightly
    # R_new_c2w = tilt_rot @ R_c2w
    # R_new_w2c = R_new_c2w.T

    ### keep original rotation
    R_new_w2c = R_c2w.T

    T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)

    R_new_w2c = R_new_w2c.T
    
    i = 0
    new_cam = NovelCamera(colmap_id=i, R=R_new_w2c, T=T_new_w2c, 
        FoVx=cam.FoVx, FoVy=cam.FoVy, 
        uid=i, 
        image_height=cam.image_height, image_width=cam.image_width,
        intrinsics=cam.intrinsics,
        data_device=device,
    )
    
    return new_cam


def cam_perturb(cam, cluster_center, target_deg, zoom_ratio, device):
    _R = np.transpose(cam.R)
    _T = cam.T

    R_c2w = np.transpose(_R)
    T_c2w = -np.einsum('ij, j->i', R_c2w, _T)

    # target_deg = 10.0  # pitch (up/down), yaw (left/right)
    # zoom_ratio = 0.2

    rel = T_c2w - cluster_center
    dist = np.linalg.norm(rel)
    rel_dir = rel / (dist + 1e-8)

    rots = []
    poses = []
    
    # left, right
    for i in range(2):  
        sign = 1 if i % 2 == 0 else -1
        up_axis = R_c2w[:, 1]  # 카메라의 up 축
        pan_rot = R.from_rotvec(up_axis * np.deg2rad(sign * target_deg)).as_matrix()
        rel_rot = pan_rot @ rel_dir
        new_pos = cluster_center + rel_rot * (dist * 1)
        
        rots.append(pan_rot)
        poses.append(new_pos)

    # up, down
    for i in range(2):  
        sign = 1 if i % 2 == 0 else -1
        right_axis = R_c2w[:, 0]  # 카메라의 right축 (+X)
        tilt_rot = R.from_rotvec(right_axis * np.deg2rad(sign * target_deg)).as_matrix()
        rel_rot = tilt_rot @ rel_dir
        new_pos = cluster_center + rel_rot * (dist * 1)
        
        rots.append(tilt_rot)
        poses.append(new_pos)

    # R_new_c2w = tilt_rot @ R_c2w
    # R_new_w2c = R_new_c2w.T

    new_cams = []
    j = 0
    for i in range(len(poses)):
        new_pos = poses[i]
        R_new_w2c = R_c2w.T
        T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)

        R_new_w2c = R_new_w2c.T   # for 3DGS save format
        
        new_cam = NovelCamera(colmap_id=j, R=R_new_w2c, T=T_new_w2c, 
            FoVx=cam.FoVx, FoVy=cam.FoVy, 
            uid=j, 
            image_height=cam.image_height, image_width=cam.image_width,
            intrinsics=cam.intrinsics,
            data_device=device,
        )
        new_cams.append(new_cam)
        j += 1
    
    # zoom in/out
    for i in range(2):
        if i == 0:
            new_pos = cluster_center + rel_dir * dist * (1 + zoom_ratio)
        elif i == 1:
            new_pos = cluster_center + rel_dir * dist * (1 - zoom_ratio)
        R_new_w2c = R_c2w.T
        T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)

        R_new_w2c = R_new_w2c.T   # for 3DGS save format

        new_cam = NovelCamera(colmap_id=j, R=R_new_w2c, T=T_new_w2c, 
            FoVx=cam.FoVx, FoVy=cam.FoVy, 
            uid=j, 
            image_height=cam.image_height, image_width=cam.image_width,
            intrinsics=cam.intrinsics,
            data_device=device,
        )
        new_cams.append(new_cam)
        j += 1
                        

    origin_cam = NovelCamera(colmap_id=j+1, R=cam.R, T=cam.T, 
        FoVx=cam.FoVx, FoVy=cam.FoVy, 
        uid=j+1, 
        image_height=cam.image_height, image_width=cam.image_width,
        intrinsics=cam.intrinsics,
        data_device=device,
    )

    new_cams.append(origin_cam)
    return new_cams


def cam_perturb_ver2(cam, cluster_center, target_deg, zoom_ratio, device):
    _R = np.transpose(cam.R)
    _T = cam.T

    R_c2w = np.transpose(_R)
    T_c2w = -np.einsum('ij, j->i', R_c2w, _T)

    # target_deg = 10.0  # pitch (up/down), yaw (left/right)
    # zoom_ratio = 0.2

    rel = T_c2w - cluster_center
    dist = np.linalg.norm(rel)
    rel_dir = rel / (dist + 1e-8)

    # camera -> center direction
    view_dir = -rel_dir

    new_cams = []    
    j = 0

    # left, right
    up_axis = R_c2w[:, 1]
    side_dir = np.cross(view_dir, up_axis)
    side_norm = np.linalg.norm(side_dir)
    if side_norm < 1e-8:
        side_dir = np.array([1.0, 0.0, 0.0])
    else:
        side_dir = side_dir / side_norm
    
    target_rad = np.deg2rad(target_deg)
    shift = dist * np.tan(target_rad)

    for i in range(2):  
        sign = 1 if i % 2 == 0 else -1
        new_pos = T_c2w + sign * shift * side_dir

        R_new_w2c = R_c2w.T
        T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)
        R_new_w2c = R_new_w2c.T  # for 3DGS save format

        new_cam = NovelCamera(colmap_id=j, R=R_new_w2c, T=T_new_w2c, 
            FoVx=cam.FoVx, FoVy=cam.FoVy, 
            uid=j, 
            image_height=cam.image_height, image_width=cam.image_width,
            intrinsics=cam.intrinsics,
            data_device=device,
        )

        new_cams.append(new_cam)
        j += 1

    # up, down
    up_proj = up_axis - np.dot(up_axis, view_dir) * view_dir
    up_norm = np.linalg.norm(up_proj)

    if up_norm < 1e-8:
        up_dir = np.cross(view_dir, side_dir)
        up_dir = up_dir / (np.linalg.norm(up_dir) + 1e-8)
    else:
        up_dir = up_proj / up_norm


    for i in range(2):
        sign = 1 if i % 2 == 0 else -1
        new_pos = T_c2w + sign * shift * up_dir

        R_new_w2c = R_c2w.T
        T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)
        R_new_w2c = R_new_w2c.T  # for 3DGS save format

        new_cam = NovelCamera(colmap_id=j, R=R_new_w2c, T=T_new_w2c, 
            FoVx=cam.FoVx, FoVy=cam.FoVy, 
            uid=j, 
            image_height=cam.image_height, image_width=cam.image_width,
            intrinsics=cam.intrinsics,
            data_device=device,
        )
        new_cams.append(new_cam)
        j += 1


    # zoom in/out
    for i in range(2):
        if i == 0:
            new_pos = cluster_center + rel_dir * dist * (1 + zoom_ratio)
        elif i == 1:
            new_pos = cluster_center + rel_dir * dist * (1 - zoom_ratio)
        R_new_w2c = R_c2w.T
        T_new_w2c = -np.einsum('ij, j->i', R_new_w2c, new_pos)

        R_new_w2c = R_new_w2c.T   # for 3DGS save format

        new_cam = NovelCamera(colmap_id=j, R=R_new_w2c, T=T_new_w2c, 
            FoVx=cam.FoVx, FoVy=cam.FoVy, 
            uid=j, 
            image_height=cam.image_height, image_width=cam.image_width,
            intrinsics=cam.intrinsics,
            data_device=device,
        )
        new_cams.append(new_cam)
        j += 1
                        

    origin_cam = NovelCamera(colmap_id=j+1, R=cam.R, T=cam.T, 
        FoVx=cam.FoVx, FoVy=cam.FoVy, 
        uid=j+1, 
        image_height=cam.image_height, image_width=cam.image_width,
        intrinsics=cam.intrinsics,
        data_device=device,
    )

    new_cams.append(origin_cam)
    return new_cams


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


def render_multi_all_sets(dataset : ModelParams, pipeline : PipelineParams, skip_train : bool, skip_test : bool, gaussians, scene, args, labels, clip_model, obj_classes, index, semantic_type):
    with torch.no_grad():
        start_time = time.time()

        render_path = os.path.join(args.save_dir, args.question_id, "images")
        makedirs(render_path, exist_ok=True)
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        features = gaussians._language_feature.clone().cuda()  # 전체 label 정보 걸려있는 Gaussians
        zero_mask = torch.all(features == -1, dim=-1)  # background 제거

        if semantic_type == "label":
            activation_features = torch.zeros((features.shape[0], 1), dtype=torch.int64).cuda()
            activation_features[~zero_mask] = features[~zero_mask]
                    
            classes = obj_classes.get_classes_arr()

            target_idxes = []
            # _labels = []

            for label in labels:
                target_idx = classes.index(label)
                _label = label.replace(" ", "_")

                target_idxes.append(target_idx)
                # _labels.append(label)
            
            label = "cluster"
            _label = "cluster"
            # NOTE: for all label activation
            # activation_threshold = torch.where(activation_features.squeeze() > 0)[0]

            # NOTE: for target label activation
            activation_threshold = torch.isin(activation_features.squeeze(), torch.tensor(target_idxes).to(device))
        
        elif semantic_type == "embedding":
            # activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()
            if args.search_version == "similarity":
                leaf_lang_feat = torch.from_numpy(index.sa_decode(features[~zero_mask].cpu().numpy())).to("cuda")
                activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()
                for label_index in range(len(labels)):
                    _activation_features = clip_model.get_activation(leaf_lang_feat, label_index)
                    activation_features[~zero_mask] = _activation_features

                label = "cluster"
                _label = "cluster"

                # activation_threshold = torch.where(activation_features.squeeze() > thr)[0]
                activation_threshold = (activation_features.squeeze() > args.thr)
            
            elif args.search_version == "pq_search":
                index.nprobe = index.nlist
                index.add_sa_codes(features[~zero_mask].detach().cpu().numpy())
                
                query_text_feats = clip_model.encode_text(labels, device)
                query_text_feats = F.normalize(query_text_feats, dim=1, p=2)
                
                # num_gaussians = gaussians.get_xyz.shape[0]
                # pred_bool = torch.zeros((num_gaussians, len(labels)), dtype=torch.bool, device="cuda")
                negative_text_features = torch.from_numpy(
                    np.load(args.negative_text_features)
                ).to(torch.float32)
                negative_text_features = F.normalize(negative_text_features, dim=1, p=2).to("cuda")

                activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()

                for label_index in range(len(labels)):
                    dist_pos, ids_pos = index.search(query_text_feats[label_index:label_index + 1].detach().cpu().numpy().astype(np.float32), index.ntotal)
                    dist_neg, ids_neg = index.search(negative_text_features.detach().cpu().numpy().astype(np.float32), index.ntotal)      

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

                    # mask = torch.zeros(num_gaussians, dtype=torch.bool, device="cuda")
                    # mask[~zero_mask] = (score >= args.thr)
                    
                    # activation_threshold = mask
                    # pred_bool[:, label_index] = mask

                label = "cluster"
                _label = "cluster"

                activation_threshold = (activation_features.squeeze() > args.thr)
        
        if args.vis_act:  # target label 모두 동일한 color로
            ############################################################
            # NOTE: if you want to no activation, disable below codes
            features_colormap = colormaps.apply_colormap(activation_features.float(), colormap_options=COLORMAP_OPTIONS)  # 각 label마다 colormap 설정
            features_colormap = (features_colormap.unsqueeze(1) - 0.5) / 0.28209479177387814
            
            gaussians._features_dc[activation_threshold] = features_colormap[activation_threshold]
            gaussians._features_rest[activation_threshold] = torch.zeros_like(gaussians._features_rest)[activation_threshold].cuda()
            ############################################################
        
        # print("=" * 20)
        print(f"[INFO] label: {label}")

        if len(activation_threshold) == 0:
            print("There is no available activations...")
            return

        if "hm3d" in args.source_path:
            dbscan_dist_thresh = args.hm3d_dbscan_dist_thresh
        elif "scannet" in args.source_path:
            dbscan_dist_thresh = args.scannet_dbscan_dist_thresh
        elif "scanrefer" in args.source_path:
            dbscan_dist_thresh = args.scannet_dbscan_dist_thresh
        
        
        if os.path.exists(args.timing_log):
            with open(args.timing_log, "r") as f:
                time_data = json.load(f)
        else:
            time_data = []
        
        save_dict = {}
        save_dict["scene_name"] = args.question_id

        cluster_start = time.perf_counter()

        new_clusters, new_idxes = dbscan_clustering(gaussians, activation_threshold, dbscan_dist_thresh)
        # new_clusters, new_idxes = ransac_sampling(gaussians, activation_threshold)
        

        cluster_end = time.perf_counter()
        cluster_elapsed = cluster_end - cluster_start

        save_dict["cluster"] = cluster_elapsed


        red = torch.tensor([1.0, 0.0, 0.0], device=device)
        red_sh = (red - 0.5) / Y00
        activation_threshold_index = activation_threshold.nonzero(as_tuple=True)[0]
        
        if args.save_drsplat:
            _gaussians_drsplat = copy.deepcopy(gaussians)

            _gaussians_drsplat._features_dc[activation_threshold_index] = red_sh.unsqueeze(0).expand(activation_threshold_index.shape[0], 1, -1)
            _gaussians_drsplat._features_rest[activation_threshold_index] = torch.zeros_like(_gaussians_drsplat._features_rest)[activation_threshold_index].cuda()

            np.save(os.path.join(args.save_dir, args.question_id, "gaussians_drsplat", "instance_all_indexes.npy"), activation_threshold_index.detach().cpu().numpy())
            # save_ply(_gaussians_drsplat, os.path.join(args.save_dir, args.question_id, "gaussians_drsplat", "instance_all.ply"))


        if args.vis_act_cluster:  # 동일한 하나의 label 안에서, 다른 cluster는 다른 color로
            ############################################################
            # NOTE: visualize clusters
            _gaussians_cluster = copy.deepcopy(gaussians)

            rgbs = []
            colors = glasbey_colors(100, device)

            for i, new_idx in enumerate(new_idxes):
                
                # rgb = torch.rand(3, device=device)
                rgb = colors[i].to(device)
                rgb_sh = (rgb - 0.5) / Y00
                _gaussians_cluster._features_dc[new_idx] = rgb_sh.unsqueeze(0).expand(new_idx.shape[0], 1, -1)
                _gaussians_cluster._features_rest[new_idx] = torch.zeros_like(_gaussians_cluster._features_rest)[new_idx].cuda()

                rgbs.append(rgb.detach().cpu().numpy())
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_2d", f"{_label}_legend.png"))
            ############################################################


        if args.act_count_2d or args.act_count_2d_3d or args.splatting:
            _gaussians = copy.deepcopy(gaussians)

            black_non_act = torch.tensor((0., 0., 0.), device=device)
            white_act = torch.tensor((1., 1., 1.), device=device)

            # black_non_act_sh = (black_non_act - 0.5) / Y00
            # white_act_sh = (white_act - 0.5) / Y00

            black_non_act_sh = ((black_non_act - 0.5) / Y00).view(1,1,3)
            white_act_sh = ((white_act - 0.5) / Y00).view(1,1,3)
            
            _gaussians._features_rest = torch.zeros_like(_gaussians._features_rest).cuda()

        # cam_distances = {i: {} for i in range(len(clusters))}
        cam_distances = {}

        _scaling = _gaussians.get_scaling
        _opacity = _gaussians.get_opacity
        _xyz = _gaussians.get_xyz
        
        
        novel_start = time.perf_counter()
        

        for i in range(len(new_clusters)):
            cluster = new_clusters[i]
            cluster_center = cluster.mean(axis=0)
            
            if args.act_count_2d or args.act_count_2d_3d or args.splatting:
                new_idx = new_idxes[i]

                # 매 fluster마다 activation 표시하기 위해서, 모두 black으로 칠함 -> 이후 해당 cluster index에 대해서만 white
                _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

            # print("=" * 20)
            cams = scene.getTrainCameras()
            # new_cams = cam_interp(cams)
            # render_set_test(new_cams, gaussians, pipeline, background, args, label)

            # i -> cluster number
            if i not in cam_distances:
                cam_distances[i] = []

            for j, cam in enumerate(cams):
                # 3D frustum check
                if args.act_count_2d_3d:
                    # 3D frustum
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                    # 2D pixel count
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=False)  # (C, H, W), 0~1, save_image -> in masks folders
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    # if len(binary.unique()) > 1:
                    #     pixel_act = True
                    # else:
                    #     pixel_act = False
                    #     continue
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue

                    pixel_count = rendering.sum()
                    
                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                elif args.act_count_3d:
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                # 2D act pixel count
                elif args.act_count_2d:
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=True)  # (C, H, W), 0~1
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue
                    
                    pixel_count = rendering.sum()

                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                # splatting version
                elif args.splatting:
                    render_pkg = count_render(cam, _gaussians, pipeline, background)

                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    # distance between activation and camera
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)


                if args.act_count_2d_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                        "pixel_count": pixel_count
                    })

                elif args.act_count_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                    })

                elif args.act_count_2d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        # "pixel_act": pixel_act,
                        "pixel_count": pixel_count,
                    })
                
                elif args.splatting:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })

        selected_cams = []
        for i, cam_list in cam_distances.items():  # cluster 마다 순회
            if args.act_count_2d_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_2d:
                # cam_list = sorted([x for x in cam_list if x['pixel_act']], key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.splatting:
                # cam_list = sorted(cam_list, key=lambda x: (-x["volume_ratio"], x["distance"], -x["visible_count"])) # volume_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]}) 
        
        final_cams = {}
        
        for cam_dict in selected_cams:
            for cam_id, cam_obj in cam_dict.items():
                final_cams[cam_id] = cam_obj

        if args.cam_perturb:
            new_cam_distances = {}

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)

                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                cam = list(cam_dict.values())[0]

                ### TODO: perturbation check
                # tilt_deg = 10.0
                # zoom_ratio = 0.0
                # cam_simple_ver2_perturb(cam, cluster_center, tilt_deg, zoom_ratio, device=args.data_device)
                new_cams = cam_perturb(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)
                new_cam_ids = [f"{cam_id}.{i}" for i in range(1, 7)] + [str(cam_id)]
                new_cam_ids = [float(id) for id in new_cam_ids]

                if i not in new_cam_distances:
                    new_cam_distances[i] = []
                
                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)
                    
                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })


            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                new_cam_list = sorted(new_cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                new_selected_cams.append({new_cam_list[0]["camera_id"]: new_cam_list[0]["camera"]}) 

            final_cams = {}
            
            for cam_dict in new_selected_cams:
                for cam_id, cam_obj in cam_dict.items():
                    final_cams[int(cam_id)] = cam_obj  # float -> int, truncate towward 0

        if args.cam_perturb_save_all:
            new_cam_distances = {}

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)

                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                cam = list(cam_dict.values())[0]

                ### TODO: perturbation check
                # tilt_deg = 10.0
                # zoom_ratio = 0.0
                # cam_simple_ver2_perturb(cam, cluster_center, tilt_deg, zoom_ratio, device=args.data_device)
                # new_cams = cam_perturb(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)  # FIXME: cam_perturb
                new_cams = cam_perturb_ver2(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)  # FIXME: cam_perturb
                new_cam_ids = [f"{cam_id}.{i}" for i in range(1, 7)] + [str(cam_id)]
                new_cam_ids = [float(id) for id in new_cam_ids]

                if i not in new_cam_distances:
                    new_cam_distances[i] = []
                
                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)
                    
                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })


            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                _new_selected_cams = []
                for new_cam in new_cam_list:
                    _new_selected_cams.append({new_cam["camera_id"]: new_cam["camera"]}) 
                new_selected_cams.append(_new_selected_cams)

            final_cams = new_selected_cams
            
            # for cam_dict in new_selected_cams:
            #     for cam_id, cam_obj in cam_dict.items():
            #         final_cams[int(cam_id)] = cam_obj  # float -> int, truncate towward 0


        if args.cam_interp:  # interpolation only works with args.splatting settings            
            new_cam_distances = {}
            cam_interp_multiple = 3

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)
                
                # 매 fluster마다 activation 표시하기 위해서, 모두 black으로 칠함 -> 이후 해당 cluster index에 대해서만 white
                _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white
                
                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                
                _start = max(0, cam_id - args.cam_interp_interval)
                _end = min(len(cams), cam_id + args.cam_interp_interval)
                new_cams = cams[_start:_end]
                _num_out = len(new_cams) * cam_interp_multiple
                
                new_cams = cam_interp(new_cams, num_out=len(new_cams) * cam_interp_multiple, device=args.data_device)

                new_cam_ids = np.linspace(_start, _end, _num_out)

                if i not in new_cam_distances:   # i -> cluster number
                    new_cam_distances[i] = []

                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })

                # render_set_test(new_cams, gaussians, pipeline, background, args, label)

            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                new_cam_list = sorted(new_cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                new_selected_cams.append({new_cam_list[0]["camera_id"]: new_cam_list[0]["camera"]}) 

            final_cams = {}
            
            for cam_dict in new_selected_cams:
                for cam_id, cam_obj in cam_dict.items():
                    final_cams[int(cam_id)] = cam_obj  # float -> int, truncate towward 0

        
        print(f"[INFO] The number of final cameras: {len(final_cams)}")

        if args.save_gaussians:
            assert isinstance(final_cams, dict), "save_gaussians expects final_cams to match cams/cam_ids.json ordering"

            activated_gaussian_xyz = gaussians.get_xyz[activation_threshold_index].detach().cpu().numpy()

            for i, cam in enumerate(final_cams.values()):
                _, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                inside = calcuate_is_in_frustum(activated_gaussian_xyz, planes_world, log=False)
                inside_mask = torch.from_numpy(inside).to(
                    device=activation_threshold_index.device,
                    dtype=torch.bool,
                )
                _new_idx = activation_threshold_index[inside_mask]

                np.save(
                    os.path.join(args.save_dir, args.question_id, "gaussians_frustum", f"instance_{i}_indexes.npy"),
                    _new_idx.detach().cpu().numpy(),
                )

        end_time = time.time()
        print(f'Running time : {end_time - start_time}')

        if args.vis_act_3d:
            print("[VISUALIZE] initialize to visualize the activation in 3D")
            # NOTE: ply version
            # ply_path = os.path.join(args.source_path, "points3d.ply")
            # points, colors = read_ply_file(ply_path)
            
            # NOTE: 3DGS version
            points = gaussians.get_xyz.detach().cpu().numpy()
            colors = np.tile(np.array((0.5, 0.5, 0.5)), (points.shape[0], 1))
          
            tgt_colors = glasbey_colors(100, "cpu")

            all_points = []
            all_colors = []

            rgbs = []

            all_points.append(points)
            all_colors.append(colors)

            # add activations
            for i, new_idx in enumerate(new_idxes):
                rgb = np.array(tgt_colors[i])
                ### FIXME
                # rgb = torch.tensor([0.0, 0.0, 0.0], device=device)
                rgb = np.zeros(3, dtype=np.float32)
                ###
                points_3dgs_instance = gaussians.get_xyz[new_idx].detach().cpu().numpy()
                colors_3dgs_instance = np.tile(rgb, (points_3dgs_instance.shape[0], 1))

                # points = np.concatenate([points, points_3dgs_instance], axis=0)
                # colors = np.concatenate([colors, colors_3dgs_instance], axis=0)

                all_points.append(points_3dgs_instance)
                all_colors.append(colors_3dgs_instance)

                rgbs.append(rgb)
            
            if args.scene_type == "hm3d":
                near = 0.2
                far = 0.5
            elif args.scene_type == "scannet":
                near = 0.1
                far = 0.2

            all_cameras = []

            for cam in scene.getTrainCameras():
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'k'))

            for i, cam in tqdm(enumerate(list(final_cams.values())), desc="3D visualization"):
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'r'))
                
                draw_frustum(frustum_world, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_edge_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_top_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_front_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=0, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_side_view.png"))
            
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_edge_view.png"))
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_top_view.png"))
            
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_legend.png"))

            print("[VISUALIZE] end to visualize the activation in 3D")


        if args.vis_act_cluster:
            save_folder = "images_2d"

            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(final_cams.values()), _gaussians_cluster, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
        
        else:
            save_folder = "images"
            
            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), gaussians, pipeline, background, args, label, save_folder)
                elif args.visual_prompt:
                    
                    _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                    
                    for i in range(len(new_idxes)):
                        new_idx = new_idxes[i]
                        _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

                    render_visual_set(list(final_cams.values()), gaussians, _gaussians, pipeline, background, args, label, save_folder)
                elif args.cam_perturb_save_all:
                    if args.save_camera:
                        render_perturb_all_set(final_cams, gaussians, pipeline, background, args, label, save_folder, save_cams=True)
                    else:
                        render_perturb_all_set(final_cams.values(), gaussians, pipeline, background, args, label, save_folder)
                else:
                    if args.save_camera:
                        render_set(final_cams, gaussians, pipeline, background, args, label, save_folder, save_cams=True)
                    else:
                        render_set(final_cams.values(), gaussians, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), gaussians, pipeline, background, args, label, save_folder)

        novel_end = time.perf_counter()
        novel_elapsed = novel_end - novel_start

        save_dict["novel"] = novel_elapsed
        time_data.append(save_dict)

        with open(args.timing_log, "w") as f:
            json.dump(time_data, f, indent=2)


def render_multi_label_sets(dataset : ModelParams, pipeline : PipelineParams, skip_train : bool, skip_test : bool, gaussians, scene, args, labels, clip_model, obj_classes):
    with torch.no_grad():
        start_time = time.time()
        
        pre_defined_ids = []
        if os.path.exists(args.timing_log):
            with open(args.timing_log, "r") as f:
                time_data = json.load(f)
                pre_defined_ids = [t['scene_name'] for t in time_data]
        else:
            time_data = [] 
        
        if args.question_id in pre_defined_ids:
            return

        render_path = os.path.join(args.save_dir, args.question_id, "images")
        makedirs(render_path, exist_ok=True)
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        features = gaussians._language_feature.clone().cuda()  # 전체 label 정보 걸려있는 Gaussians
        zero_mask = torch.all(features == -1, dim=-1)  # background 제거

        activation_features = torch.zeros((features.shape[0], 1), dtype=torch.int64).cuda()
        activation_features[~zero_mask] = features[~zero_mask]
                
        classes = obj_classes.get_classes_arr()

        target_idxes = []
        # _labels = []

        for label in labels:
            target_idx = classes.index(label)
            _label = label.replace(" ", "_")

            target_idxes.append(target_idx)
            # _labels.append(label)
        
        label = "cluster"
        _label = "cluster"
        # NOTE: for all label activation
        # activation_threshold = torch.where(activation_features.squeeze() > 0)[0]

        # NOTE: for target label activation
        # activation_threshold = torch.where(activation_features.squeeze() == target_idx)[0]  # target label에 대한 Gaussians만 선별
        # activation_threshold = (activation_features.squeeze() == target_idx) #
        activation_threshold = torch.isin(activation_features.squeeze(), torch.tensor(target_idxes).to(device))

    
        if args.vis_act:  # target label 모두 동일한 color로
            ############################################################
            # NOTE: if you want to no activation, disable below codes
            features_colormap = colormaps.apply_colormap(activation_features.float(), colormap_options=COLORMAP_OPTIONS)  # 각 label마다 colormap 설정
            features_colormap = (features_colormap.unsqueeze(1) - 0.5) / 0.28209479177387814
            
            gaussians._features_dc[activation_threshold] = features_colormap[activation_threshold]
            gaussians._features_rest[activation_threshold] = torch.zeros_like(gaussians._features_rest)[activation_threshold].cuda()
            ############################################################
        
        # print("=" * 20)
        print(f"[INFO] label: {label}")

        if len(activation_threshold) == 0:
            print("There is no available activations...")
            return

        if "hm3d" in args.source_path:
            dbscan_dist_thresh = args.hm3d_dbscan_dist_thresh
        elif "scannet" in args.source_path:
            dbscan_dist_thresh = args.scannet_dbscan_dist_thresh
        

        # pre_defined_ids = []
        #         time_data = json.load(f)
        #         pre_defined_ids = [t['scene_name'] for t in time_data]
        # else:
        #     time_data = [] 
        
        # if args.question_id in pre_defined_ids:
        #     return

        save_dict = {}
        save_dict["scene_name"] = args.question_id
        

        cluster_start = time.perf_counter()

        new_clusters, new_idxes = dbscan_clustering(gaussians, activation_threshold, dbscan_dist_thresh)
        # new_clusters, new_idxes = ransac_sampling(gaussians, activation_threshold)
        
        cluster_end = time.perf_counter()
        cluster_elapsed = cluster_end - cluster_start
        save_dict["cluster"] = cluster_elapsed


        if args.vis_act_cluster:  # 동일한 하나의 label 안에서, 다른 cluster는 다른 color로
            ############################################################
            # NOTE: visualize clusters
            _gaussians_cluster = copy.deepcopy(gaussians)

            rgbs = []
            colors = glasbey_colors(100, device)

            for i, new_idx in enumerate(new_idxes):
                
                # rgb = torch.rand(3, device=device)
                rgb = colors[i].to(device)
                rgb_sh = (rgb - 0.5) / Y00
                _gaussians_cluster._features_dc[new_idx] = rgb_sh.unsqueeze(0).expand(new_idx.shape[0], 1, -1)
                _gaussians_cluster._features_rest[new_idx] = torch.zeros_like(_gaussians_cluster._features_rest)[new_idx].cuda()

                rgbs.append(rgb.detach().cpu().numpy())
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_2d", f"{_label}_legend.png"))
            ############################################################


        if args.act_count_2d or args.act_count_2d_3d or args.splatting:
            _gaussians = copy.deepcopy(gaussians)

            black_non_act = torch.tensor((0., 0., 0.), device=device)
            white_act = torch.tensor((1., 1., 1.), device=device)

            # black_non_act_sh = (black_non_act - 0.5) / Y00
            # white_act_sh = (white_act - 0.5) / Y00

            black_non_act_sh = ((black_non_act - 0.5) / Y00).view(1,1,3)
            white_act_sh = ((white_act - 0.5) / Y00).view(1,1,3)
            
            _gaussians._features_rest = torch.zeros_like(_gaussians._features_rest).cuda()

        # cam_distances = {i: {} for i in range(len(clusters))}
        cam_distances = {}

        _scaling = _gaussians.get_scaling
        _opacity = _gaussians.get_opacity
        _xyz = _gaussians.get_xyz
        
        novel_start = time.perf_counter()

        for i in range(len(new_clusters)):
            cluster = new_clusters[i]
            cluster_center = cluster.mean(axis=0)
            
            if args.act_count_2d or args.act_count_2d_3d or args.splatting:
                new_idx = new_idxes[i]

                # 매 fluster마다 activation 표시하기 위해서, 모두 black으로 칠함 -> 이후 해당 cluster index에 대해서만 white
                _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

            # print("=" * 20)
            cams = scene.getTrainCameras()
            # new_cams = cam_interp(cams)
            # render_set_test(new_cams, gaussians, pipeline, background, args, label)

            # i -> cluster number
            if i not in cam_distances:
                cam_distances[i] = []

            for j, cam in enumerate(cams):
                # 3D frustum check
                if args.act_count_2d_3d:
                    # 3D frustum
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                    # 2D pixel count
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=False)  # (C, H, W), 0~1, save_image -> in masks folders
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    # if len(binary.unique()) > 1:
                    #     pixel_act = True
                    # else:
                    #     pixel_act = False
                    #     continue
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue

                    pixel_count = rendering.sum()
                    
                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                elif args.act_count_3d:
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                # 2D act pixel count
                elif args.act_count_2d:
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=True)  # (C, H, W), 0~1
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue
                    
                    pixel_count = rendering.sum()

                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                # splatting version
                elif args.splatting:
                    render_pkg = count_render(cam, _gaussians, pipeline, background)

                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    # distance between activation and camera
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)


                if args.act_count_2d_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                        "pixel_count": pixel_count
                    })

                elif args.act_count_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                    })

                elif args.act_count_2d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        # "pixel_act": pixel_act,
                        "pixel_count": pixel_count,
                    })
                
                elif args.splatting:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })

        selected_cams = []
        for i, cam_list in cam_distances.items():  # cluster 마다 순회
            if args.act_count_2d_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_2d:
                # cam_list = sorted([x for x in cam_list if x['pixel_act']], key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.splatting:
                # cam_list = sorted(cam_list, key=lambda x: (-x["volume_ratio"], x["distance"], -x["visible_count"])) # volume_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]}) 
        
        final_cams = {}
        
        for cam_dict in selected_cams:
            for cam_id, cam_obj in cam_dict.items():
                final_cams[cam_id] = cam_obj

        if args.cam_perturb:
            new_cam_distances = {}

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)

                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                cam = list(cam_dict.values())[0]

                ### TODO: perturbation check
                # tilt_deg = 10.0
                # zoom_ratio = 0.0
                # cam_simple_ver2_perturb(cam, cluster_center, tilt_deg, zoom_ratio, device=args.data_device)
                new_cams = cam_perturb(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)
                new_cam_ids = [f"{cam_id}.{i}" for i in range(1, 7)] + [str(cam_id)]
                new_cam_ids = [float(id) for id in new_cam_ids]

                if i not in new_cam_distances:
                    new_cam_distances[i] = []
                
                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)
                    
                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })


            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                new_cam_list = sorted(new_cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                new_selected_cams.append({new_cam_list[0]["camera_id"]: new_cam_list[0]["camera"]}) 

            final_cams = {}
            
            for cam_dict in new_selected_cams:
                for cam_id, cam_obj in cam_dict.items():
                    final_cams[int(cam_id)] = cam_obj  # float -> int, truncate towward 0

        if args.cam_perturb_save_all:
            new_cam_distances = {}

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)

                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                cam = list(cam_dict.values())[0]

                ### TODO: perturbation check
                # tilt_deg = 10.0
                # zoom_ratio = 0.0
                # cam_simple_ver2_perturb(cam, cluster_center, tilt_deg, zoom_ratio, device=args.data_device)
                # new_cams = cam_perturb(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)  # FIXME: cam_perturb
                new_cams = cam_perturb_ver2(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)  # FIXME: cam_perturb
                new_cam_ids = [f"{cam_id}.{i}" for i in range(1, 7)] + [str(cam_id)]
                new_cam_ids = [float(id) for id in new_cam_ids]

                if i not in new_cam_distances:
                    new_cam_distances[i] = []
                
                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)
                    
                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })


            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                _new_selected_cams = []
                for new_cam in new_cam_list:
                    _new_selected_cams.append({new_cam["camera_id"]: new_cam["camera"]}) 
                new_selected_cams.append(_new_selected_cams)

            final_cams = new_selected_cams
            
            # for cam_dict in new_selected_cams:
            #     for cam_id, cam_obj in cam_dict.items():
            #         final_cams[int(cam_id)] = cam_obj  # float -> int, truncate towward 0


        if args.cam_interp:  # interpolation only works with args.splatting settings            
            new_cam_distances = {}
            cam_interp_multiple = 3

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)
                
                # 매 fluster마다 activation 표시하기 위해서, 모두 black으로 칠함 -> 이후 해당 cluster index에 대해서만 white
                _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white
                
                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                
                _start = max(0, cam_id - args.cam_interp_interval)
                _end = min(len(cams), cam_id + args.cam_interp_interval)
                new_cams = cams[_start:_end]
                _num_out = len(new_cams) * cam_interp_multiple
                
                new_cams = cam_interp(new_cams, num_out=len(new_cams) * cam_interp_multiple, device=args.data_device)

                new_cam_ids = np.linspace(_start, _end, _num_out)

                if i not in new_cam_distances:   # i -> cluster number
                    new_cam_distances[i] = []

                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })

                # render_set_test(new_cams, gaussians, pipeline, background, args, label)

            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                new_cam_list = sorted(new_cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                new_selected_cams.append({new_cam_list[0]["camera_id"]: new_cam_list[0]["camera"]}) 

            final_cams = {}
            
            for cam_dict in new_selected_cams:
                for cam_id, cam_obj in cam_dict.items():
                    final_cams[int(cam_id)] = cam_obj  # float -> int, truncate towward 0

        
        print(f"[INFO] The number of final cameras: {len(final_cams)}")

        end_time = time.time()
        print(f'Running time : {end_time - start_time}')

        if args.vis_act_3d:
            print("[VISUALIZE] initialize to visualize the activation in 3D")
            # NOTE: ply version
            # ply_path = os.path.join(args.source_path, "points3d.ply")
            # points, colors = read_ply_file(ply_path)
            
            # NOTE: 3DGS version
            points = gaussians.get_xyz.detach().cpu().numpy()
            colors = np.tile(np.array((0.5, 0.5, 0.5)), (points.shape[0], 1))
          
            tgt_colors = glasbey_colors(100, "cpu")

            all_points = []
            all_colors = []

            rgbs = []

            all_points.append(points)
            all_colors.append(colors)

            # add activations
            for i, new_idx in enumerate(new_idxes):
                rgb = np.array(tgt_colors[i])
                ### FIXME
                # rgb = torch.tensor([0.0, 0.0, 0.0], device=device)
                rgb = np.zeros(3, dtype=np.float32)
                ###
                points_3dgs_instance = gaussians.get_xyz[new_idx].detach().cpu().numpy()
                colors_3dgs_instance = np.tile(rgb, (points_3dgs_instance.shape[0], 1))

                # points = np.concatenate([points, points_3dgs_instance], axis=0)
                # colors = np.concatenate([colors, colors_3dgs_instance], axis=0)

                all_points.append(points_3dgs_instance)
                all_colors.append(colors_3dgs_instance)

                rgbs.append(rgb)
            
            if args.scene_type == "hm3d":
                near = 0.2
                far = 0.5
            elif args.scene_type == "scannet":
                near = 0.1
                far = 0.2

            all_cameras = []

            for cam in scene.getTrainCameras():
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'k'))

            for i, cam in tqdm(enumerate(list(final_cams.values())), desc="3D visualization"):
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'r'))
                
                draw_frustum(frustum_world, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_edge_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_top_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_front_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=0, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_side_view.png"))
            
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_edge_view.png"))
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_top_view.png"))
            
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_legend.png"))

            print("[VISUALIZE] end to visualize the activation in 3D")


        if args.vis_act_cluster:
            save_folder = "images_2d"

            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(final_cams.values()), _gaussians_cluster, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
        
        else:
            save_folder = "images"
            
            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), gaussians, pipeline, background, args, label, save_folder)
                elif args.visual_prompt:
                    
                    _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                    
                    for i in range(len(new_idxes)):
                        new_idx = new_idxes[i]
                        _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

                    render_visual_set(list(final_cams.values()), gaussians, _gaussians, pipeline, background, args, label, save_folder)
                elif args.cam_perturb_save_all:
                    render_perturb_all_set(final_cams, gaussians, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(final_cams.values()), gaussians, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), gaussians, pipeline, background, args, label, save_folder)

        novel_end = time.perf_counter()
        novel_elapsed = novel_end - novel_start

        save_dict["novel"] = novel_elapsed
        time_data.append(save_dict)

        with open(args.timing_log, "w") as f:
            json.dump(time_data, f, indent=2)


def render_merge_label_sets(dataset : ModelParams, pipeline : PipelineParams, skip_train : bool, skip_test : bool, gaussians, scene, args, labels, clip_model, obj_classes):
    with torch.no_grad():
        start_time = time.time()

        render_path = os.path.join(args.save_dir, args.question_id, "images")
        makedirs(render_path, exist_ok=True)
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        features = gaussians._language_feature.clone().cuda()  # 전체 label 정보 걸려있는 Gaussians
        zero_mask = torch.all(features == -1, dim=-1)  # background 제거

        activation_features = torch.zeros((features.shape[0], 1), dtype=torch.int64).cuda()
        activation_features[~zero_mask] = features[~zero_mask]
                
        classes = obj_classes.get_classes_arr()

        target_idxes = []
        # _labels = []

        _new_clusters = []
        _new_idxes = []
        _new_labels = []

        if "hm3d" in args.source_path:
            dbscan_dist_thresh = args.hm3d_dbscan_dist_thresh
        elif "scannet" in args.source_path:
            dbscan_dist_thresh = args.scannet_dbscan_dist_thresh

        for label in labels:
            target_idx = classes.index(label)
            _label = label.replace(" ", "_")
            
            _activation_threshold = (activation_features.squeeze() == target_idx)
            _clusters, _idxes = dbscan_clustering(gaussians, _activation_threshold, dbscan_dist_thresh)
            
            _new_clusters.extend(_clusters)
            _new_idxes.extend(_idxes)
            _new_labels.extend([label] * len(_clusters))
            
            target_idxes.append(target_idx)
            # _labels.append(label)

        num_gaussians = gaussians.get_xyz.shape[0]
        new_clusters, new_idxes, gaussian_labels = dbscan_merge(_new_clusters, _new_idxes, _new_labels, num_gaussians, args.merge_dist_thresh)
        

        label = "cluster"
        _label = "cluster"
        # NOTE: for all label activation
        # activation_threshold = torch.where(activation_features.squeeze() > 0)[0]

        # NOTE: for target label activation
        # activation_threshold = torch.where(activation_features.squeeze() == target_idx)[0]  # target label에 대한 Gaussians만 선별
        # activation_threshold = (activation_features.squeeze() == target_idx) #
        activation_threshold = torch.isin(activation_features.squeeze(), torch.tensor(target_idxes).to(device))

    
        if args.vis_act:  # target label 모두 동일한 color로
            ############################################################
            # NOTE: if you want to no activation, disable below codes
            features_colormap = colormaps.apply_colormap(activation_features.float(), colormap_options=COLORMAP_OPTIONS)  # 각 label마다 colormap 설정
            features_colormap = (features_colormap.unsqueeze(1) - 0.5) / 0.28209479177387814
            
            gaussians._features_dc[activation_threshold] = features_colormap[activation_threshold]
            gaussians._features_rest[activation_threshold] = torch.zeros_like(gaussians._features_rest)[activation_threshold].cuda()
            ############################################################
        
        # print("=" * 20)
        print(f"[INFO] label: {label}")

        if len(activation_threshold) == 0:
            print("There is no available activations...")
            return

        # new_clusters, new_idxes = dbscan_clustering(gaussians, activation_threshold)
        # new_clusters, new_idxes = ransac_sampling(gaussians, activation_threshold)

        if args.vis_act_cluster:  # 동일한 하나의 label 안에서, 다른 cluster는 다른 color로
            ############################################################
            # NOTE: visualize clusters
            _gaussians_cluster = copy.deepcopy(gaussians)

            rgbs = []
            colors = glasbey_colors(100, device)

            for i, new_idx in enumerate(new_idxes):
                
                # rgb = torch.rand(3, device=device)
                rgb = colors[i].to(device)
                rgb_sh = (rgb - 0.5) / Y00
                _gaussians_cluster._features_dc[new_idx] = rgb_sh.unsqueeze(0).expand(new_idx.shape[0], 1, -1)
                _gaussians_cluster._features_rest[new_idx] = torch.zeros_like(_gaussians_cluster._features_rest)[new_idx].cuda()

                rgbs.append(rgb.detach().cpu().numpy())
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_2d", f"{_label}_legend.png"))
            ############################################################


        if args.act_count_2d or args.act_count_2d_3d or args.splatting:
            _gaussians = copy.deepcopy(gaussians)

            black_non_act = torch.tensor((0., 0., 0.), device=device)
            white_act = torch.tensor((1., 1., 1.), device=device)

            # black_non_act_sh = (black_non_act - 0.5) / Y00
            # white_act_sh = (white_act - 0.5) / Y00

            black_non_act_sh = ((black_non_act - 0.5) / Y00).view(1,1,3)
            white_act_sh = ((white_act - 0.5) / Y00).view(1,1,3)
            
            _gaussians._features_rest = torch.zeros_like(_gaussians._features_rest).cuda()

        # cam_distances = {i: {} for i in range(len(clusters))}
        cam_distances = {}

        _scaling = _gaussians.get_scaling
        _opacity = _gaussians.get_opacity
        _xyz = _gaussians.get_xyz

        
        for i in range(len(new_clusters)):
            cluster = new_clusters[i]
            cluster_center = cluster.mean(axis=0)
            
            if args.act_count_2d or args.act_count_2d_3d or args.splatting:
                new_idx = new_idxes[i]

                # 매 fluster마다 activation 표시하기 위해서, 모두 black으로 칠함 -> 이후 해당 cluster index에 대해서만 white
                _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

            # print("=" * 20)
            cams = scene.getTrainCameras()
            # new_cams = cam_interp(cams)
            # render_set_test(new_cams, gaussians, pipeline, background, args, label)

            # i -> cluster number
            if i not in cam_distances:
                cam_distances[i] = []

            for j, cam in enumerate(cams):
                # 3D frustum check
                if args.act_count_2d_3d:
                    # 3D frustum
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                    # 2D pixel count
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=False)  # (C, H, W), 0~1, save_image -> in masks folders
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    # if len(binary.unique()) > 1:
                    #     pixel_act = True
                    # else:
                    #     pixel_act = False
                    #     continue
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue

                    pixel_count = rendering.sum()
                    
                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                elif args.act_count_3d:
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                # 2D act pixel count
                elif args.act_count_2d:
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=True)  # (C, H, W), 0~1
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue
                    
                    pixel_count = rendering.sum()

                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                # splatting version
                elif args.splatting:
                    render_pkg = count_render(cam, _gaussians, pipeline, background)

                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting_normalized(render_pkg, new_idx, _scaling, _opacity, _xyz, gaussian_labels)
                    # vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)

                    # distance between activation and camera
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)


                if args.act_count_2d_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                        "pixel_count": pixel_count
                    })

                elif args.act_count_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                    })

                elif args.act_count_2d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        # "pixel_act": pixel_act,
                        "pixel_count": pixel_count,
                    })
                
                elif args.splatting:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })

        selected_cams = []
        for i, cam_list in cam_distances.items():  # cluster 마다 순회
            if args.act_count_2d_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_2d:
                # cam_list = sorted([x for x in cam_list if x['pixel_act']], key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.splatting:
                # cam_list = sorted(cam_list, key=lambda x: (-x["volume_ratio"], x["distance"], -x["visible_count"])) # volume_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # xyz_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]}) 
        
        final_cams = {}
        
        for cam_dict in selected_cams:
            for cam_id, cam_obj in cam_dict.items():
                final_cams[cam_id] = cam_obj


        if args.cam_perturb_save_all:
            new_cam_distances = {}

            for i in range(len(new_clusters)):  # interpolate for previously selected best training cameras
            # for cam_dict in selected_cams:
                assert len(new_clusters) == len(selected_cams), "lenght of clusters and selected_cams must be same"
                
                cluster = new_clusters[i]
                new_idx = new_idxes[i]
                
                cluster_center = cluster.mean(axis=0)

                # camera interpolation
                cam_dict = selected_cams[i]
                cam_id = list(cam_dict.keys())[0]  # cam_dict has only 1 key
                cam = list(cam_dict.values())[0]

                ### TODO: perturbation check
                # tilt_deg = 10.0
                # zoom_ratio = 0.0
                # cam_simple_ver2_perturb(cam, cluster_center, tilt_deg, zoom_ratio, device=args.data_device)
                # new_cams = cam_perturb(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)
                new_cams = cam_perturb_ver2(cam, cluster_center, target_deg=args.target_deg, zoom_ratio=args.zoom_ratio, device=args.data_device)
                new_cam_ids = [f"{cam_id}.{i}" for i in range(1, 7)] + [str(cam_id)]
                new_cam_ids = [float(id) for id in new_cam_ids]

                if i not in new_cam_distances:
                    new_cam_distances[i] = []
                
                for j, cam in enumerate(new_cams):
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    
                    vol_sig_ratio, xyz_ratio, visible_count = calcuate_splatting(render_pkg, new_idx, _scaling, _opacity, _xyz)
                    
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)
                    
                    new_cam_distances[i].append({
                        "camera_id": new_cam_ids[j],
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })


            new_selected_cams = []
            for i, new_cam_list in new_cam_distances.items():  # cluster 마다 순회
                _new_selected_cams = []
                for new_cam in new_cam_list:
                    _new_selected_cams.append({new_cam["camera_id"]: new_cam["camera"]}) 
                new_selected_cams.append(_new_selected_cams)

            final_cams = new_selected_cams


        print(f"[INFO] The number of final cameras: {len(final_cams)}")

        end_time = time.time()
        print(f'Running time : {end_time - start_time}')

        if args.vis_act_3d:
            print("[VISUALIZE] initialize to visualize the activation in 3D")
            # NOTE: ply version
            # ply_path = os.path.join(args.source_path, "points3d.ply")
            # points, colors = read_ply_file(ply_path)
            
            # NOTE: 3DGS version
            points = gaussians.get_xyz.detach().cpu().numpy()
            colors = np.tile(np.array((0.5, 0.5, 0.5)), (points.shape[0], 1))
          
            tgt_colors = glasbey_colors(100, "cpu")

            all_points = []
            all_colors = []

            rgbs = []

            all_points.append(points)
            all_colors.append(colors)

            # add activations
            for i, new_idx in enumerate(new_idxes):
                rgb = np.array(tgt_colors[i])
                points_3dgs_instance = gaussians.get_xyz[new_idx].detach().cpu().numpy()
                colors_3dgs_instance = np.tile(rgb, (points_3dgs_instance.shape[0], 1))

                # points = np.concatenate([points, points_3dgs_instance], axis=0)
                # colors = np.concatenate([colors, colors_3dgs_instance], axis=0)

                all_points.append(points_3dgs_instance)
                all_colors.append(colors_3dgs_instance)

                rgbs.append(rgb)
            
            if args.scene_type == "hm3d":
                near = 0.2
                far = 0.5
            elif args.scene_type == "scannet":
                near = 0.1
                far = 0.2

            all_cameras = []

            for cam in scene.getTrainCameras():
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'k'))

            for i, cam in tqdm(enumerate(list(final_cams.values())), desc="3D visualization"):
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'r'))
                
                draw_frustum(frustum_world, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_edge_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_top_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_front_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=0, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_side_view.png"))
            
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_edge_view.png"))
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_top_view.png"))
            
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_legend.png"))

            print("[VISUALIZE] end to visualize the activation in 3D")


        if args.vis_act_cluster:
            save_folder = "images_2d"

            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(final_cams.values()), _gaussians_cluster, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
        
        else:
            save_folder = "images"
            
            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), gaussians, pipeline, background, args, label, save_folder)
                elif args.visual_prompt:
                    
                    _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                    
                    for i in range(len(new_idxes)):
                        new_idx = new_idxes[i]
                        _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

                    render_visual_set(list(final_cams.values()), gaussians, _gaussians, pipeline, background, args, label, save_folder)
                elif args.cam_perturb_save_all:
                    render_perturb_all_set(final_cams, gaussians, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(final_cams.values()), gaussians, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), gaussians, pipeline, background, args, label, save_folder)


def render_label_sets(dataset : ModelParams, pipeline : PipelineParams, skip_train : bool, skip_test : bool, gaussians, scene, args, label, label_index, clip_model, obj_classes, seen_cam_ids):
    with torch.no_grad():
        start_time = time.time()

        render_path = os.path.join(args.save_dir, args.question_id, "images")
        makedirs(render_path, exist_ok=True)
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        features = gaussians._language_feature.clone().cuda()  # 전체 label 정보 걸려있는 Gaussians
        zero_mask = torch.all(features == -1, dim=-1)  # background 제거

        activation_features = torch.zeros((features.shape[0], 1), dtype=torch.int64).cuda()
        activation_features[~zero_mask] = features[~zero_mask]
                
        classes = obj_classes.get_classes_arr()

        target_idx = classes.index(label)
        print(target_idx)

        _label = label.replace(" ", "_")
        

        # NOTE: for all label activation
        # activation_threshold = torch.where(activation_features.squeeze() > 0)[0]

        # NOTE: for target label activation
        # activation_threshold = torch.where(activation_features.squeeze() == target_idx)[0]  # target label에 대한 Gaussians만 선별
        activation_threshold = (activation_features.squeeze() == target_idx)

    
        if args.vis_act:  # target label 모두 동일한 color로
            ############################################################
            # NOTE: if you want to no activation, disable below codes
            features_colormap = colormaps.apply_colormap(activation_features.float(), colormap_options=COLORMAP_OPTIONS)  # 각 label마다 colormap 설정
            features_colormap = (features_colormap.unsqueeze(1) - 0.5) / 0.28209479177387814
            
            gaussians._features_dc[activation_threshold] = features_colormap[activation_threshold]
            gaussians._features_rest[activation_threshold] = torch.zeros_like(gaussians._features_rest)[activation_threshold].cuda()
            ############################################################
        
        # print("=" * 20)
        print(f"[INFO] label: {label}")

        if len(activation_threshold) == 0:
            print("There is no available activations...")
            return

        new_clusters, new_idxes = dbscan_clustering(gaussians, activation_threshold, args.dbscan_dist_thresh)
        # new_clusters, new_idxes = ransac_sampling(gaussians, activation_threshold)

        if args.vis_act_cluster:  # 동일한 하나의 label 안에서, 다른 cluster는 다른 color로
            ############################################################
            # NOTE: visualize clusters
            _gaussians_cluster = copy.deepcopy(gaussians)

            rgbs = []
            colors = glasbey_colors(100, device)

            for i, new_idx in enumerate(new_idxes):
                
                # rgb = torch.rand(3, device=device)
                rgb = colors[i].to(device)
                rgb_sh = (rgb - 0.5) / Y00
                _gaussians_cluster._features_dc[new_idx] = rgb_sh.unsqueeze(0).expand(new_idx.shape[0], 1, -1)
                _gaussians_cluster._features_rest[new_idx] = torch.zeros_like(_gaussians_cluster._features_rest)[new_idx].cuda()

                rgbs.append(rgb.detach().cpu().numpy())
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_2d", f"{_label}_legend.png"))
            ############################################################


        if args.act_count_2d or args.act_count_2d_3d or args.splatting:
            _gaussians = copy.deepcopy(gaussians)

            black_non_act = torch.tensor((0., 0., 0.), device=device)
            white_act = torch.tensor((1., 1., 1.), device=device)

            # black_non_act_sh = (black_non_act - 0.5) / Y00
            # white_act_sh = (white_act - 0.5) / Y00

            black_non_act_sh = ((black_non_act - 0.5) / Y00).view(1,1,3)
            white_act_sh = ((white_act - 0.5) / Y00).view(1,1,3)
            
            _gaussians._features_rest = torch.zeros_like(_gaussians._features_rest).cuda()

        # cam_distances = {i: {} for i in range(len(clusters))}
        cam_distances = {}

        _scaling = _gaussians.get_scaling
        _opacity = _gaussians.get_opacity
        _xyz = _gaussians.get_xyz

        
        for i in range(len(new_clusters)):
            cluster = new_clusters[i]
            cluster_center = cluster.mean(axis=0)
            
            if args.act_count_2d or args.act_count_2d_3d or args.splatting:
                new_idx = new_idxes[i]

                # 매 fluster마다 activation 표시하기 위해서, 모두 black으로 칠함 -> 이후 해당 cluster index에 대해서만 white
                _gaussians._features_dc = black_non_act_sh.repeat(_gaussians._features_dc.shape[0], 1, 1).contiguous()  # make all Gaussians black
                _gaussians._features_dc[new_idx] = white_act_sh.repeat(new_idx.shape[0], 1, 1).contiguous()  # then make activation to white

            # print("=" * 20)
            for j, cam in enumerate(scene.getTrainCameras()):
                # 3D frustum check
                if args.act_count_2d_3d:
                    # 3D frustum
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                    # 2D pixel count
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=False)  # (C, H, W), 0~1, save_image -> in masks folders
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    # if len(binary.unique()) > 1:
                    #     pixel_act = True
                    # else:
                    #     pixel_act = False
                    #     continue
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue

                    pixel_count = rendering.sum()
                    
                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                elif args.act_count_3d:
                    frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                    inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                    num_visible_frustum = inside.sum()
                    if num_visible_frustum == 0:
                        continue

                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)

                # 2D act pixel count
                elif args.act_count_2d:
                    rendering = render_act_set(i, j, cam, _gaussians, pipeline, background, args, label, save_image=True)  # (C, H, W), 0~1
                    
                    binary = (rendering > 0.5).to(rendering.dtype)  # FIXME: need to set threshold
                    
                    if len(binary.unique()) == 1:  # all pixels are black -> no activation
                        continue
                    
                    pixel_count = rendering.sum()

                    # _rendering = render(cam, gaussians, pipeline, background, args)
                    # print(f"{j}th camera: {rendering.sum()}")

                # splatting version
                elif args.splatting:
                    render_pkg = count_render(cam, _gaussians, pipeline, background)
                    ids, contribution, render_mask = (
                        render_pkg['per_pixel_gaussian_ids'].detach(),
                        render_pkg['per_pixel_gaussian_contributions'].detach(),
                        render_pkg['render'].detach()
                    )

                    binary_mask = (render_mask > 0.0)[0, ...].to(render_mask.dtype)
                    binary_mask_bool = (binary_mask != 0)
                    mask_idx = binary_mask_bool.squeeze(0).nonzero(as_tuple=True)

                    # Gaussians count
                    topk = 1

                    masked_contribution = contribution[mask_idx]  # [N, 100]
                    masked_ids = ids[mask_idx]  # [N, 100]

                    weights, indices = torch.topk(masked_contribution, topk, dim=1)  # [N, topk]
                    ray_ids = torch.gather(masked_ids, 1, indices)  # [N, topk]

                    unique_ray_ids = torch.unique(ray_ids)
                    
                    visible_mask = torch.isin(new_idx, unique_ray_ids)  # visible_mask.shape[0] == new_idx.shape[0]
                    
                    intersection = new_idx[visible_mask]
                    visible_count = intersection.shape[0]

                    # volumetric significance
                    scaling_act = _scaling[new_idx, ...]
                    opacity_act = _opacity[new_idx, ...]
                    xyz_act = _xyz[new_idx, ...]

                    scaling_visible = _scaling[intersection, ...]
                    opacity_visible = _opacity[intersection, ...]
                    xyz_visible = _xyz[intersection, ...]

                    act_vol_sig = scaling_act.prod(dim=1, keepdim=True) * opacity_act
                    visible_vol_sig = scaling_visible.prod(dim=1, keepdim=True) * opacity_visible

                    # print(f"[{j}th camera] all activations / visible_count count: {new_idx.shape[0]} / {visible_count}")
                    # print(f"[{j}th camera] volume: {visible_vol_sig.sum() / act_vol_sig.sum()}")

                    vol_sig_ratio = visible_vol_sig.sum() / act_vol_sig.sum()
                    xyz_ratio = xyz_visible.shape[0] / xyz_act.shape[0]
                    
                    # distance between activation and camera
                    cam_center = cam.camera_center.cpu().detach().numpy()
                    distance = np.linalg.norm(cluster_center - cam_center)


                # i -> cluster number
                if i not in cam_distances:
                    cam_distances[i] = []

                if args.act_count_2d_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                        "pixel_count": pixel_count
                    })

                elif args.act_count_3d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "num_visible_frustum": num_visible_frustum,
                        "distance": distance,
                    })

                elif args.act_count_2d:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        # "pixel_act": pixel_act,
                        "pixel_count": pixel_count,
                    })

                elif args.splatting:
                    cam_distances[i].append({
                        "camera_id": j,
                        "camera": cam,
                        "distance": distance,
                        "visible_count": visible_count,
                        "volume_ratio": vol_sig_ratio,
                        "xyz_ratio": xyz_ratio,
                    })

        selected_cams = []
        for i, cam_list in cam_distances.items():  # cluster 마다 순회
            if args.act_count_2d_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_3d:
                cam_list = sorted(cam_list, key=lambda x: (-x["num_visible_frustum"], x["distance"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
            
            elif args.act_count_2d:
                # cam_list = sorted([x for x in cam_list if x['pixel_act']], key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["pixel_count"])) # num_visible_frustum 내림차순(큰 값 우선)), distance 오름차순(작은 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
       
            elif args.splatting:
                # cam_list = sorted(cam_list, key=lambda x: (-x["volume_ratio"], x["distance"], -x["visible_count"])) # volume_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                cam_list = sorted(cam_list, key=lambda x: (-x["xyz_ratio"], x["distance"], -x["visible_count"])) # volume_ratio 내림차순(큰 값 우선), distance 오름차순(작은 값 우선), visible_count 내림차순(큰 값 우선)
                selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]}) 

        merged_cams = {}
        for cam_dict in selected_cams:
            for cam_id, cam_obj in cam_dict.items():
                if (cam_id not in seen_cam_ids) and (cam_id not in merged_cams):
                    merged_cams[cam_id] = cam_obj
                    
                    # in different category, also can get same camera -> need to avoid
                    seen_cam_ids.append(cam_id)
        
        print(f"[INFO] The number of merged cameras: {len(merged_cams)}")

        end_time = time.time()
        print(f'Running time : {end_time - start_time}')

        if args.vis_act_3d:
            print("[VISUALIZE] initialize to visualize the activation in 3D")
            # NOTE: ply version
            # ply_path = os.path.join(args.source_path, "points3d.ply")
            # points, colors = read_ply_file(ply_path)
            
            # NOTE: 3DGS version
            points = gaussians.get_xyz.detach().cpu().numpy()
            colors = np.tile(np.array((0.5, 0.5, 0.5)), (points.shape[0], 1))
          
            tgt_colors = glasbey_colors(100, "cpu")

            all_points = []
            all_colors = []

            rgbs = []

            all_points.append(points)
            all_colors.append(colors)

            # add activations
            for i, new_idx in enumerate(new_idxes):
                rgb = np.array(tgt_colors[i])
                points_3dgs_instance = gaussians.get_xyz[new_idx].detach().cpu().numpy()
                colors_3dgs_instance = np.tile(rgb, (points_3dgs_instance.shape[0], 1))

                # points = np.concatenate([points, points_3dgs_instance], axis=0)
                # colors = np.concatenate([colors, colors_3dgs_instance], axis=0)

                all_points.append(points_3dgs_instance)
                all_colors.append(colors_3dgs_instance)

                rgbs.append(rgb)
            
            if args.scene_type == "hm3d":
                near = 0.2
                far = 0.5
            elif args.scene_type == "scannet":
                near = 0.1
                far = 0.2

            all_cameras = []

            for cam in scene.getTrainCameras():
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'k'))

            for i, cam in tqdm(enumerate(list(merged_cams.values())), desc="3D visualization"):
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'r'))
                
                draw_frustum(frustum_world, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_edge_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_top_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_front_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=0, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_instance_{i}_side_view.png"))
            
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_edge_view.png"))
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_vis_all_cam_top_view.png"))
            
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_3d", f"{_label}_legend.png"))

            print("[VISUALIZE] end to visualize the activation in 3D")


        if args.vis_act_cluster:
            save_folder = "images_2d"

            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(merged_cams.values()), _gaussians_cluster, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), _gaussians_cluster, pipeline, background, args, label, save_folder)
        
        else:
            save_folder = "images"
            
            if not skip_train:
                if args.vis_all_cam:
                    save_folder = f"{save_folder}_all"
                    render_set(scene.getTrainCameras(), gaussians, pipeline, background, args, label, save_folder)
                else:
                    render_set(list(merged_cams.values()), gaussians, pipeline, background, args, label, save_folder)

            if not skip_test:
                render_set(scene.getTestCameras(), gaussians, pipeline, background, args, label, save_folder)


def render_sentence_sets(dataset : ModelParams, pipeline : PipelineParams, skip_train : bool, skip_test : bool, gaussians, scene, args, label, label_index, clip_model, index, seen_cam_ids):
    with torch.no_grad():
        start_time = time.time()

        render_path = os.path.join(args.save_dir, args.question_id, "images")
        makedirs(render_path, exist_ok=True)
        
        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        features = gaussians._language_feature.clone().cuda()
        zero_mask = torch.all(features == -1, dim=-1)
        # high_dim_semantic_features = autoencoder.decode(features)  # use later

        # activation_features = clip_model.get_activation(high_dim_semantic_features, label)
        # gaussians._features_dc = (activation_features.repeat(1,3).unsqueeze(1) - 0.5) / 0.28209479177387814

    
        # activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()

        leaf_lang_feat = torch.from_numpy(index.sa_decode(features[~zero_mask].cpu().numpy())).to("cuda")
        activation_features = torch.zeros((features.shape[0], 1), dtype=torch.float32).cuda()
        _activation_features = clip_model.get_activation(leaf_lang_feat, label_index)
        activation_features[~zero_mask] = _activation_features

        thr = args.thr

        # activation_threshold = torch.where(activation_features.squeeze() > thr)[0]
        activation_threshold = (activation_features.squeeze() > thr)


        if args.vis_act:  # target label 모두 동일한 color로
            ############################################################
            # NOTE: if you want to no activation, disable below codes
            features_colormap = colormaps.apply_colormap(activation_features.float(), colormap_options=COLORMAP_OPTIONS)
            features_colormap = (features_colormap.unsqueeze(1) - 0.5) / 0.28209479177387814
            
            gaussians._features_dc[activation_threshold] = features_colormap[activation_threshold]
            gaussians._features_rest[activation_threshold] = torch.zeros_like(gaussians._features_rest)[activation_threshold].cuda()
            ############################################################
        
        # print("=" * 20)
        print(f"[INFO] label: {label}")

        if len(activation_threshold) == 0:
            print("There is no available activations...")
            return

        new_clusters, new_idxes = dbscan_clustering(gaussians, activation_threshold)
        # new_clusters, new_idxes = ransac_sampling(gaussians, activation_threshold)

        
        ############################################################
        # NOTE: visualize clusters
        # gaussians._features_dc[new_idx] = features_colormap[new_idx]
        # gaussians._features_rest[new_idx] = torch.zeros_like(gaussians._features_rest)[new_idx].cuda()
        ############################################################
        
        if args.vis_act_cluster:  # 동일한 하나의 label 안에서, 다른 cluster는 다른 color로
            ############################################################
            # NOTE: visualize each cluster
            rgbs = []
            colors = glasbey_colors(100, device)
            
            for i, new_idx in enumerate(new_idxes):
                # rgb = torch.rand(3, device=device)
                rgb = colors[i].to(device)
                rgb_sh = (rgb - 0.5) / 0.28209479177387814
                gaussians._features_dc[new_idx] = rgb_sh.unsqueeze(0).expand(new_idx.shape[0], 1, -1)
                gaussians._features_rest[new_idx] = torch.zeros_like(gaussians._features_rest)[new_idx].cuda()

                rgbs.append(rgb.detach().cpu().numpy())
            
            save_color_legend(rgbs, os.path.join(args.save_dir, args.question_id, "images_2d", "legend.png"))

            ############################################################

        # cam_distances = {i: {} for i in range(len(clusters))}
        cam_distances = {}
        
        for i in range(len(new_clusters)):
            cluster = new_clusters[i]
            cluster_center = cluster.mean(axis=0)
            
            for j, cam in enumerate(scene.getTrainCameras()):
                # frustrum_mask = points_in_frustum_mask(cluster, cam.intrinsics, cam.R, cam.T, cam.image_width, cam.image_height, cam.znear, cam.zfar)
                frustum_world, planes_world = calculate_frustum(cam, near=cam.znear, far=cam.zfar)
                inside = calcuate_is_in_frustum(cluster, planes_world, log=False)

                num_visible = inside.sum()
                if num_visible == 0:
                    continue

                cam_center = cam.camera_center.cpu().detach().numpy()
                distance = np.linalg.norm(cluster_center - cam_center)

                # i -> cluster number
                if i not in cam_distances:
                    # cam_distances[i] = {}
                    cam_distances[i] = []

                # cam_distances[i].update({np.linalg.norm(cluster_center - cam_center): cam})  # {distance: cam} pair
                # j -> camera number
                # cam_distances[i][distance] = {j: cam}
                cam_distances[i].append({
                    "camera_id": j,
                    "camera": cam,
                    "num_visible": num_visible,
                    "distance": distance
                })

            # print(f"{i}th camera has {len(cam_distances[i])} candidates")
        
        selected_cams = []
        for i, cam_list in cam_distances.items():
            cam_list = sorted(cam_list, key=lambda x: (-x["num_visible"], x["distance"]))  # most visible, most near to cam center
            selected_cams.append({cam_list[0]["camera_id"]: cam_list[0]["camera"]})
    
        merged_cams = {}
        for cam_dict in selected_cams:
            for cam_id, cam_obj in cam_dict.items():
                if (cam_id not in seen_cam_ids) and (cam_id not in merged_cams):
                    merged_cams[cam_id] = cam_obj
                    
                    # in different category, also can get same camera -> need to avoid
                    seen_cam_ids.append(cam_id)


        end_time = time.time()
        print(f'Running time : {end_time - start_time}')


        if args.vis_act_3d:
            print("[VISUALIZE] initialize to visualize the activation in 3D")
            # NOTE: ply version
            # ply_path = os.path.join(args.source_path, "points3d.ply")
            # points, colors = read_ply_file(ply_path)
            
            # NOTE: 3DGS version
            points = gaussians.get_xyz.detach().cpu().numpy()
            colors = np.tile(np.array((0.5, 0.5, 0.5)), (points.shape[0], 1))
          
            tgt_colors = glasbey_colors(100, "cpu")

            all_points = []
            all_colors = []

            all_points.append(points)
            all_colors.append(colors)

            # add activations
            for i, new_idx in enumerate(new_idxes):
                rgb = np.array(tgt_colors[i])
                points_3dgs_instance = gaussians.get_xyz[new_idx].detach().cpu().numpy()
                colors_3dgs_instance = np.tile(rgb, (points_3dgs_instance.shape[0], 1))

                # points = np.concatenate([points, points_3dgs_instance], axis=0)
                # colors = np.concatenate([colors, colors_3dgs_instance], axis=0)

                all_points.append(points_3dgs_instance)
                all_colors.append(colors_3dgs_instance)
            
            if args.scene_type == "hm3d":
                near = 0.2
                far = 0.5
            elif args.scene_type == "scannet":
                near = 0.1
                far = 0.2

            all_cameras = []

            for cam in scene.getTrainCameras():
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'k'))

            for i, cam in tqdm(enumerate(list(merged_cams.values())), desc="3D visualization"):
                frustum_world, planes_world = calculate_frustum(cam, near=near, far=far)
                all_cameras.append((frustum_world, 'r'))
                
                draw_frustum(frustum_world, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images", f"vis_instance_{i}_edge_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=90, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images", f"vis_instance_{i}_top_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=-90, save_name=os.path.join(args.save_dir, args.question_id, "images", f"vis_instance_{i}_front_view.png"))
                draw_frustum(frustum_world, all_points, all_colors, elev=0, azim=0, save_name=os.path.join(args.save_dir, args.question_id, "images", f"vis_instance_{i}_side_view.png"))
            
            draw_frustum_multiple_cams(all_cameras, all_points, all_colors, elev=30, azim=-60, save_name=os.path.join(args.save_dir, args.question_id, "images", "vis_all_cam_edge_view.png"))
            
            print("[VISUALIZE] end to visualize the activation in 3D")


        if not skip_train:
            if args.vis_all_cam:
                render_set(scene.getTrainCameras(), gaussians, pipeline, background, args, label)
            else:
                render_set(list(merged_cams.values()), gaussians, pipeline, background, args, label)

        if not skip_test:
            render_set(scene.getTestCameras(), gaussians, pipeline, background, args, label)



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

    # for sentence
    parser.add_argument("--thr", type=float, default=0.8)
    
    # for all   
    parser.add_argument("--scene_type", type=str, default="scannet")
    
    parser.add_argument("--vis_act", action="store_true")  # 동일한 label은 모두 동일한 color로
    parser.add_argument("--vis_act_cluster", action="store_true")  # 동일한 하나의 label 안에서, 다른 cluster는 다른 color로
    parser.add_argument("--vis_act_3d", action="store_true")
    parser.add_argument("--vis_all_cam", action="store_true")

    parser.add_argument("--act_count_2d", action="store_true")
    parser.add_argument("--act_count_3d", action="store_true")
    parser.add_argument("--act_count_2d_3d", action="store_true")
    parser.add_argument("--splatting", action="store_true")
    parser.add_argument("--volume", action="store_true")
    parser.add_argument("--xyz", action="store_true")
    
    
    parser.add_argument("--merge_act", action="store_true")
    parser.add_argument("--hm3d_dbscan_dist_thresh", type=float, default=3.0)
    parser.add_argument("--scannet_dbscan_dist_thresh", type=float, default=1.5)
    parser.add_argument('--merge_dist_thresh', type=float, default=1.0)
    
    parser.add_argument("--cam_interp", action="store_true")
    parser.add_argument("--cam_perturb", action="store_true")
    parser.add_argument("--cam_perturb_save_all", action="store_true")
    parser.add_argument("--cam_interp_interval", type=int, default=10)

    parser.add_argument("--visual_prompt", action='store_true')

    parser.add_argument("--target_deg", type=int, default=10)
    parser.add_argument("--zoom_ratio", type=float, default=0.2)

    parser.add_argument("--save_camera", action='store_true')
    parser.add_argument("--save_gaussians", action='store_true')
    parser.add_argument("--save_drsplat", action='store_true')

    parser.add_argument("--feature_version", type=str, default="arxiv", choices=["cvpr", "arxiv"])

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
    parser.add_argument(
        "--pqgs_model_name",
        type=str,
        default="pqgs_label_200_feature1_topk1",
    )
    parser.add_argument("--timing_log", type=str)

    args = get_combined_args(parser)
    if args.timing_log is None:
        args.timing_log = os.path.join(args.save_dir, "timing.json")
    print("Rendering " + args.model_path)

    safe_state(args.quiet)
    
    img_labels = args.img_label

    # if len(img_labels) > 0:
    render_path = os.path.join(args.save_dir, args.question_id, "images")
    makedirs(render_path, exist_ok=True)

    if args.vis_all_cam:
        makedirs(os.path.join(args.save_dir, args.question_id, "images_all"), exist_ok=True)
    # sys.exit(0)
    
    if args.vis_act_cluster:
        makedirs(os.path.join(args.save_dir, args.question_id, "images_2d"), exist_ok=True)

        if args.vis_all_cam:
            makedirs(os.path.join(args.save_dir, args.question_id, "images_2d_all"), exist_ok=True)

    
    if args.vis_act_3d:
        makedirs(os.path.join(args.save_dir, args.question_id, "images_3d"), exist_ok=True)
    
    if args.act_count_2d:
        makedirs(os.path.join(args.save_dir, args.question_id, "masks"), exist_ok=True)

    if args.save_camera:
        makedirs(os.path.join(args.save_dir, args.question_id, "cams"), exist_ok=True)

    if args.save_gaussians:
        makedirs(os.path.join(args.save_dir, args.question_id, "gaussians_frustum"), exist_ok=True)
    
    if args.save_drsplat:
        makedirs(os.path.join(args.save_dir, args.question_id, "gaussians_drsplat"), exist_ok=True)

    device = "cuda"
    clip_model = OpenCLIPNetwork(device)
    clip_model.set_positives(img_labels)


    if args.semantic_type == "label":
        args.model_path = os.path.join(args.model_path, args.pqgs_model_name)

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

    elif args.semantic_type == "sentence":
        if args.embedding_type == "clip":
            args.model_path = os.path.join(args.model_path, "pqgs_sentence_feature1_topk40")
            index = "my_utils/short_clip.faiss"
        elif args.embedding_type == "gtr":
            args.model_path = os.path.join(args.model_path, "pqgs_sentence_gtr_feature1_topk40")
            index = "my_utils/short_gtr.faiss"
        
        pq_index = faiss.read_index(index)
        
        cfg = None
        cfg_cg = None
        obj_classes = None


    dataset = model.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False)

    checkpoint = os.path.join(args.model_path, 'chkpnt0.pth')

    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, args, mode='test')
    
    scene_type = args.scene_type

    if args.merge_act:
        if args.semantic_type == "label":
            if scene_type == "hm3d":
                # render_merge_label_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels, clip_model, obj_classes)  # class마다 clustering 하고, 이후에 다시 clustering merge
                render_multi_label_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels, clip_model, obj_classes)  # activation 한번에 clustering
            elif scene_type == "scannet":
                render_multi_label_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels, clip_model, obj_classes)  # activation 한번에 clustering
                # render_merge_label_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels, clip_model, obj_classes)  # class마다 clustering 하고, 이후에 다시 clustering merge
        elif args.semantic_type == "embedding":
            # render_multi_embedding_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels, clip_model, pq_index)
            render_multi_all_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels, clip_model, obj_classes, pq_index, args.semantic_type)
        
    else:
        seen_cam_ids = []
        
        for label in range(len(img_labels)):
            text_feat = clip_model.encode_text(img_labels[label], device=device).float()
            
            if args.semantic_type == "label":
                render_label_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels[label], label, clip_model, obj_classes, seen_cam_ids)
            elif args.semantic_type == "sentence":
                render_sentence_sets(dataset, pipeline.extract(args), args.skip_train, args.skip_test, gaussians, scene, args, img_labels[label], label, clip_model, pq_index, seen_cam_ids)
