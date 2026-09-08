import numpy as np
import argparse
import cv2
import os
from pathlib import Path
from joblib import delayed, Parallel
import json
from read_write_model import *
import glob
from tqdm import tqdm

def warp_depth_to_color(
        depth_name,
        image_name,
        K_c,
        K_d,
        depth_scale
):
    depth = np.load(depth_name)
    img = cv2.imread(image_name, cv2.IMREAD_COLOR)
    
    # raw -> meter scale
    depth_scale = 1000.0
    depth_meter = depth.astype(np.float32) / float(depth_scale)
    valid = depth_meter > 0

    Hd, Wd = depth_meter.shape
    Hc, Wc, _ = img.shape

    u = np.arange(Wd, dtype=np.float32)
    v = np.arange(Hd, dtype=np.float32)
    
    uu, vv = np.meshgrid(u, v)  # (H, W)

    fx_c, fy_c, cx_c, cy_c = K_c[0, 0], K_c[1, 1], K_c[0, 2], K_c[1, 2]
    fx_d, fy_d, cx_d, cy_d = K_d[0, 0], K_d[1, 1], K_d[0, 2], K_d[1, 2]
    
    Z = depth_meter
    X = (uu - cx_d) / fx_d * Z
    Y = (vv - cy_d) / fy_d * Z
    
    mask = valid & np.isfinite(Z)

    if not np.any(mask):
        print(f"Invalid depth map: {depth_name}")
    
    X, Y, Z = X[mask], Y[mask], Z[mask]

    # [Xc, Yc, Zc, 1]^T -> depth to color coordinate 변환 필요한데, 동일해서 그냥 같게 두면 됨
    ones = np.ones_like(Z)
    P_d = np.stack([X, Y, Z, ones], axis=0)  # (4, N)
    P_c = P_d
    Xc, Yc, Zc = P_c[0, :], P_c[1, :], P_c[2, :]

    front = Zc > 0
    
    if not np.any(front):
        print(f"Invalid depth map: {depth_name}")

    uc = fx_c * (Xc / Zc) + cx_c
    vc = fy_c * (Yc / Zc) + cy_c

    u_pix = np.round(uc).astype(np.int32)
    v_pix = np.round(vc).astype(np.int32)

    in_bounds = (u_pix >= 0) & (u_pix < Wc) & (v_pix >= 0) & (v_pix < Hc)
    if not np.any(in_bounds):
        print(f"Invalid depth map: {depth_name}")
    
    u_pix, v_pix, Zc = u_pix[in_bounds], v_pix[in_bounds], Zc[in_bounds]

    # Z-buffer 방식으로 합성
    depth_in_color = np.full((Hc, Wc), np.inf, dtype=np.float32)
    lin_idx = v_pix * Wc + u_pix
    np.minimum.at(depth_in_color.ravel(), lin_idx, Zc.astype(np.float32))

    depth_in_color[~np.isfinite(depth_in_color)] = 0.0

    return depth_in_color


def warp_depth_to_color_bilinear(
        depth_name,
        image_name,
        K_c,
        K_d,
        depth_scale
):
    depth = np.load(depth_name)
    img = cv2.imread(image_name, cv2.IMREAD_COLOR)
    
    # raw -> meter scale
    depth_scale = 1000.0
    depth_meter = depth.astype(np.float32) / float(depth_scale)
    valid = depth_meter > 0

    Hd, Wd = depth_meter.shape
    Hc, Wc, _ = img.shape

    u = np.arange(Wd, dtype=np.float32)
    v = np.arange(Hd, dtype=np.float32)
    
    uu, vv = np.meshgrid(u, v)  # (H, W)

    fx_c, fy_c, cx_c, cy_c = K_c[0, 0], K_c[1, 1], K_c[0, 2], K_c[1, 2]
    fx_d, fy_d, cx_d, cy_d = K_d[0, 0], K_d[1, 1], K_d[0, 2], K_d[1, 2]
    
    Z = depth_meter
    X = (uu - cx_d) / fx_d * Z
    Y = (vv - cy_d) / fy_d * Z
    
    mask = valid & np.isfinite(Z)

    if not np.any(mask):
        print(f"Invalid depth map: {depth_name}")
    
    X, Y, Z = X[mask], Y[mask], Z[mask]

    # [Xc, Yc, Zc, 1]^T -> depth to color coordinate 변환 필요한데, 동일해서 그냥 같게 두면 됨
    ones = np.ones_like(Z)
    P_d = np.stack([X, Y, Z, ones], axis=0)  # (4, N)
    P_c = P_d
    Xc, Yc, Zc = P_c[0, :], P_c[1, :], P_c[2, :]

    front = Zc > 0
    
    if not np.any(front):
        print(f"Invalid depth map: {depth_name}")

    uc = fx_c * (Xc / Zc) + cx_c
    vc = fy_c * (Yc / Zc) + cy_c

    u0 = np.floor(uc).astype(np.int32)
    v0 = np.floor(vc).astype(np.int32)
    du = uc - u0
    dv = vc - v0
    
    u1 = u0 + 1
    v1 = v0 + 1

    inb = (u0 >= 0) & (u1 < Wc) & (v0 >= 0) & (v1 < Hc) & (Z > 0)
    if not np.any(inb):
        print(f"Invalid depth map: {depth_name}")

    u0, v0 = u0[inb], v0[inb]
    u1, v1 = u1[inb], v1[inb]
    du, dv = du[inb], dv[inb]
    Z = Z[inb]
    
    # 가장 가까운 깊이만 남기는 전통적 z-buffer (가시성 보존, 경계 또렷)
    depth_out = np.full((Hc, Wc), np.inf, dtype=np.float32)

    def zbuf_update(uu_i, vv_i, Z_i):
        idx = vv_i * Wc + uu_i
        flat = depth_out.ravel()
        nearer = Z_i < flat[idx]
        if np.any(nearer):
            flat[idx[nearer]] = Z_i[nearer]

    # 4개 이웃으로 스플랫
    zbuf_update(u0, v0, Z)         # w00
    zbuf_update(u1, v0, Z)         # w10
    zbuf_update(u0, v1, Z)         # w01
    zbuf_update(u1, v1, Z)         # w11

    depth_out[~np.isfinite(depth_out)] = 0.0

    return depth_out

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    release_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        '--base_dir',
        default=str(release_root / "data" / "frames" / "scannet-v0"),
    )
    # parser.add_argument('--model_type', default="bin")
    args = parser.parse_args()

    folders = [f for f in os.listdir(args.base_dir) if os.path.isdir(os.path.join(args.base_dir, f))]
    folders.sort()

    for f in tqdm(folders, desc="all folders"):
        depths_dir = os.path.join(args.base_dir, f, "depth")
        depth_names = glob.glob(f"{depths_dir}/*.npy")
        depth_names = [d.split("/")[-1] for d in depth_names]
        depth_names.sort()
        # print(depth_names)

        image_dir = os.path.join(args.base_dir, f, "images")
        image_names = glob.glob(f"{image_dir}/*.png")
        image_names = [i.split("/")[-1] for i in image_names]
        image_names.sort()

        for i in tqdm(range(len(image_names))):
            depth_name = os.path.join(depths_dir, depth_names[i])
            image_name = os.path.join(image_dir, image_names[i])

            # load intrinsics
            K_c = np.loadtxt(os.path.join(args.base_dir, f, "intrinsic_color.txt"))
            K_d = np.loadtxt(os.path.join(args.base_dir, f, "intrinsic_depth.txt"))
            
            depth_out = warp_depth_to_color_bilinear(depth_name, image_name, K_c, K_d, 1000.0)

            save_path = os.path.join(args.base_dir, f, "depth_bilinear")

            if not os.path.exists(save_path):
                os.makedirs(save_path, exist_ok=True)
            
            np.save(os.path.join(save_path, depth_names[i]), depth_out)
        

        # depth_params = {
        #     depth_name: {"scale": 1.0, "offset": 0.0}
        #     for depth_name in depth_names
        # }

    # with open(f"{args.depths_dir}/depth_params.json", "w") as f:
    #     json.dump(depth_params, f, indent=2)

    print(0)
