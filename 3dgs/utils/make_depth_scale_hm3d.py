import numpy as np
import argparse
import cv2
from joblib import delayed, Parallel
import json
from read_write_model import *
import glob


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', required=True)
    parser.add_argument('--depths_dir')
    parser.add_argument('--model_type', default="bin")
    args = parser.parse_args()
    if args.depths_dir is None:
        args.depths_dir = os.path.join(args.base_dir, "depth")


    depth_names = glob.glob(f"{args.depths_dir}/*.npy")
    depth_names = [d.split("/")[-1] for d in depth_names]
    depth_names.sort()
    print(depth_names)

    depth_name = os.path.join(args.depths_dir, depth_names[0])
    depth_map = np.load(depth_name)

    

    depth_params = {
        depth_name: {"scale": 1.0, "offset": 0.0}
        for depth_name in depth_names
    }

    with open(f"{args.depths_dir}/depth_params.json", "w") as f:
        json.dump(depth_params, f, indent=2)

    print(0)
