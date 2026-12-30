import json
import numpy as np
import pickle
import os
import argparse
from pathlib import Path

from release_utils import (
    DATA_ROOT,
    DEFAULT_MANIFEST,
    RELEASE_ROOT,
    filter_eqa_by_manifest,
)

skip_scenes = []
skip_scene_ids = [scene.split("-")[1] for scene in skip_scenes]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--result_path",
    type=str,
)
parser.add_argument(
    "--dataset",
    default=DATA_ROOT / "annotations" / "open-eqa-v0.json",
    type=Path,
)
parser.add_argument(
    "--pred_path",
    type=Path,
)
parser.add_argument(
    "--output_name",
    type=str
)
parser.add_argument(
    "--manifest",
    type=Path,
    default=DEFAULT_MANIFEST,
)
args = parser.parse_args()


data_path = args.result_path
# path_length_name = "path_length_list.pkl"
# path_length_path = os.path.join(data_path, path_length_name)

gt_path = args.dataset
if args.pred_path is not None:
    pred_path = args.pred_path
elif args.output_name:
    pred_path = (
        RELEASE_ROOT
        / "outputs"
        / "eqa"
        / "metrics"
        / f"gpt_answer-metrics-{args.output_name}.json"
    )
else:
    parser.error("provide --pred_path or --output_name")

# Use Blind LLM as the baseline for unsuccessful episodes
# baseline_path = f'data/{args.dataset}-gpt-4o-1234-metrics.json'
# Use path length in GT trajectories for SPL
# gt_path_length_path = 'data/gt_path_length.json'

# with open(gt_path_length_path, 'rb') as f:
#     gt_path_length_map = json.load(f)
# with open(path_length_path, 'rb') as f:
#     path_length_map = pickle.load(f)

# baseline_path_length_map = {k: float('inf') for k, v in gt_path_length_map.items()}

# def spl(path_length, gt_path_length):
#     return gt_path_length / max(gt_path_length, path_length)

separate_spl = {}
separate_scores = {}
gt = json.load(open(gt_path))
gt = filter_eqa_by_manifest(gt, args.manifest)
gt_by_question_id = {question["question_id"]: question for question in gt}
pred = json.load(open(pred_path))
# baseline = json.load(open(baseline_path))


for question_id, score in pred.items():
    if question_id not in gt_by_question_id:
        continue
    question = gt_by_question_id[question_id]
    if question['episode_history'].split("-")[-1] in skip_scene_ids:
        continue
    # gt_path_length = gt_path_length_map[question_id]
    # if question_id not in pred.keys():
    #     path_length = baseline_path_length_map[question_id]
    # else:
    #     try:
    #         path_length = path_length_map[question_id]
    #     except:
    #         print(question_id)
    #         path_length = baseline_path_length_map[question_id]
    score = pred[question_id]
    category = question['category']
    if category not in separate_scores:
        separate_scores[category] = []
    # if category not in separate_spl:
    #     separate_spl[category] = []
    separate_scores[category].append(score)
    # separate_spl[category].append(spl(path_length, gt_path_length))

if not separate_scores:
    parser.error("No scores matched the selected questions. Check --pred_path, --dataset and --manifest.")

total_scores = []
total_spl = []
for category, scores in separate_scores.items():
    # spl_coeffs = separate_spl[category]
    total_scores.extend(scores)
    scores = np.array(scores)
    # spl_scores = np.array(spl_coeffs)
    scores = 100.0 * (scores - 1.0) / 4.0
    # spl_scores = scores * spl_coeffs
    # total_spl.extend(spl_scores)
    scores = np.mean(scores)
    # spl_scores = np.mean(spl_scores)
    print(f'{category}: {scores:.2f}')
    # print(f'{category} SPL: {spl_scores:.2f}')

total_scores = np.array(total_scores)
total_scores = 100.0 * (total_scores - 1.0) / 4.0
total_scores = np.mean(total_scores)
# total_spl = np.array(total_spl)
# total_spl = np.mean(total_spl)
print(f'Total: {total_scores:.2f}')
# print(f'Total SPL: {total_spl:.2f}')
