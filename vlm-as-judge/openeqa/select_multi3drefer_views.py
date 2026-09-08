# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import os
import re
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

import numpy as np
import tqdm

from utils.prefiltering_utils_ours import get_step_info

from utils.openai_utils import (
    call_openai_api,
    prepare_openai_vision_messages,
    call_openai_api_update,
    call_openai_api_only_text,
    set_openai_key,
)
from utils.prompt_utils import *
from utils.release_utils import (
    DATA_ROOT,
    DEFAULT_MANIFEST,
    RELEASE_ROOT,
    VLM_ROOT,
    filter_by_manifest,
)

import glob

import asyncio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_ROOT / "annotations" / "multi3drefer_selected_classes.json",
        help="path to the full Multi3DRefer annotation file",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o",
        help="OpenAI model (default: gpt-4-vision-preview)",
    )
    parser.add_argument(
        "--frames_directory",
        type=Path,
        default=RELEASE_ROOT / "outputs" / "views" / "multi3drefer" / "no_novel",
        help="directory containing per-query no-novel-view images",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=15,
        help="num frames in gpt4v (default: 50)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=512,
        help="image size (default: 512)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="gpt seed (default: 1234)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="gpt temperature (default: 0.2)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="gpt maximum tokens (default: 128)",
    )
    parser.add_argument(
        "--output_directory",
        type=Path,
        default=(
            RELEASE_ROOT
            / "outputs"
            / "grounding"
            / "multi3drefer"
            / "no_novel"
        ),
        help="selection output directory",
    )
    parser.add_argument(
        "--run_id",
        type=str,
        default="",
        help="run id (default: '')",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="continue running on API errors (default: false)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="only process the first 5 questions",
    )
    parser.add_argument(
        "--first-n-per-scene",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--top-k-categories",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--output",
        type=str,
        default="gpt_answer.json"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="release scene manifest used to filter annotations at runtime",
    )
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    args.output_path = args.output_directory / (
        args.output
    )
    return args

async def call_single(img, question):
    prompt, content = load_prompt_single(question, [img])
    # 동기 함수 call_openai_api_update를 쓰레드에서 실행
    result = await asyncio.to_thread(call_openai_api_update, prompt, content)
    return result

async def call_reasoning(img, question):
    prompt, content = load_prompt_reasoning(question, [img])
    # 동기 함수 call_openai_api_update를 쓰레드에서 실행
    result = await asyncio.to_thread(call_openai_api_update, prompt, content)
    return result

async def call_all(call_func, snapshot_imgs, question):
    tasks = [
        call_func(img, question)
        for img in snapshot_imgs
    ]
    return await asyncio.gather(*tasks)


def parse_json_response(response: str):
    response = response.strip()
    if response.startswith("```json"):
        response = response[len("```json"):].strip()
    elif response.startswith("```"):
        response = response[len("```"):].strip()
    if response.endswith("```"):
        response = response[:-len("```")].strip()

    # Be tolerant if the model wraps the JSON with a short sentence.
    start = response.find("[")
    end = response.rfind("]")
    if start != -1 and end != -1 and start <= end:
        response = response[start:end + 1]

    return json.loads(response)


def parse_answer_indices(answer: str, num_images: int) -> List[int]:
    answer_indices = []
    seen = set()

    def add_image_id(image_id):
        if isinstance(image_id, str):
            match = re.search(r"\d+", image_id)
            image_id = int(match.group(0)) if match else None
        if isinstance(image_id, int) and 0 <= image_id < num_images and image_id not in seen:
            answer_indices.append(image_id)
            seen.add(image_id)

    image_blocks = re.findall(
        r"Image\s*(\d+)\s*:?\s*(.*?)(?=(?:\n\s*)+Image\s*\d+\s*:?|$)",
        answer,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if image_blocks:
        for image_id, block_answer in image_blocks:
            block_answer = block_answer.strip()
            if re.match(r"^\s*(yes|true)\b", block_answer, flags=re.IGNORECASE):
                add_image_id(image_id)
        return answer_indices

    try:
        parsed_response = parse_json_response(answer)
    except Exception:
        parsed_response = None

    if parsed_response is not None:
        if isinstance(parsed_response, dict):
            parsed_response = [parsed_response]
        elif not isinstance(parsed_response, list):
            print(f"Expected a JSON list response, got {type(parsed_response).__name__}")
            parsed_response = []

        for item in parsed_response:
            if not isinstance(item, dict):
                continue

            image_value = item.get("image")
            if image_value is None:
                image_value = item.get("image_index")
            if image_value is None:
                image_value = item.get("index")

            if isinstance(image_value, list):
                for image_id in image_value:
                    add_image_id(image_id)
            else:
                add_image_id(image_value)

        return answer_indices

    return answer_indices


def ask_question(
    question: str,
    snapshot_data: Dict,
    image_size: int = 512,
    openai_key: Optional[str] = None,
    openai_model: str = "gpt-4-vision-preview",
    openai_seed: int = 1234,
    openai_max_tokens: int = 128,
    openai_temperature: float = 0.2,
    force: bool = False,
    top_k_categories: int = 5,
    selected_categories: str = None,
) -> Tuple[List[int], str, int]:
    try:
        set_openai_key(key=openai_key)

        question, snapshot_paths, snapshot_imgs, snapshot_classess = get_step_info(
            question=question,
            snapshot_data=snapshot_data,
            top_k_categories=top_k_categories,
            selected_categories=selected_categories,
        )
        num_frames = len(snapshot_imgs)

        image_paths = sorted(snapshot_data)
        # image_paths = [sorted_image_paths[i] for i in keep_index]

        prompt, content = load_prompt_multi_fix(question, snapshot_imgs)
        full_response = call_openai_api_update(prompt, content)
        final_answer = full_response.strip()
        final_response = parse_answer_indices(final_answer, len(snapshot_imgs))

        # only text answer
        # prompt, content = load_prompt_only_text(question, response_candis_all)
        # final_idx = call_openai_api_only_text(prompt, content)


        return final_response, final_answer, num_frames
    except Exception as e:
        if not force:
            traceback.print_exc()
            raise e


def main(args: argparse.Namespace):
    # check for openai api key
    assert "OPENAI_API_KEY" in os.environ
    random.seed(args.seed)

    # load dataset
    dataset = json.load(args.dataset.open("r"))
    print("found {:,} questions".format(len(dataset)))

    dataset = filter_by_manifest(dataset, args.manifest, "multi3drefer")
    allowed_question_ids = {item["target_id"] for item in dataset}
    
    # get a subset of the question if requested
    # scene_id_to_question = {}
    # for question_data in dataset:
    #     # if 'scannet-v0' in question_data['episode_history']:
    #     #     continue
    #     scene_id = question_data['episode_history'].split("/")[1]
    #     if scene_id not in scene_id_to_question:
    #         scene_id_to_question[scene_id] = []
    #     scene_id_to_question[scene_id].append(question_data)
    # for scene_id, questions in scene_id_to_question.items():
    #     # sort by question id
    #     questions = sorted(questions, key=lambda x: x['question_id'])
    #     # take the first n questions
    #     if args.first_n_per_scene is not None:
    #         questions = questions[:args.first_n_per_scene]
    #     scene_id_to_question[scene_id] = questions
    # dataset = []
    # for scene_id, questions in scene_id_to_question.items():
    #     dataset.extend(questions)
    # print(f"found {len(dataset)} questions in {len(scene_id_to_question)} scenes")

    # load results
    results = []
    if args.output_path.exists():
        results = json.load(args.output_path.open())
        results = [
            item for item in results
            if item["question_id"] in allowed_question_ids
        ]
        print("found {:,} existing results".format(len(results)))
    indexes = []
    index_save_path = args.output_path.parent / "select_indexes.json"
    if index_save_path.exists():
        indexes = json.load(index_save_path.open())
        indexes = [
            item for item in indexes
            if item["target_id"] in allowed_question_ids
        ]
        print("found {:,} existing results".format(len(indexes)))
    completed = {
        item["question_id"] for item in results
    } & {
        item["target_id"] for item in indexes
    }
    results = [item for item in results if item["question_id"] in completed]
    indexes = [item for item in indexes if item["target_id"] in completed]

    total_num_frames = 0
    # process data
    for idx, item in enumerate(tqdm.tqdm(dataset)):
        # skip completed questions
        question_id = item["target_id"]

        # FIXME:
        # if question_id != "002_floor_8_0":
        #     continue

        if question_id in completed:
            continue  # skip existing
        
        # if 'scannet-v0' in item['episode_history']:
        #     continue
        
        # FIXME: for scannet
        # scene_id = item["question_history"].split("/")[1]  
        
        # FIXME: for scanrefer
        scene_id = item["scene_id"]  
        
        scene_folder = os.path.join(args.frames_directory, question_id, "images")
        
        # data_folder = os.path.join("render_hm3d/ver3_scannet200", scene_id)

        if not os.path.exists(scene_folder):
            print(f"scene folder {scene_folder} not found; proceeding with zero visual frames")
        # if not os.path.exists(os.path.join(scene_folder, "snapshots_inclusive_merged.json")):
        #     print(f"scene folder {scene_folder} doesn't have snapshots_inclusive_merged.json")
        #     continue

        # snapshot_data = json.load(open(os.path.join(scene_folder, "snapshots_inclusive_merged.json")))

        frames = glob.glob(f"{scene_folder}/*.png")
        frames.sort()

        # frames = list(snapshot_data.keys())
        # frames = [f.replace("frame", "").replace(".jpg", ".png")[1:] for f in frames]
        # frames = sorted(frames, key=lambda x: int(x.split(".")[0][-5:]))
        # frames = [os.path.join(data_folder, 'images', frame) for frame in frames]
        # frames = sorted(frames)
        # frames = frames[:args.num_frames]

        # snapshot_data = {frame: snapshot_data[f"frame0{frame.split('/')[-1]}".replace(".png", ".jpg")] for frame in frames}

        # generate answer
        question = item["description"]
        s_c = item['selected_classes']
        
        # s_c = selected_categories[question_id]['selected_classes']

        answer_idx, answer, num_frames = ask_question(
            question=question,
            snapshot_data=frames,
            image_size=args.image_size,
            openai_model=args.model,
            openai_seed=args.seed,
            openai_max_tokens=args.max_tokens,
            openai_temperature=args.temperature,
            force=args.force,
            top_k_categories=args.top_k_categories,
            selected_categories = s_c,
        )
        total_num_frames += num_frames

        # store results
        results.append({"question_id": question_id, "answer": answer})
        json.dump(results, args.output_path.open("w"), indent=2)
        
        indexes.append({"target_id": question_id, "scene_name": item["scene_id"], "index": answer_idx})
        json.dump(indexes, index_save_path.open("w"), indent=2)

    # save at end (redundant)
    json.dump(results, args.output_path.open("w"), indent=2)
    json.dump(indexes, index_save_path.open("w"), indent=2)
    print("saving {:,} answers".format(len(results)))
    print(f"total number of frames: {total_num_frames}")
    if results:
        print(f"average number of frames per question: {total_num_frames / len(results)}")


if __name__ == "__main__":
    main(parse_args())
