# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import base64
import json
import os
import traceback
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional
import random

import numpy as np
import tqdm
from PIL import Image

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
        default=DATA_ROOT / "annotations" / "emeqa_questions-full_3d-mem.json",
        help="path to the full EQA annotation file",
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
        default=RELEASE_ROOT / "outputs" / "views" / "eqa" / "novel",
        help="directory containing per-question novel-view images",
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
        default=RELEASE_ROOT / "outputs" / "eqa" / "answers" / "novel",
        help="answer output directory",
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
        "--category_path",
        type=Path,
        default=DATA_ROOT / "annotations" / "selected_classes_full_snapshot.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="release scene manifest used to filter annotations at runtime",
    )
    parser.add_argument(
        "--resize-base64",
        action="store_true",
        help="resize encoded images before OpenAI calls; use only for payload-limit retries",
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


def resize_base64_png(img_base64: str, image_size: Optional[int]) -> str:
    if not image_size:
        return img_base64

    img = Image.open(BytesIO(base64.b64decode(img_base64))).convert("RGB")
    max_side = max(img.size)
    if max_side > image_size:
        scale = image_size / max_side
        new_size = (
            max(1, int(img.size[0] * scale)),
            max(1, int(img.size[1] * scale)),
        )
        resample = getattr(Image, "Resampling", Image).LANCZOS
        img = img.resize(new_size, resample)

    buffer = BytesIO()
    img.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")



def ask_question(
    question_id: str,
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
    resize_base64: bool = False,
) -> Optional[str]:
    try:
        set_openai_key(key=openai_key)

        question, snapshot_paths, snapshot_imgs, snapshot_classess = get_step_info(
            question=question,
            snapshot_data=snapshot_data,
            top_k_categories=top_k_categories,
            selected_categories=selected_categories,
        )
        num_frames = len(snapshot_imgs)
        if resize_base64:
            snapshot_imgs = [resize_base64_png(img, image_size) for img in snapshot_imgs]

        image_paths = sorted(snapshot_data)
        # image_paths = [sorted_image_paths[i] for i in keep_index]

        # if there are no images
        if num_frames == 0:
            prompt, content = load_prompt_single(question, snapshot_imgs)
            full_response = call_openai_api_update(prompt, content)

            return full_response, num_frames

        final_response = None
        final_answer = None
        
        img_interval = 7
        img_num_final = len(snapshot_imgs) // img_interval
        snapshot_imgs_nested = [snapshot_imgs[i:i+img_interval] for i in range(0, len(snapshot_imgs), img_interval)]
        _snapshot_imgs_nested = snapshot_imgs_nested

        # initial answer
        origin_imgs = [s[0] for s in snapshot_imgs_nested]
        
        prompt, content = load_prompt_single(question, origin_imgs)
        initial_response = call_openai_api_update(prompt, content)

        # prompt, content = load_prompt_update(question, origin_imgs)
        # initial_response_w_idx = call_openai_api_update(prompt, content)


        # reject index 3 (down) and 4 (up)
        img_interval = 5
        _snapshot_imgs_nested = [[s[0], s[5], s[1], s[2], s[6]] for s in snapshot_imgs_nested]  # original, zoom out, left, right, zoom in
        # _snapshot_imgs_nested = [s[0:3] + s[5:] for s in snapshot_imgs_nested]
        
        img_sentence_final = []
        response_candis_all = []

        # Maybe CoT..?
        for i in range(img_num_final):
            response_candis = []
            _snapshot_imgs = _snapshot_imgs_nested[i]

            ### multi version
            # prompt, content = load_prompt_multi(question, _snapshot_imgs)
            # full_response = call_openai_api_update(prompt, content)

            ### single + async
            response_candis = asyncio.run(call_all(call_single, _snapshot_imgs, question))
            response_candis_all.extend(response_candis)
            # response_candis = asyncio.run(call_all(call_reasoning, _snapshot_imgs, question))

            #### single version
            # for j, snapshot_img in enumerate(_snapshot_imgs):
            #     prompt, content = load_prompt_single(question, [snapshot_img])
            #     full_response = call_openai_api_update(prompt, content)
            #     print(f"\n{j}th image: {full_response}")
            #     response_candis.append(full_response)
                
                # response_candis = ["The image doesn't show a car.", 'There is no car visible in the image.', 'There is no car visible in the image.', 'There is no car visible in the image.', 'The image does not show a car.', 'The car is blue.', 'There is no car visible in the image.']
            # print(f"{i}th ======")
            # for i in range(len(response_candis)):
            #     print(f"{i}th: {response_candis[i]}\n")
            
            prompt, content = load_prompt_only_text(question, response_candis)
            # prompt, content = load_prompt_only_text_ver2(question, response_candis)
            sentence_idx = call_openai_api_only_text(prompt, content)  # GPT-5-mini
            
            try:
                sentence_idx = int(sentence_idx)
                # print("selected sentence idx:", sentence_idx)
            except Exception as e:
                return initial_response, num_frames
            
            # _img_name = snapshot_data[i * img_interval + int(sentence_idx)]
            # _img_names.append(_img_name)

            if not (0 <= sentence_idx < len(_snapshot_imgs)):
                return initial_response, num_frames
            elif not (len(_snapshot_imgs) == len(response_candis)):
                return initial_response, num_frames
            else:
                img_sentence_final.append([_snapshot_imgs[sentence_idx], response_candis[sentence_idx]])
        
        # image + sentence answer
        # prompt, content = load_prompt_img_sentence(question, img_sentence_final)
        # full_response_img_sen = call_openai_api_update(prompt, content)
        # print("img + sen response:", full_response_img_sen)

        # only image answer
        img_final = [i for i, s in img_sentence_final]
        # prompt, content = load_prompt_single(question, img_final)
        prompt, content = load_prompt_update(question, img_final)
        full_response_img = call_openai_api_update(prompt, content)
        if full_response_img is None and not resize_base64:
            print(f"Retrying {question_id} with resized final images after OpenAI returned no response.")
            img_final = [resize_base64_png(img, image_size) for img in img_final]
            prompt, content = load_prompt_update(question, img_final)
            full_response_img = call_openai_api_update(prompt, content)
        if full_response_img is None:
            raise RuntimeError(
                f"OpenAI returned no response for {question_id}; "
                f"try reducing --image-size below {image_size}."
            )

        full_response = full_response_img.strip()
        if "\n" in full_response:
            full_response = full_response.split("\n")
            response, answer = full_response[0], full_response[-1]
            response, answer = response.strip(), answer.strip()
        else:
            response = ""
            answer = full_response

        response = response.lower()

        try:
            choice_type, choice_id = response.split(" ")
            
            response_valid = False
            if (
                choice_id.isdigit() and 0 <= int(choice_id) < len(img_final)
            ):
                response_valid = True
            
            if response_valid:
                final_response = choice_id
                final_answer = answer
            else:
                final_response = None
                final_answer = answer      

        except Exception as e:
            print(f"Error in splitting response: {response}")
            print(e)

            final_response = None
            final_answer = answer

        # only text answer
        # prompt, content = load_prompt_only_text(question, response_candis_all)
        # final_idx = call_openai_api_only_text(prompt, content)


        return final_answer, num_frames

        # print("Final response:", full_response)
        
        ### id no split version
        # return full_response, num_frames

        ### id split version
        if full_response is None:
            print("call_openai_api returns None...")
            
            final_response = None
            final_answer = None
            return final_response, final_answer, num_frames
        
        full_response = full_response.strip()

        if "\n" in full_response:
            full_response = full_response.split("\n")
            response, answer = full_response[0], full_response[-1]
            response, answer = response.strip(), answer.strip()
        else:
            response = ""
            answer = full_response
    
        response = response.lower()

        try:
            choice_type, choice_id = response.split(" ")
            
            response_valid = False
            if (
                choice_id.isdigit() and 0 <= int(choice_id) < len(snapshot_imgs)
            ):
                response_valid = True
            
            if response_valid:
                final_response = response
                final_answer = answer
            else:
                final_response = None
                final_answer = answer      

        except Exception as e:
            print(f"Error in splitting response: {response}")
            print(e)

            final_response = None
            final_answer = answer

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

    dataset = filter_by_manifest(dataset, args.manifest, "eqa")

    # get a subset of the question if requested
    scene_id_to_question = {}
    for question_data in dataset:
        # if 'scannet-v0' in question_data['episode_history']:
        #     continue
        scene_id = question_data['episode_history'].split("/")[1]
        if scene_id not in scene_id_to_question:
            scene_id_to_question[scene_id] = []
        scene_id_to_question[scene_id].append(question_data)
    for scene_id, questions in scene_id_to_question.items():
        # sort by question id
        questions = sorted(questions, key=lambda x: x['question_id'])
        # take the first n questions
        if args.first_n_per_scene is not None:
            questions = questions[:args.first_n_per_scene]
        scene_id_to_question[scene_id] = questions
    dataset = []
    for scene_id, questions in scene_id_to_question.items():
        dataset.extend(questions)
    print(f"found {len(dataset)} questions in {len(scene_id_to_question)} scenes")
    allowed_question_ids = {item["question_id"] for item in dataset}

    # load results
    output_path = args.output_path
    results = []
    if output_path.exists():
        results = json.load(output_path.open())
        results = [
            item for item in results
            if item["question_id"] in allowed_question_ids
        ]
        print("found {:,} existing results".format(len(results)))
    completed = [item["question_id"] for item in results]

    # load selected categories
    with open(args.category_path, "r") as f:
        selected_categories = json.load(f)

    total_num_frames = 0
    # process data
    for idx, item in enumerate(tqdm.tqdm(dataset)):
        if args.dry_run and idx >= 5:
            break

        # skip completed questions
        question_id = item["question_id"]

        if question_id in completed:
            continue  # skip existing
        
        # if 'scannet-v0' in item['episode_history']:
        #     continue

        ### FIXME: for debugging
        # if question_id != "a86ef102-5500-4fbf-8fae-cdbeb20a3b7b":
        #     continue
        ###

        scene_id = item["episode_history"].split("/")[1]
        
        scene_folder = os.path.join(args.frames_directory, question_id, "images")
        # data_folder = os.path.join("render_hm3d/ver3_scannet200", scene_id)

        if not os.path.exists(scene_folder):
            print(f"scene folder {scene_folder} not found; using zero visual frames")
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
        question = item["question"]
        # print("=" * 20)
        # print(question_id)
        # print("=" * 20)
        
        s_c = selected_categories[question_id]['selected_classes']

        answer, num_frames = ask_question(
            question_id=question_id,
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
            resize_base64=args.resize_base64,
        )
        total_num_frames += num_frames

        # store results
        # results_1.append({"question_id": question_id, "answer": answer[0]})
        # json.dump(results_1, output_path_1.open("w"), indent=2)
        
        results.append({"question_id": question_id, "answer": answer})
        json.dump(results, output_path.open("w"), indent=2)

    json.dump(results, output_path.open("w"), indent=2)
    print("saving {:,} answers".format(len(results)))

    print(f"total number of frames: {total_num_frames}")
    if results:
        print(f"average number of frames per question: {total_num_frames / len(results)}")


if __name__ == "__main__":
    main(parse_args())
