import argparse
import time
import json
import openai
from openai import OpenAI
from typing import Optional
from pathlib import Path
from src.const import *
from tqdm import tqdm

from ultralytics import SAM, YOLOWorld
import cv2

from src.conceptgraph.utils.general_utils import (
    ObjectClasses,
    measure_time,
    filter_detections,
)

from omegaconf import OmegaConf
import supervision as sv

import os
import glob
from openeqa.utils.release_utils import filter_by_manifest


client = OpenAI(
    base_url=END_POINT,
    api_key=OPENAI_KEY,
)

def format_filtering_prompt(question, class_list, image_goal=None):
    content = []
    sys_prompt = "You are an AI agent in a 3D indoor scene.\n"
    prompt = "Your goal is to answer questions about the scene through exploration.\n"
    prompt += "To efficiently solve the problem, you should first rank objects in the scene based on their importance.\n"
    prompt += "These are the rules for the task.\n"
    prompt += "1. Read through the whole object list.\n"
    prompt += "2. Rank objects in the list based on how well they can help your exploration given the question.\n"
    prompt += "3. Reprint the name of all objects that may help your exploration given the question.\n"
    prompt += "4. Do not print any object not included in the list or include any additional information in your response.\n"
    content.append((prompt,))
    # ------------------format an example-------------------------
    prompt = "Here is an example of selecting helpful objects:\n"
    prompt += "Question: What can I use to watch my favorite shows and movies?\n"
    prompt += "Following is a list of objects that you can choose, each object one line\n"
    prompt += "painting\nspeaker\nbox\ncabinet\nlamp\ntv\nbook rack\nsofa\noven\nbed\ncurtain\n"
    prompt += "Answer: tv\nspeaker\nsofa\nbed\n"
    content.append((prompt,))
    # ------------------Task to solve----------------------------
    prompt = f"Following is the concrete content of the task and you should retrieve helpful objects in order:\n"
    prompt += f"Question: {question}"
    if image_goal is not None:
        content.append((prompt, image_goal))
        content.append(("\n",))
    else:
        content.append((prompt + "\n",))
    prompt = (
        "Following is a list of objects that you can choose, each object one line\n"
    )
    for i, cls in enumerate(class_list):
        prompt += f"{cls}\n"
    prompt += "Answer: "
    content.append((prompt,))
    return sys_prompt, content


def format_content(contents):
    formated_content = []
    for c in contents:
        formated_content.append({"type": "text", "text": c[0]})
        if len(c) == 2:
            formated_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{c[1]}",
                        "detail": "high",
                    },
                }
            )
    return formated_content

# send information to openai
def call_openai_api(sys_prompt, contents) -> Optional[str]:
    max_tries = 5
    retry_count = 0
    formated_content = format_content(contents)
    message_text = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": formated_content},
    ]
    while retry_count < max_tries:
        try:
            completion = client.chat.completions.create(
                model="gpt-4o",  # model = "deployment_name"
                messages=message_text,
                temperature=0.7,
                max_tokens=4096,
                top_p=0.95,
                frequency_penalty=0,
                presence_penalty=0,
            )
            return completion.choices[0].message.content
        except openai.RateLimitError as e:
            print("Rate limit error, waiting for 60s")
            time.sleep(30)
            retry_count += 1
            continue
        except Exception as e:
            print("Error: ", e)
            time.sleep(60)
            retry_count += 1
            continue

    return None

def selected_classes(question, question_id, all_classes, top_k):
    prefiltering_sys, prefiltering_content = format_filtering_prompt(question, all_classes)

    message = ""
    for c in prefiltering_content:
        message += c[0]
        if len(c) == 2:
            message += f": image {c[1][:10]}..."
    response = call_openai_api(prefiltering_sys, prefiltering_content)
    if response is None:
        print(f"{question_id} response is None")

    # parse the response and return the top_k objects
    selected_classes = response.strip().split("\n")
    selected_classes = [cls.strip() for cls in selected_classes]
    selected_classes = [cls for cls in selected_classes if cls in all_classes]
    selected_classes = selected_classes[:top_k]

    return selected_classes


def parse_args():
    release_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        type=Path,
        default=release_root / "data" / "annotations" / "emeqa_questions-full.json",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=release_root / "data" / "manifests" / "scenes.json",
    )
    parser.add_argument(
        "--snapshots-root",
        type=Path,
        default=release_root / "data" / "snapshots",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=release_root / "data" / "annotations" / "selected_classes_full_snapshot.json",
    )
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_args()
    with args.questions.open("r") as handle:
        questions = json.load(handle)
    questions = filter_by_manifest(questions, args.manifest, "eqa")

    output = {}
    for question in tqdm(sorted(questions, key=lambda item: item["question_id"])):
        dataset = "hm3d" if "hm3d" in question["episode_history"] else "scannet"
        episode = Path(question["episode_history"]).name
        snapshot_path = (
            args.snapshots_root
            / dataset
            / episode
            / "snapshots_inclusive_merged.json"
        )
        with snapshot_path.open("r") as handle:
            snapshot_data = json.load(handle)
        seen_classes = {
            class_name
            for classes in snapshot_data.values()
            for class_name in classes
        }
        categories = selected_classes(
            question["question"],
            question["question_id"],
            seen_classes,
            top_k=args.top_k,
        )
        output[question["question_id"]] = {
            "question_id": question["question_id"],
            "selected_classes": categories,
            "episode_history": question["episode_history"],
            "episode_scene": question.get("episode_scene"),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as handle:
            json.dump(output, handle, indent=2)


if __name__ == "__main__":
    main()