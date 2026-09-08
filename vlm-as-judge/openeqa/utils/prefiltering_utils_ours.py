import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Dict, Optional
import random
import time

import base64
from io import BytesIO
from PIL import Image

import numpy as np
import tqdm

import openai
from openai import OpenAI


client = OpenAI(
    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    api_key=os.environ.get("OPENAI_API_KEY"),
)

def format_content(contents):
    formated_content = []
    for c in contents:
        formated_content.append({"type": "text", "text": c[0]})
        if len(c) == 2:
            formated_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{c[1]}",  # yh: previously I always used jpeg format. The internet says that jpeg is smaller in size? I'm not sure.
                        "detail": "high"
                     }
                }
            )
    return formated_content

def encode_tensor2base64(img):
    img = Image.fromarray(img)
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.read()).decode("utf-8")
    return img_base64

def call_openai_api(sys_prompt, contents) -> Optional[str]:
    max_tries = 5
    retry_count = 0
    formated_content = format_content(contents)
    message_text = [
        {"role": "system", "content": sys_prompt},
        {"role": "user","content": formated_content}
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
                stop=None,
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

def format_prefiltering_prompt(
    question,
    class_list,
    top_k = 10,
    image_goal = None
):
    content = []
    sys_prompt = "You are an AI agent in a 3D indoor scene.\n"
    prompt = "Your goal is to answer questions about the scene through exploration.\n"
    prompt += "To efficiently solve the problem, you should first rank objects in the scene based on their importance.\n"
    # prompt += "You should rank the objects based on how well they can help you answer the question.\n"
    # prompt += "More important objects should be more helpful in answering the question, and should be ranked higher and first explored.\n"
    # prompt += f"Only the top {top_k} ranked objects should be included in the response.\n"
    # prompt += "If there are not enough objects, you only need to rank the objects and return all of them in ranked order.\n" 
    prompt += "These are the rules for the task.\n"
    # prompt += "RULES:\n"
    prompt += "1. Read through the whole object list.\n"
    prompt += "2. Rank objects in the list based on how well they can help your exploration given the question.\n"
    prompt += "3. Reprint the name of all objects that may help your exploration given the question.\n"
    prompt += "4. Do not print any object not included in the list or include any additional information in your response.\n"
    content.append((prompt,))
    #------------------format an example-------------------------
    prompt = "Here is an example of selecting helpful objects:\n"
    # prompt += "EXAMPLE: select top 3 ranked objects\n"
    prompt += "Question: What can I use to watch my favorite shows and movies?\n"
    prompt += "Following is a list of objects that you can choose, each object one line\n"
    prompt += "painting\nspeaker\nbox\ncabinet\nlamp\ntv\nbook rack\nsofa\noven\nbed\ncurtain\n"
    prompt += "Answer: tv\nspeaker\nsofa\nbed\n"
    content.append((prompt,))
    #------------------Task to solve----------------------------
    prompt = f"Following is the concrete content of the task and you should retrieve helpful objects in order:\n"
    prompt += f"Question: {question}"
    if image_goal is not None:
        content.append((prompt, image_goal))
        content.append(("\n",))
    else:
        content.append((prompt+"\n",))
    prompt = "Following is a list of objects that you can choose, each object one line\n"
    for i, cls in enumerate(class_list):
        prompt += f"{cls}\n"
    prompt += "Answer: "
    content.append((prompt,))
    return sys_prompt,content

def get_prefiltering_classes(
    question,
    seen_classes,
    top_k=10,
    image_goal = None
): 
    for _ in range(5):
        prefiltering_sys, prefiltering_content = format_prefiltering_prompt(
            question, sorted(list(seen_classes)), top_k=top_k, image_goal=image_goal)
        # logging.info("prefiltering prompt: \n", "".join([c[0] for c in prefiltering_content]))
        response = call_openai_api(
            prefiltering_sys, 
            prefiltering_content
        )
        if response is None:
            return []
        # parse the response and return the top_k objects
        selected_classes = response.strip().split('\n')
        selected_classes = [cls for cls in selected_classes if cls in seen_classes]
        if len(selected_classes) == min(top_k, len(seen_classes)):
            break
    selected_classes = selected_classes[:top_k]
    # logging.info(f"Prefiltering response: {selected_classes}")
    return selected_classes

def prefiltering(
    question,
    snapshot_classes,
    seen_classes,
    top_k=10,
    image_goal = None
):
    selected_classes = get_prefiltering_classes(
        question, seen_classes, top_k, image_goal
    )
    #print(f"Selected classes: {selected_classes}")
    keep_index = [i for i in range(len(snapshot_classes)) 
        if len(set(snapshot_classes[i]) & set(selected_classes)) > 0]
    #print("snapshot classes before filtering: ", snapshot_classes)
    snapshot_classes = [snapshot_classes[i] for i in keep_index]
    #print("snapshot classes after filtering: ", snapshot_classes)
    snapshot_classes = [sorted(list(set(s_cls)&set(selected_classes))) for s_cls in snapshot_classes]
    #print("snapshot classes after class-wise filtering",snapshot_classes)
    return snapshot_classes, keep_index

def prefiltering_my(
    snapshot_classes,
    selected_classes,
):
    # selected_classes = get_prefiltering_classes(
    #     question, seen_classes, top_k, image_goal
    # )
    #print(f"Selected classes: {selected_classes}")
    keep_index = [i for i in range(len(snapshot_classes)) 
        if len(set(snapshot_classes[i]) & set(selected_classes)) > 0]
    #print("snapshot classes before filtering: ", snapshot_classes)
    snapshot_classes = [snapshot_classes[i] for i in keep_index]
    #print("snapshot classes after filtering: ", snapshot_classes)
    snapshot_classes = [sorted(list(set(s_cls)&set(selected_classes))) for s_cls in snapshot_classes]
    #print("snapshot classes after class-wise filtering",snapshot_classes)
    return snapshot_classes, keep_index

def get_step_info(
    question,
    snapshot_data,
    top_k_categories,
    selected_categories,
):
    # 2.3 get snapshots
    snapshot_imgs, snapshot_paths, snapshot_classes = [], [], []
    seen_classes = set()
    
    # sort snapshot data by image path
    # snapshot_data = dict(sorted(snapshot_data.items()))

    # for image_path, snapshot_class in snapshot_data.items():
    #     # load image to numpy array
    #     snapshot_img = np.array(Image.open(image_path))
    #     snapshot_imgs.append(encode_tensor2base64(snapshot_img))
    #     snapshot_paths.append(image_path)
    #     snapshot_class = sorted(list(set(snapshot_class)))
    #     seen_classes.update(snapshot_class)
    #     snapshot_classes.append(
    #         snapshot_class
    #     )
    
    for image_path in snapshot_data:
        snapshot_img = np.array(Image.open(image_path))
        snapshot_imgs.append(encode_tensor2base64(snapshot_img))
        snapshot_paths.append(image_path)

    # 2.3.3 prefiltering, note that we need the obj_id_mapping
    # keep_index = list(range(len(snapshot_imgs)))
    # n_prev_snapshot = len(snapshot_imgs)
    # snapshot_classes, keep_index = prefiltering_my(
    #     snapshot_classes, selected_categories
    # )
    # snapshot_imgs = [snapshot_imgs[i] for i in keep_index]
    # snapshot_paths = [snapshot_paths[i] for i in keep_index]
    
    return question, snapshot_paths, snapshot_imgs, snapshot_classes