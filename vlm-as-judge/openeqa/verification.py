import os
import json
import glob

import argparse
import json
import os
import traceback
from pathlib import Path
from typing import Dict, Optional
import random

import numpy as np
from tqdm import tqdm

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

from datetime import datetime

import argparse


def load_prompt_verification_ver1(question, answers):
    sys_prompt = "You are an intelligent embodied question answering agent."

    text = "You are a careful verification agent responsible for evaluating candidate answers to a user question and selecting the single most accurate and appropriate response.\n" 

    text += "Instructions:\n" 
    text += "1. Begin with a concise checklist (3-7 bullets) outlining your sub-tasks.\n" 
    text += "2. Review the user question and accompanying candidate answers, each labeled with an index.\n" 
    text += "3. Select the single answer that most directly and accurately addresses the question.\n" 
    text += "4. Favor answers that are clear, concrete, and semantically aligned with the question.\n" 
    text += "5. Disfavor any response that is vague, off-topic, incorrect, or contains hallucinated information.\n" 
    text += "6. If multiple answers are equally strong, choose the one with the lowest index.\n"
    text += "7. If none directly answer the question, pick the answer that most clearly states the insufficiency of information.\n"
    text += "8. If no candidate answers are adequate, or if the list is empty, return -1 for the index to indicate that no valid answer is available.\n"
    text += "9. After making your selection, briefly validate in 1–2 lines that your chosen answer meets the selection criteria; self-correct if the validation fails.\n"
    text += "Please think step by step."
    
    content = []

    content.append((text,))

    text = f"User Question: {question}"
    content.append((text,))

    sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(answers)])
    text = "Candidate Answers: \n"
    text += sentence_str
    content.append((text,))

    text = "Return: \n"
    text += "An integer index of the best answer sentence."
    content.append((text,))

    text = "Output Constraint:\n"
    text += "Output ONLY the integer index of the selected explanation. No extra text."
    content.append((text,))
    

    return sys_prompt, content

def load_prompt_verification(question, answers):
    sys_prompt = ""
    text = "You are an intelligent embodied question answering agent."
    text += "You are a careful verification agent responsible for evaluating candidate answers to a user question and selecting the single most accurate and appropriate response.\n" 

    text += "Instructions:\n" 
    text += "Pick ONE answer that explicitly and directly answers the question.\n" 
    text += "Reject any that say they can't tell/are unsure (e.g., 'sorry', 'can't determine', 'not sure', 'maybe').\n" 
    text += "If one answer gives information about the object while another says it is not visible, prefer the one that gives the information.\n" 
    text += "If tie, pick the lower index.\n" 
    
    content = []

    content.append((text,))

    text = f"User Question: {question}"
    content.append((text,))

    sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(answers)])
    text = "Candidate Answers: \n"
    text += sentence_str
    content.append((text,))

    text = "Return: \n"
    text += "An integer index of the best answer sentence."
    content.append((text,))

    text = "Output Constraint:\n"
    text += "Output ONLY the integer index of the selected explanation. No extra text."
    content.append((text,))
    

    return sys_prompt, content



async def call_single_text(question, answers, semaphore):
    async with semaphore:
        prompt, content = load_prompt_verification(question, answers)
        result = await asyncio.to_thread(call_openai_api_only_text, prompt, content)
        return result


async def call_all_text(question_answer_pairs, max_concurrent=10):
    """
    question_answer_pairs: [(question, [answer1, answer2, ...]), ...]
    max_concurrent: 동시에 실행할 task 수 (기본 10개)
    """
    semaphore = asyncio.Semaphore(max_concurrent)
    tasks = [
        call_single_text(question, answers, semaphore)
        for question, answers in question_answer_pairs
    ]
    return await asyncio.gather(*tasks)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lower_bound_path",
        type=Path,
        default=RELEASE_ROOT / "outputs" / "eqa" / "answers" / "no_novel",
    )
    parser.add_argument(
        "--novel_path",
        type=Path,
        default=RELEASE_ROOT / "outputs" / "eqa" / "answers" / "novel",
    )
    parser.add_argument(
        "--output_directory",
        type=Path,
        default=RELEASE_ROOT / "outputs" / "eqa" / "answers" / "verified",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_ROOT / "annotations" / "all_infos.json",
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--max_concurrent", type=int, default=2)

    args = parser.parse_args()

    lower_bound_path = args.lower_bound_path
    novel_path = args.novel_path

    with open(os.path.join(lower_bound_path, "gpt_answer.json"), "r") as f:
        lower_bound_answer = json.load(f)

    lower_bound_answer_dict = {d['question_id']:d['answer'] for d in lower_bound_answer}

    with open(os.path.join(novel_path, "gpt_answer.json"), "r") as f:
        novel_answer = json.load(f)

    novel_answer_dict = {d['question_id']:d['answer'] for d in novel_answer}

    with args.dataset.open("r") as f:
        all_infos = json.load(f)

    all_info_items = list(all_infos.values()) if isinstance(all_infos, dict) else all_infos
    all_info_items = filter_by_manifest(all_info_items, args.manifest, "eqa")
    all_infos = {item["question_id"]: item for item in all_info_items}

    question_ids = [
        item["question_id"]
        for item in lower_bound_answer
        if item["question_id"] in novel_answer_dict
        and item["question_id"] in all_infos
    ]
    print(f"verifying {len(question_ids):,} paired answers")

    save_path = args.output_directory
    save_path.mkdir(parents=True, exist_ok=True)
    
    save_answer = []
    save_novel_questions = []

    # FIXME: for debug
    # question_ids = ["a86ef102-5500-4fbf-8fae-cdbeb20a3b7b",
    #                 "915cb310-31be-4114-846c-242fc59b581d",
    #                 "b41c3183-c6cb-4bc6-a554-13e27532b2ad",
    #                 "d5c19ea7-5931-4501-a3cf-bed0eb161a9f",
    #                 "7d868374-5434-40f3-a95d-66548d092d6d"]

    # for id in tqdm(question_ids):
    #     question = all_infos[id]['question']
    #     lower_bound_a = lower_bound_answer_dict[id]
    #     novel_a = novel_answer_dict[id]

    #     answer_list = [lower_bound_a, novel_a]
    #     prompt, content = load_prompt_verification(question, answer_list)
    #     answer = call_openai_api_only_text(prompt, content)

    #     try:
    #         idx = int(answer)
    #         if (idx >= 0) or (idx < 2):
    #             save_answer.append({'question_id': id, 'answer': answer_list[idx]})
    #             with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
    #                 json.dump(save_answer, f, indent=2)
    #         else:
    #             save_answer.append({'question_id': id, 'answer': lower_bound_a})
    #             with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
    #                 json.dump(save_answer, f, indent=2)

    #     except Exception as e:
    #         save_answer.append({'question_id': id, 'answer': lower_bound_a})
    #         with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
    #             json.dump(save_answer, f, indent=2)

    qa_list = []
    for id in tqdm(question_ids):
        question = all_infos[id]['question']
        lower_bound_a = lower_bound_answer_dict[id]
        novel_a = novel_answer_dict[id]

        answer_list = [lower_bound_a, novel_a]

        qa_list.append([question, answer_list])
    
    start_time = datetime.now()
    print(f"Start time: {start_time.strftime('%H:%M:%S')}")
    
    answers = asyncio.run(call_all_text(qa_list, max_concurrent=args.max_concurrent))
    
    end_time = datetime.now()
    elapsed = end_time - start_time
    print(f"End time:   {end_time.strftime('%H:%M:%S')}")
    print(f"Elapsed:    {str(elapsed).split('.')[0]}")  # 초 단위까지만 표시
        
        # prompt, content = load_prompt_verification(question, answer_list)
        # answer = call_openai_api_only_text(prompt, content)
    for i in range(len(qa_list)):
        answer = answers[i]
        answer_list = qa_list[i][1]
        id = question_ids[i]
        try:
            idx = int(answer)
            if 0 <= idx < len(answer_list):
                save_answer.append({'question_id': id, 'answer': answer_list[idx]})
                with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
                    json.dump(save_answer, f, indent=2)
                
                if idx == 1:
                    save_novel_questions.append(id) 
            else:
                save_answer.append({'question_id': id, 'answer': answer_list[0]})
                with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
                    json.dump(save_answer, f, indent=2)

        except Exception as e:
            save_answer.append({'question_id': id, 'answer': answer_list[0]})
            with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
                json.dump(save_answer, f, indent=2)

    
    with open(os.path.join(save_path, "gpt_answer.json"), "w") as f:
        json.dump(save_answer, f, indent=2)
    with open(os.path.join(save_path, "novel_answer_ids.json"), "w") as f:
        json.dump(save_novel_questions, f, indent=2)