# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from pathlib import Path

DEFAULT_DATA_DIR: Path = Path(__file__).parent.parent.parent.resolve() / "prompts"

PROMPT_NAME_TO_PATH = {
    "mmbench": DEFAULT_DATA_DIR / Path("mmbench.txt"),
    "mmbench-extra": DEFAULT_DATA_DIR / Path("mmbench-extra.txt"),
    "blind-llm": DEFAULT_DATA_DIR / Path("blind-llm.txt"),
    "gpt4v": DEFAULT_DATA_DIR / Path("gpt4v.txt"),
    "claude3-vision": DEFAULT_DATA_DIR / Path("claude3-vision.txt"),
    "gemini-pro-vision": DEFAULT_DATA_DIR / Path("gemini-pro-vision.txt"),
}


def load_prompt(name: str):
    if name not in PROMPT_NAME_TO_PATH:
        raise ValueError("invalid prompt: {}".format(name))
    path = PROMPT_NAME_TO_PATH[name]
    with path.open("r") as f:
        return f.read().strip()
    

def load_prompt_args(name: str):
    # if name not in PROMPT_NAME_TO_PATH:
    #     raise ValueError("invalid prompt: {}".format(name))
    # path = PROMPT_NAME_TO_PATH[path_name]
    path= DEFAULT_DATA_DIR / Path("gpt4v.txt")
    with path.open("r") as f:
        return f.read().strip()


def load_prompt_update(question, rgb_imgs):
    sys_prompt = ""
    text = "You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.\n"
    text += "You will be shown a set of images that have been collected from a single location.\n"
    text += "Given a user query, you must output `text` to answer to the question asked by the user.\n"

    content = []

    content.append((text,))

    if len(rgb_imgs) == 0:
        content.append(("No Image is available\n",))
    else:
        for i in range(len(rgb_imgs)):
            content.append((f"Image {i} ", rgb_imgs[i]))
            content.append(("\n",))

    text = f"User Query: {question}"

    content.append((text,))
    
    text = "Output Format:\n"
    text += "Please provide your answer in the following format: 'Image i\n[Answer]', where i is the index of the image you choose. "
    text += "For example, if you choose the first image, you can return 'Image 0\nThe fruit bowl is on the kitchen counter.'. "

    content.append((text,))

    return sys_prompt, content


def load_prompt_multi(question, rgb_imgs):
    sys_prompt = ""
    text = "You are an intelligent visual grounding and question answering agent. I will describe an object or objects in an indoor space, and you must identify the matching target(s).\n"
    text += "You will be shown a set of images that have been collected from a single location.\n"
    text += "Given the user query, find all object instances that match the description. There may be zero, one, or multiple matching object instances. Do not force multiple answers if only one object matches. Use the image index that best shows each matching object instance.\n"
    text += "Do not answer each image with Yes or No. Do not return per-image classification results. Return only the matching object instances.\n"

    content = []

    content.append((text,))

    if len(rgb_imgs) == 0:
        content.append(("No Image is available\n",))
    else:
        for i in range(len(rgb_imgs)):
            content.append((f"Image {i} ", rgb_imgs[i]))
            content.append(("\n",))

    text = f"User Query: {question}"

    content.append((text,))
    
    text = "Output Format:\n"
    text += "Return only valid JSON. Do not include markdown, explanations, or any text outside the JSON.\n"
    text += "Return a JSON array of matching object instances. If there is one matching object, return an array with one object. If there are multiple matching objects, return one object per matching object. If no object matches the description, return an empty array [].\n"
    text += 'Each object must have exactly this schema: {"image": 0, "answer": "concise description of the matching object"}.\n'
    text += 'The "image" value must be an integer image index, not a string. The "answer" value should describe the matching object, not say only Yes or No.\n'
    text += 'Do not return outputs like "Image 0: Yes" or "Image 1: No".\n'
    text += 'Example with one match: [{"image": 0, "answer": "the chair next to the table"}]\n'
    text += 'Example with multiple matches: [{"image": 0, "answer": "the chair next to the table"}, {"image": 2, "answer": "the chair by the window"}]\n'
    text += 'Example with no match: []'

    content.append((text,))

    return sys_prompt, content


def load_prompt_multi_fix(question, rgb_imgs):
    sys_prompt = ""
    text = "You are an intelligent visual grounding agent. I will describe an object or objects in an indoor space, and you must identify which images contain matching target object instances.\n"
    text += "You will be shown a set of images that have been collected from a single location.\n"
    text += "Given the user query, decide independently for each image whether it contains a matching target object. There may be zero, one, or multiple matching images.\n"
    text += "Use 0-based image indices. The first image is Image 0, the second image is Image 1, and so on.\n"

    content = []

    content.append((text,))

    if len(rgb_imgs) == 0:
        content.append(("No Image is available\n",))
    else:
        for i in range(len(rgb_imgs)):
            content.append((f"Image {i} ", rgb_imgs[i]))
            content.append(("\n",))

    text = f"User Query: {question}"

    content.append((text,))

    text = "Output Format:\n"
    text += "For every image, return exactly one line in this format: 'Image i: Yes' or 'Image i: No'.\n"
    text += "Use 'Yes' only if that image contains a matching target object instance. Use 'No' if the target is not visible or does not match.\n"
    text += "Use 0-based image indices exactly as provided above. Do not use 1-based numbering and do not start from Image 1.\n"
    text += "Do not return JSON, markdown, explanations, or any text outside the image lines.\n"
    text += "Example:\nImage 0: No\nImage 1: No\nImage 2: Yes\n"

    content.append((text,))

    return sys_prompt, content

    

def load_prompt_single(question, rgb_imgs):
    sys_prompt = ""
    text = "You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.\n"
    text += "You will be shown a set of images that have been collected from a single location.\n"
    text += "Given a user query, you must output `text` to answer to the question asked by the user.\n"

    content = []

    content.append((text,))

    if len(rgb_imgs) == 0:
        content.append(("No Image is available\n",))
    else:
        for i in range(len(rgb_imgs)):
            content.append((f"Image {i} ", rgb_imgs[i]))
            content.append(("\n",))

    text = f"User Query: {question}"

    content.append((text,))

    
    return sys_prompt, content


def load_prompt_reasoning(question, rgb_imgs):
    sys_prompt = ""
    # text = "You are an intelligent question answering agent. I will ask you questions about an indoor space and you must provide an answer.\n"
    # text += "You will be shown a set of images that have been collected from a single location.\n"
    # text += "Given a user query, you must output `text` to answer to the question asked by the user.\n"

    text = "You are an intelligent question answering agent.\n"
    text += "You will be given a single image from an indoor environment and a question about that space.\n"
    text += "Your goal is NOT to directly answer the question, but to assess whether this image is appropriate for answering the question, and explain why.\n"
    text += "Instructions:\n"
    text += "1. Carefully observe the visible regions of the image.\n"
    text += "2. Ignore blurry, distorted, or floating regions that may appear due to 3D Gaussian Splatting artifacts.\n"
    text += "3. Focus on spatial layout, visible objects, and contextual cues that may support answering the question.\n"
    text += "4. In your response, describe whether the image contains sufficient and relevant visual evidence.\n"
    text += "Output format:\n"
    text += "Provide only a natural-language explanation.\n"


    content = []

    content.append((text,))

    if len(rgb_imgs) == 0:
        content.append(("No Image is available\n",))
    else:
        for i in range(len(rgb_imgs)):
            content.append((f"Image {i} ", rgb_imgs[i]))
            content.append(("\n",))

    text = f"User Query: {question}"

    content.append((text,))

    
    return sys_prompt, content


def load_prompt_multi(question, rgb_imgs):
    sys_prompt = ""
    text = "You are an intelligent question answering agent.\n"
    text += "You will be given several images from an indoor environment.\n"
    text += "For each image, answer the user's question independently.\n"
    text += "Do not compare the images or merge their information.\n"
    text += "Focus only on what is visible within each image.\n"
    text += "Provide one short, direct answer for each image.\n"
    text += "Output one line per image in the following format: 'Image i: [Answer]' where i is the image index.\n"
    text += "Do not include any explanations or reasoning steps."

    content = []

    content.append((text,))

    if len(rgb_imgs) == 0:
        content.append(("No Image is available\n",))
    else:
        for i in range(len(rgb_imgs)):
            content.append((f"Image {i} ", rgb_imgs[i]))
            # content.append(("\n",))
            content.append((f"Question: {question}\n",))


    # text = f"User Query: {question}"
    # content.append((text,))

    
    return sys_prompt, content



def load_prompt_only_text_ver2(question, sentences):
    sys_prompt = ""
    text = "You are a careful reasoning embodied agent.\n"
    text += "You will receive a user question and a list of candidate explanations (each with an index).\n"
    text += "Your task is to select the single explanation that is MOST helpful and directly relevant for answering the question.\n"
    text += "Decision rules (apply in order):\n"
    # text += "1. Carefully think through the reasoning process to compare each sentence with the question.\n"
    # text += "2. Decide which sentence best and most directly answers the question.:\n"
    # text += "3. If none of the sentences clearly stands out (e.g., all are similarly correct or similarly irrelevant), return index 0.\n"
    # text += "4. Think step-by-step internally, but output only the final integer index with no explanation or additional text.\n"
    text += "1) Match the question type (object/attribute/location/count/yes-no/function/spatial/etc.).\n"
    text += "2) Prefer explanations that are specific, concrete, and semantically aligned with the question; penalize vague or off-topic text.\n"
    text += "3) Prefer explanations that indicate clear visual evidence or explicit lack thereof (e.g., states that the key object is not visible) over generic statements.\n"
    text += "4) Penalize hallucinations or unsupported claims.\n"
    text += "5) If multiple candidates are equally good, choose the one with the **lowest index**.\n"
    text += "6) If none helps answer the question, select the explanation that most clearly states why it cannot be answered; if several do, choose the **lowest index**.\n"
    
    text += "Output constraint:\n"
    text += "Output ONLY the integer index of the selected explanation. No extra text."
    
    content = []

    content.append((text,))

    text = f"User Query: {question}"
    content.append((text,))

    sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(sentences)])
    text = "Candidate explanations: \n"
    text += sentence_str
    content.append((text,))

    text = "Return only the integer index of the best explanation."
    
    content.append((text,))
    

    return sys_prompt, content


def load_prompt_only_text_ver1(question, sentences):
    sys_prompt = ""
    text = "You are a reasoning agent that must select the most appropriate answer sentence to a given question.\n" 
    text += "You are given a user question and a list of candidate sentences (each with an index).\n" 
    # text += "Your task:\n" text += "Follow these rules strictly:\n" 
    # # text += "1. Carefully think through the reasoning process to compare each sentence with the question.\n" 
    # # text += "2. Decide which sentence best and most directly answers the question.:\n" 
    # # text += "3. If none of the sentences clearly stands out (e.g., all are similarly correct or similarly irrelevant), return index 0.\n" 
    # # text += "4. Think step-by-step internally, but output only the final integer index with no explanation or additional text.\n" 
    text += "1. Read the question and all candidate sentences with their indices.\n" 
    text += "2. For each sentence, judge how well it directly and specifically answers the question.\n" 
    text += "3. Prefer sentences that provide a concrete, direct, and semantically correct answer to the question.\n" 
    text += "4. If exactly one sentence is clearly better matched than all others, you MUST return its index.\n" 
    text += "5. Select the single sentence that best and most directly answers the question.\n" 
    text += "6. Always return the index of that sentence, even if several sentences are similar."
    
    content = []

    content.append((text,))

    text = f"User Query: {question}"
    content.append((text,))

    sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(sentences)])
    text = "Candidate sentences: \n"
    text += sentence_str
    content.append((text,))

    text = "Return: \n"
    text += "An integer index of the best answer sentence."
    content.append((text,))
    

    text = "Example behavior (follow this pattern):\n" 
    text += "User Query:\n" 
    text += "What color is the chair?\n" 
    text += "Candidate sentences:\n"
    text += "0: The chair is not clearly visible in the image.\n" 
    text += "1: I cannot see any chair in the picture.\n" 
    text += "2: The chair appears to be red.\n" 
    text += "3: The chair is behind the table.\n" 
    text += "Correct output:\n" 
    text += "2" 
    
    text += "User Query:\n" 
    text += "What is on the desk?\n" 
    text += "Candidate sentences:\n" 
    text += "0: There are some papers and a notebook.\n" 
    text += "1: There is a notebook and some papers.\n" 
    text += "2: Papers and a notebook are visible on the desk.\n" 
    text += "3: I can see documents and a small book.\n" 
    text += "(All sentences convey almost the same meaning, so any of them could be considered correct.)\n" 
    text += "Correct output:\n" 
    text += "0"

    return sys_prompt, content


def load_prompt_only_text(question, sentences):
    sys_prompt = ""
    text = "You are a reasoning agent that must select the most appropriate answer sentence to a given question.\n" 
    text += "You are given a user query and a list of candidate sentences (each with an index).\n" 
    # text += "Your task:\n" text += "Follow these rules strictly:\n" 
    # # text += "1. Carefully think through the reasoning process to compare each sentence with the question.\n" 
    # # text += "2. Decide which sentence best and most directly answers the question.:\n" 
    # # text += "3. If none of the sentences clearly stands out (e.g., all are similarly correct or similarly irrelevant), return index 0.\n" 
    # # text += "4. Think step-by-step internally, but output only the final integer index with no explanation or additional text.\n" 
    text += "1. Read the user query and all candidate sentences with their indices.\n" 
    text += "2. For each sentence, judge how well it directly and specifically answers the query.\n" 
    text += "3. Prefer sentences that provide a concrete, direct, and semantically correct answer to the user query.\n" 
    text += "4. If exactly one sentence is clearly better matched than all others, you MUST return its index.\n" 
    text += "5. Select the single sentence that best and most directly answers the user query.\n" 
    text += "6. Always return the index of that sentence, even if several sentences are similar."
    
    content = []

    content.append((text,))

    text = f"User Query: {question}"
    content.append((text,))

    sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(sentences)])
    text = "Candidate Sentences: \n"
    text += sentence_str
    content.append((text,))

    text = "Return: \n"
    text += "An integer index of the best answer sentence."
    content.append((text,))
    

    return sys_prompt, content


def load_prompt_text_image_ablation(question, sentences, rgb_imgs):
    sys_prompt = ""
    text = "You are a reasoning agent that must select the most appropriate answer sentence to a given question.\n" 
    text += "You are given a user query and a list of candidate sentences and paired images (each with an index).\n" 
    # text += "Your task:\n" text += "Follow these rules strictly:\n" 
    # # text += "1. Carefully think through the reasoning process to compare each sentence with the question.\n" 
    # # text += "2. Decide which sentence best and most directly answers the question.:\n" 
    # # text += "3. If none of the sentences clearly stands out (e.g., all are similarly correct or similarly irrelevant), return index 0.\n" 
    # # text += "4. Think step-by-step internally, but output only the final integer index with no explanation or additional text.\n" 
    text += "1. Read the user query and all candidate sentences with their indices and paired images.\n" 
    text += "2. For each sentence, judge how well it directly and specifically answers the query.\n" 
    text += "3. Prefer indices that provide a concrete, direct, and semantically correct answer to the user query.\n" 
    text += "4. If exactly one sentence is clearly better matched than all others, you MUST return its index.\n" 
    text += "5. Select the single sentence and paired image that best and most directly answers the user query.\n" 
    text += "6. Always return the index of that sentence and paired image, even if several sentences and images are similar."
    
    content = []

    content.append((text,))

    text = f"User Query: {question}"
    content.append((text,))

    sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(sentences)])
    text = "Candidate Sentences: \n"
    text += sentence_str
    content.append((text,))
    
    text = "Paired Images of Candidate Sentences: \n"
    for i in range(len(rgb_imgs)):
        content.append(f"Image {i} \n{rgb_imgs[i]}")
        content.append(("\n",))

    text = "Return: \n"
    text += "An integer index of the best answer sentence."
    content.append((text,))
    

    return sys_prompt, content    


def load_prompt_image_ablation(question, rgb_imgs):
    sys_prompt = ""
    text = "You are a reasoning agent that must select the most appropriate answer sentence to a given question.\n" 
    text += "You are given a user query and a list of candidate images (each with an index).\n" 
    # text += "Your task:\n" text += "Follow these rules strictly:\n" 
    # # text += "1. Carefully think through the reasoning process to compare each sentence with the question.\n" 
    # # text += "2. Decide which sentence best and most directly answers the question.:\n" 
    # # text += "3. If none of the sentences clearly stands out (e.g., all are similarly correct or similarly irrelevant), return index 0.\n" 
    # # text += "4. Think step-by-step internally, but output only the final integer index with no explanation or additional text.\n" 
    text += "1. Read the user query and see all candidate images with their indices.\n" 
    text += "2. For each image, judge how well it directly and specifically answers the query.\n" 
    text += "3. Prefer images that provide a concrete, direct, and semantically correct answer to the user query.\n" 
    text += "4. If exactly one image is clearly better matched than all others, you MUST return its index.\n" 
    text += "5. Select the single image that best and most directly answers the user query.\n" 
    text += "6. Always return the index of that image, even if several images are similar."
    
    content = []

    content.append((text,))

    text = f"User Query: {question}"
    content.append((text,))

    # sentence_str = "\n".join([f"{i}: {s}" for i, s in enumerate(sentences)])
    # text = "Candidate Sentences: \n"
    # text += sentence_str
    # content.append((text,))
    
    text = "Candidate Images: \n"
    for i in range(len(rgb_imgs)):
        content.append(f"Image {i} \n{rgb_imgs[i]}")
        content.append(("\n",))

    text = "Return: \n"
    text += "An integer index of the best answer sentence."
    content.append((text,))
    

    return sys_prompt, content        


def load_prompt_img_sentence(question, img_sentence):
    sys_prompt = ""
    text = "You are a visual reasoning agent for embodied tasks.\n"
    text += "You will be given several images from an indoor environment, each optionally accompanied by an initial text hint.\n"
    text += "Your task is to answer the given user query by observing the images carefully.\n"
    text += "Your task:\n"
    # text += "1. Carefully think through the reasoning process to compare each sentence with the question.\n"
    # text += "2. Decide which sentence best and most directly answers the question.:\n"
    # text += "3. If none of the sentences clearly stands out (e.g., all are similarly correct or similarly irrelevant), return index 0.\n"
    # text += "4. Think step-by-step internally, but output only the final integer index with no explanation or additional text.\n"
    text += "- Carefully observe all images and their content to answer the given query.\n"
    text += "- Use the images as the primary and most reliable source of evidence.\n"
    text += "- Treat the hints as secondary references; they may be incomplete or contain errors.\n"
    text += "- Images are rendered with 3D Gaussian Splatting and may include artifacts such as floating blobs, noise, or broken geometry.\n"
    text += "- Ignore those corrupted regions and rely only on coherent, visually reliable areas when reasoning.\n"
    text += "- Do not explain your reasoning. Output only the final, concise answer as plain text.\n"

    content = []

    content.append((text))

    if len(img_sentence) == 0:
        content.append(("No image or hint is provided.\n",))
        # content.append(("No image or hint is provided. Answer only based on the question.\n",))
    else:
        for i in range(len(img_sentence)):
            content.append((f"Image {i} ", img_sentence[i][0]))
            content.append(("\n",))
            content.append((f"Hint for Image {i} \n"))
            content.append((f"{img_sentence[i][1]}\n"))

    text = f"User Query: {question}"

    content.append((text,))

    # text = "Please provide your answer in the following format: 'Image i\n[Answer]', where i is the index of the image you choose. "
    # text += "For example, if you choose the first image, you can return 'Image 0\nThe fruit bowl is on the kitchen counter.'. "
    # content.append((text,))

    
    return sys_prompt, content