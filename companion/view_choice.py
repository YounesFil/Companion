"""Compare reachable views of independently tracked subjects with the local VLM."""

import math

from .visual_batch import shared_images


def target_images(images, row, view):
    """Each crop follows one trajectory. Unknown earlier positions stay blank."""
    from PIL import Image

    positions = (view[:2], view[2:4], row[1:3])
    sequence = []
    for image, (x, y) in zip(images, positions, strict=True):
        if x < 0:
            sequence.append(Image.new("RGB", (128, 128)))
            continue
        w, h = image.size
        side = round(min(w, h) * .65)
        left = round(w*x/100 - side/2)
        top = round(h*y/100 - side/2)
        crop = image.crop((left, top, left+side, top+side)).resize((128, 128))
        sequence.append(crop)
    return sequence


def questions(row, view):
    kind, *_, outcome = row
    name = "human face" if kind == "company" else kind.replace("_", " ")
    check = f"Is there a {name} near the center of this picture?"
    if kind == "movement":
        check = "Is a distinct real subject visible near the center of this picture?"
    history = {"new": "This is a new subject.", "observed": "You have already watched this subject.",
               "satisfied": "You have already examined this subject.", "blocked": "Your last approach failed."}
    gap, next_gap = view[-2:]
    if next_gap < 0:
        route = "The path is blocked."
    elif next_gap < gap:
        route = "You can safely move closer in the picture."
    else:
        route = "You are already as close in the picture as the alternative viewpoint."
    context = (f"You are a curious small flying animal. You see a {name}. "
               f"{history.get(outcome, 'Your last interaction ended as '+outcome+'.')} {route} ")
    return check, context + "Is flying closer safe and useful right now?", context + "Is it best to stay where you are?"


def choose(scores, views):
    """An invisible subject cannot compete. Never break an evidence tie by list order."""
    proposals = []
    for i, ((visible, inspect, watch), view) in enumerate(zip(scores, views, strict=True)):
        if visible <= 0 or not all(map(math.isfinite, (visible, inspect, watch))):
            continue
        can_fly = view[-1] >= 0
        if can_fly and inspect == watch:
            continue
        fly = can_fly and inspect > watch
        evidence = inspect if fly else watch
        if evidence > 0:
            proposals.append((evidence, "inspect" if fly else "watch", i+1))
    proposals.sort(reverse=True)
    if not proposals or (len(proposals) > 1 and proposals[0][0] == proposals[1][0]):
        return "abstain"
    _, action, target = proposals[0]
    return f"{action} {target}"


def plan(processor, model, images, options, views):
    import torch

    prompts, crops = [], []
    for row, view in zip(options, views, strict=True):
        sequence = target_images(images, row, view)
        for index, question in enumerate(questions(row, view)):
            batch = sequence if index else sequence[-1:]
            crops.extend(batch)
            content = [{"type": "image"} for _ in batch] + [{"type": "text", "text": question + " Answer Yes or No."}]
            prompts.append(processor.apply_chat_template([{"role": "user", "content": content}],
                                                         add_generation_prompt=True, tokenize=False))
    yes, no = (processor.tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No"))
    if len(yes) != 1 or len(no) != 1:
        raise ValueError("Expected single-token decisions")
    inputs = processor(text=prompts, images=crops, padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode(), shared_images(model, crops):
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        scores = (logits[:, yes[0]] - logits[:, no[0]]).reshape(-1, 3).tolist()
    return {"objective": choose(scores, views)}
