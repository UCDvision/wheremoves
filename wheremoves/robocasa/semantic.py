"""Qwen language prompts and SAM 3 masked-grid point selection."""

import json
import math
import re
import time

import numpy as np

PROTOCOL = "qwen_sam3_mask_grid_v1"
QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SAM = "facebook/sam3"
SAM_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
ROBOT_PROMPTS = ["robot arm", "robot gripper"]
SYSTEM_PROMPT = """Extract the physical objects needed for a robot's task from its instruction.
Return only a JSON array of short object names for image segmentation, at most 6.
Include manipulated objects, relevant parts (handles, knobs, buttons), and source/destination fixtures when mentioned.
Do not include actions, the robot, or objects not mentioned or implied by the instruction.
Examples:
Instruction: Put the apple in the bowl. Output: ["apple", "bowl"]
Instruction: Open the drawer. Output: ["drawer", "drawer handle"]
Instruction: Turn the stove knob on. Output: ["stove knob"]
Instruction: Press the microwave start button. Output: ["microwave button"]"""


def parse_objects(raw):
    """Validate and deduplicate object names, excluding the standard robot prompts."""
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end < start:
        raise ValueError("Qwen did not return a JSON array: " + raw)
    objects = json.loads(raw[start : end + 1])
    if (
        not isinstance(objects, list)
        or not objects
        or any(not isinstance(x, str) for x in objects)
    ):
        raise ValueError("Qwen object list must contain strings")
    result = []
    for name in objects:
        name = " ".join(name.strip().lower().split())
        if name and name not in result and name not in ROBOT_PROMPTS:
            result.append(name)
    if not result or len(result) > 6 or any(len(x) > 100 for x in result):
        raise ValueError("Invalid Qwen object list: " + raw)
    return result


class CaptionParser:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                QWEN,
                revision=QWEN_REVISION,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def inputs(self, caption):
        messages = [
            dict(role="system", content=SYSTEM_PROMPT),
            dict(role="user", content="Instruction: " + caption + "\nOutput:"),
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    def generate(self, inputs):
        from transformers import StoppingCriteria, StoppingCriteriaList

        tokenizer, start = self.tokenizer, inputs.input_ids.shape[1]

        class ObjectLimit(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                raw = tokenizer.decode(input_ids[0, start:], skip_special_tokens=True)
                return len(re.findall(r'"[^"\n]+"', raw)) >= 6 or "]" in raw

        return self.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=96,
            use_cache=True,
            pad_token_id=self.tokenizer.eos_token_id,
            stopping_criteria=StoppingCriteriaList([ObjectLimit()]),
        )

    def __call__(self, caption):
        import torch

        with torch.inference_mode():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            started = time.perf_counter()
            inputs = self.inputs(caption)
            output = self.generate(inputs)
            raw = self.tokenizer.decode(
                output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            )
            normalized = raw
            bounded = False
            # Generation can stop at the object or token limit before the
            # closing bracket. Keep only complete quoted names in that case.
            if "]" not in raw:
                names = re.findall(r'"([^"\n]+)"', raw)
                if names:
                    normalized = json.dumps(names[:6])
                    bounded = True
            objects = parse_objects(normalized)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        return dict(
            caption=caption,
            objects=objects,
            raw_output=raw,
            bounded_output=bounded,
            input_tokens=inputs.input_ids.shape[1],
            output_tokens=output.shape[1] - inputs.input_ids.shape[1],
            milliseconds=1000 * (time.perf_counter() - started),
        )


def grid_targets(width, height, k):
    _, rows, columns = min(
        (abs(math.log((width / c) / (height / r))), r, c)
        for r in range(1, k + 1)
        if k % r == 0
        for c in [k // r]
    )
    return np.asarray(
        [
            [(c + 0.5) * width / columns - 0.5, (r + 0.5) * height / rows - 0.5]
            for r in range(rows)
            for c in range(columns)
        ],
        np.float32,
    )


def mask_grid(masks, k):
    """Uniform image grid projected onto the mask union, with distinct pixels.

    Reserve one pixel per detected prompt to retain small task objects alongside
    the robot. Remaining grid targets use the same aspect-aware layout as Uniform.
    Short unions repeat only after every available mask pixel has been used.
    """
    masks = np.asarray(masks, bool)
    if masks.ndim != 3 or not len(masks) or k < 1:
        raise ValueError(
            "Expected nonempty [prompts,height,width] masks and positive K"
        )
    height, width = masks.shape[1:]
    union = masks.any(0)
    xy = np.stack(np.nonzero(union)[::-1], axis=1)
    if not len(xy):
        return grid_targets(width, height, k), dict(
            empty_mask_fallback=True, mask_pixels=0
        )
    used = np.zeros(len(xy), bool)
    selected = []
    for mask in masks:
        members = np.flatnonzero(mask[xy[:, 1], xy[:, 0]] & ~used)
        if not len(members) or len(selected) == k:
            continue
        center = xy[members].mean(0)
        index = members[np.square(xy[members] - center).sum(1).argmin()]
        selected.append(int(index))
        used[index] = True
    targets = grid_targets(width, height, k)
    # Cover targets farthest from reserved pixels first, avoiding extra points
    # near the prompt representatives when K is small.
    if selected:
        distance = np.square(targets[:, None] - xy[selected][None]).sum(-1).min(1)
        targets = targets[np.argsort(-distance, kind="stable")]
    for target in targets:
        if len(selected) == min(k, len(xy)):
            break
        distance = np.square(xy - target).sum(1)
        distance[used] = np.inf
        index = int(distance.argmin())
        selected.append(index)
        used[index] = True
    return xy[np.resize(selected, k)].astype(np.float32), dict(
        empty_mask_fallback=False,
        mask_pixels=len(xy),
        unique_raw_centers=min(k, len(xy)),
        repeated_mask_slots=max(0, k - len(xy)),
    )


def plan_from_masks(masks, pixels, k, total=256, maximum=5):
    """Snap query and policy points to the nearest masked pixel within the radius."""
    from scipy.spatial import cKDTree
    from .baselines import plan as uniform_plan

    masks, pixels = np.asarray(masks, bool), np.asarray(pixels)
    raw, info = mask_grid(masks, k)
    if info["empty_mask_fallback"]:
        from types import SimpleNamespace

        fallback = SimpleNamespace(method="uniform")
        result = uniform_plan(fallback, None, pixels, k, 0, total)
        result["info"].update(
            info, selector="qwen_sam3", fallback="uniform_no_detected_masks"
        )
        return result
    union = masks.any(0)
    inside = union[pixels[:, 1], pixels[:, 0]]
    candidates = np.flatnonzero(inside)

    def snap(points):
        indices = np.full(len(points), -1, np.int64)
        if len(candidates):
            distances, nearest = cKDTree(pixels[candidates]).query(points)
            valid = distances <= maximum
            indices[valid] = candidates[nearest[valid]]
        return indices

    centers = snap(raw)
    # Fill with another masked grid; reserve the selected K slots exactly.
    extra, _ = mask_grid(masks, total)
    chosen = [tuple(x) for x in raw]
    present = set(chosen)
    for point in extra:
        value = tuple(point)
        if value not in present and len(chosen) < total:
            chosen.append(value)
            present.add(value)
    target_raw = np.resize(np.asarray(chosen, np.float32), (total, 2))
    targets = snap(target_raw)
    parents = np.square(target_raw[:, None] - raw[None]).sum(-1).argmin(1)
    parents[:k] = np.arange(k)
    targets[:k] = centers
    labels = np.full(len(pixels), -1, np.int64)
    labels[inside] = np.square(pixels[inside, None] - raw[None]).sum(-1).argmin(1)
    info.update(
        selector="qwen_sam3",
        metric_protocol=PROTOCOL,
        snap_cap_px=maximum,
        candidate_pixels=len(pixels),
        masked_valid_pixels=int(inside.sum()),
        accepted_centers=int((centers >= 0).sum()),
        unique_centers=len(np.unique(centers[centers >= 0])),
        unique_selected_points=len(np.unique(targets[targets >= 0])),
        fill_rule="masked_grid_spatial_nearest_center",
        mandatory_center_slots=k,
    )
    return dict(
        centers=centers,
        targets=targets,
        parents=parents,
        labels=labels,
        raw_centers=raw,
        info=info,
    )


class SemanticSelection:
    method = "sam3"

    def __init__(self, device):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.device = device
        self.parser = CaptionParser(device)
        self.processor = Sam3Processor.from_pretrained(SAM, revision=SAM_REVISION)
        self.model = (
            Sam3Model.from_pretrained(
                SAM,
                revision=SAM_REVISION,
                dtype=torch.float32,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.prompts = {}

    def plan(self, rgb, pixels, k, caption):
        import torch

        if caption not in self.prompts:
            self.prompts[caption] = list(
                dict.fromkeys(ROBOT_PROMPTS + self.parser(caption)["objects"])
            )
        masks = []
        height, width = rgb.shape[:2]
        with torch.inference_mode(), torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
        ):
            image = self.processor(images=rgb, return_tensors="pt").to(self.device)
            vision = self.model.get_vision_features(pixel_values=image.pixel_values)
            for prompt in self.prompts[caption]:
                text = self.processor(text=prompt, return_tensors="pt").to(self.device)
                output = self.model(vision_embeds=vision, **text)
                result = self.processor.post_process_instance_segmentation(
                    output,
                    threshold=0.5,
                    mask_threshold=0.5,
                    target_sizes=[[height, width]],
                )[0]["masks"]
                masks.append(
                    result.any(0).cpu().numpy()
                    if len(result)
                    else np.zeros((height, width), bool)
                )
        return plan_from_masks(np.stack(masks), pixels, k)
