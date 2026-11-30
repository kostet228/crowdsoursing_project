import json
import re

from geometry import filter_detections, normalized_box


class OutputError(ValueError):
    def __init__(self, message, raw):
        super().__init__(message)
        self.raw = raw


def complete_json_prefix(body):
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"\s*")
    objects = []
    end = 1
    while end < len(body):
        start = whitespace.match(body, end).end()
        if start == len(body):
            break
        if body[start] not in "{[":
            raise ValueError("Expected a box in the truncated array")
        try:
            item, end = decoder.raw_decode(body, start)
        except json.JSONDecodeError as error:
            if error.pos != len(body) and error.msg != "Unterminated string starting at":
                raise
            break
        objects.append(item)
        end = whitespace.match(body, end).end()
        if end < len(body):
            if body[end] != ",":
                raise ValueError("Expected a comma in the truncated array")
            end += 1
    if not objects:
        raise ValueError("No complete boxes in the truncated array")
    return objects


def decode_qwen_array(body, at_token_limit):
    try:
        return json.loads(body)
    except json.JSONDecodeError as error:
        if not body.startswith("["):
            raise
        if error.msg == "Extra data" and body[error.pos:error.pos + 1] == ",":
            try:
                return json.loads("[" + body + "]")
            except json.JSONDecodeError:
                if at_token_limit:
                    return complete_json_prefix("[" + body)
                raise
        if at_token_limit:
            return complete_json_prefix(body)
        raise


def parse_qwen(text, *, at_token_limit=False):
    body = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, flags=re.IGNORECASE | re.DOTALL)
    if fence:
        body = fence.group(1)
    elif at_token_limit:
        opening, separator, remainder = body.partition("\n")
        if separator and opening.strip().lower() in ("```json", "```"):
            body = remainder.lstrip()
    body = re.sub(r'("box"\s*:\s*\[[0-9eE+.,\s-]+\])"(?=\s*[,}])', r"\1", body)
    try:
        objects = decode_qwen_array(body, at_token_limit)
        if not isinstance(objects, list):
            raise ValueError("Expected a JSON list")
        if len(objects) == 4 and all(type(value) in (int, float) for value in objects):
            objects = [objects]
        boxes = []
        for item in objects:
            box_format = "xyxy"
            if isinstance(item, list):
                coords = item
            elif isinstance(item, dict) and isinstance(item.get("bbox_format"), list):
                coords = item.get("box", item["bbox_format"])
            elif isinstance(item, dict) and "box" in item:
                box_format = item.get("bbox_format", "xyxy")
                coords = item["box"]
            else:
                coords = item["bbox_2d"]
            if not isinstance(coords, list) or len(coords) != 4:
                raise ValueError("Expected four coordinates")
            if any(type(x) not in (float, int) for x in coords):
                raise ValueError("Coordinates must be numeric")
            if box_format != "xyxy":
                numeric_format_label = (
                    isinstance(box_format, str)
                    and re.fullmatch(r"\s*\d+(?:\s*,\s*\d+){3}\s*", box_format)
                )
                if not numeric_format_label:
                    raise ValueError("Expected xyxy coordinates")
            if any(not 0 <= x <= 1000 for x in coords):
                raise ValueError("Coordinates must be in [0, 1000]")
            box = normalized_box(coords, 1000, 1000)
            if box is None:
                raise ValueError("Degenerate output box")
            boxes.append(box)
        return boxes
    except (KeyError, TypeError, ValueError) as error:
        raise OutputError(f"Qwen parse error: {error}", text) from error


class Predictor:
    def __init__(self, config, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, Qwen3VLForConditionalGeneration, set_seed

        self.config, self.device, self.torch = config, device, torch
        repo = config.get("repo") or config["model_id"]
        revision = config["revision"]
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError("Use configs.lock.json with pinned model revisions")
        self.family = config.get("family") or config["backend"]
        if "seed" in config:
            set_seed(config["seed"])
        if config.get("load_in_4bit", False):
            raise ValueError("This runner expects unquantized weights")
        options = {"revision": revision, "use_safetensors": True}
        self.processor = AutoProcessor.from_pretrained(repo, revision=revision, use_fast=False)
        dtype = getattr(torch, config.get("weight_dtype", "float16"))
        if self.family == "qwen":
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                repo, dtype=dtype, attn_implementation="sdpa", **options,
            )
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": config["prompt"]},
            ]}]
            self.text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            if self.family == "dino":
                options["disable_custom_kernels"] = True
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(repo, dtype=dtype, **options)
        self.model.to(device).eval()

    def __call__(self, image):
        with self.torch.inference_mode():
            if self.family == "qwen":
                return self._qwen(image)
            return self._detect(image)

    def _detect(self, image):
        config = self.config
        text = config["prompt"] if self.family == "dino" else [[config["prompt"]]]
        encoded = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        outputs = self.model(**encoded)
        if self.family == "dino":
            result = self.processor.post_process_grounded_object_detection(
                outputs, input_ids=encoded.input_ids, threshold=0.20,
                text_threshold=config["text_threshold"], target_sizes=[(image.height, image.width)],
            )[0]
        else:
            result = self.processor.post_process_object_detection(
                outputs, threshold=0.02, target_sizes=[(image.height, image.width)],
            )[0]
        scores = result["scores"].float().cpu().tolist()
        coords = result["boxes"].float().cpu().tolist()
        candidates = []
        for score, points in zip(scores, coords, strict=True):
            box = normalized_box(points, image.width, image.height)
            if box is not None:
                candidates.append({"box": box, "score": score})
        return {"candidates": candidates}

    def _qwen(self, image):
        from PIL.Image import Resampling

        if "max_edge" in self.config:
            image.thumbnail((self.config["max_edge"],) * 2, Resampling.LANCZOS)
        pixel_limits = {key: self.config[key] for key in ("min_pixels", "max_pixels") if key in self.config}
        encoded = self.processor(
            text=[self.text], images=[image], images_kwargs=pixel_limits, return_tensors="pt",
        ).to(self.device)
        generated = self.model.generate(
            **encoded, do_sample=False, max_new_tokens=self.config["max_new_tokens"],
        )
        new_tokens = generated[:, encoded.input_ids.shape[1]:]
        text = self.processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        count = new_tokens.shape[1]
        boxes = parse_qwen(text, at_token_limit=count == self.config["max_new_tokens"])
        if "nms_iou" in self.config:
            candidates = [{"box": box, "score": 1.0} for box in boxes]
            boxes = filter_detections(candidates, {"confidence": 0.0, "nms_iou": self.config["nms_iou"]})
        return {"boxes": boxes, "text": text, "new_tokens": count}
