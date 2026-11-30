import math

FIELDS = ("left", "top", "width", "height")


def check_box(box):
    values = [box[field] for field in FIELDS]
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in values):
        raise ValueError(f"Non-finite or non-numeric box: {box}")
    x, y, width, height = values
    if not (0 <= x <= 1 and 0 <= y <= 1 and width > 0 and height > 0):
        raise ValueError(f"Non-positive or out-of-range box: {box}")
    if x + width > 1 + 1e-9 or y + height > 1 + 1e-9:
        raise ValueError(f"Box extends outside the image: {box}")
    return box


def normalized_box(corners, width=1, height=1):
    x0, y0, x1, y1 = corners
    scaled = x0 / width, y0 / height, x1 / width, y1 / height
    if not all(math.isfinite(v) for v in scaled):
        raise ValueError("Non-finite model coordinates")
    left, top, right, bottom = (min(max(v, 0.0), 1.0) for v in scaled)
    if right <= left or bottom <= top:
        return None
    return dict(left=left, top=top, width=right - left, height=bottom - top)


def iou(a, b):
    ax, ay, aw, ah = (a[field] for field in FIELDS)
    bx, by, bw, bh = (b[field] for field in FIELDS)
    inter = (max(0, min(ax + aw, bx + bw) - max(ax, bx)) *
             max(0, min(ay + ah, by + bh) - max(ay, by)))
    return inter / (aw * ah + bw * bh - inter)


def filter_detections(candidates, config):
    accepted = []
    for candidate in sorted(candidates, key=lambda c: c["score"], reverse=True):
        if candidate["score"] < config["confidence"]:
            break
        box = candidate["box"]
        if all(iou(box, previous) <= config["nms_iou"] for previous in accepted):
            accepted.append(box)
    return accepted


def maximum_matches(expected, predicted, threshold):
    edges = []
    for truth in expected:
        eligible = [(iou(truth, pred), index) for index, pred in enumerate(predicted)]
        edges.append([index for overlap, index in sorted(eligible, reverse=True) if overlap >= threshold])
    owners = {}

    def augment(truth_index, seen):
        for pred_index in edges[truth_index]:
            if pred_index in seen:
                continue
            seen.add(pred_index)
            if pred_index not in owners or augment(owners[pred_index], seen):
                owners[pred_index] = truth_index
                return True
        return False

    for truth_index in range(len(expected)):
        augment(truth_index, set())
    return sorted((truth_index, pred_index) for pred_index, truth_index in owners.items())
