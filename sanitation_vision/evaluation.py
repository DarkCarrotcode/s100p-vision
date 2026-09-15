from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


def bbox_iou(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def metrics(self) -> dict[str, float | int]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "precision": precision, "recall": recall, "f1": f1}


def evaluate_records(ground_truth: list[dict], predictions: list[dict], iou_threshold: float = 0.5) -> dict:
    """Greedy score-ordered matching by image and class."""
    gt_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pred_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in ground_truth:
        gt_by_key[(str(item["image_id"]), item["label"])].append(item)
    for item in predictions:
        pred_by_key[(str(item["image_id"]), item["label"])].append(item)

    per_class: dict[str, Counts] = defaultdict(Counts)
    keys = set(gt_by_key) | set(pred_by_key)
    for key in keys:
        label = key[1]
        truths = gt_by_key[key]
        matched = set()
        for prediction in sorted(pred_by_key[key], key=lambda x: float(x.get("score", 0.0)), reverse=True):
            candidates = [(bbox_iou(prediction["bbox_xyxy"], truth["bbox_xyxy"]), i) for i, truth in enumerate(truths) if i not in matched]
            best_iou, best_index = max(candidates, default=(0.0, -1))
            if best_iou >= iou_threshold:
                matched.add(best_index)
                per_class[label].tp += 1
            else:
                per_class[label].fp += 1
        per_class[label].fn += len(truths) - len(matched)

    total = Counts()
    result_classes = {}
    for label, counts in sorted(per_class.items()):
        result_classes[label] = counts.metrics()
        total.tp += counts.tp
        total.fp += counts.fp
        total.fn += counts.fn
    return {"iou_threshold": iou_threshold, "micro": total.metrics(), "per_class": result_classes}

