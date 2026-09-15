from __future__ import annotations

from typing import Any, Iterable

from .tracker import CandidateDetection


# The HBM output channels use the canonical COCO 80-class order.  Prefixing
# the names keeps this low-level tensor contract distinct from cleaner-vision's
# much smaller public obstacle taxonomy and prevents generic taxonomy
# normalisation (for example ``dog`` -> ``animal``) from changing a channel
# index before the explicit collapse below.
COCO80_INTERNAL_NAMES = (
    "coco_person", "coco_bicycle", "coco_car", "coco_motorcycle",
    "coco_airplane", "coco_bus", "coco_train", "coco_truck", "coco_boat",
    "coco_traffic_light", "coco_fire_hydrant", "coco_stop_sign",
    "coco_parking_meter", "coco_bench", "coco_bird", "coco_cat", "coco_dog",
    "coco_horse", "coco_sheep", "coco_cow", "coco_elephant", "coco_bear",
    "coco_zebra", "coco_giraffe", "coco_backpack", "coco_umbrella",
    "coco_handbag", "coco_tie", "coco_suitcase", "coco_frisbee", "coco_skis",
    "coco_snowboard", "coco_sports_ball", "coco_kite", "coco_baseball_bat",
    "coco_baseball_glove", "coco_skateboard", "coco_surfboard",
    "coco_tennis_racket", "coco_bottle", "coco_wine_glass", "coco_cup",
    "coco_fork", "coco_knife", "coco_spoon", "coco_bowl", "coco_banana",
    "coco_apple", "coco_sandwich", "coco_orange", "coco_broccoli",
    "coco_carrot", "coco_hot_dog", "coco_pizza", "coco_donut", "coco_cake",
    "coco_chair", "coco_couch", "coco_potted_plant", "coco_bed",
    "coco_dining_table", "coco_toilet", "coco_tv", "coco_laptop", "coco_mouse",
    "coco_remote", "coco_keyboard", "coco_cell_phone", "coco_microwave",
    "coco_oven", "coco_toaster", "coco_sink", "coco_refrigerator", "coco_book",
    "coco_clock", "coco_vase", "coco_scissors", "coco_teddy_bear",
    "coco_hair_drier", "coco_toothbrush",
)

OBSTACLE_CLASS_TABLE = {0: "person", 1: "vehicle", 2: "animal"}

_PERSON = frozenset({"coco_person"})
_VEHICLE = frozenset({
    "coco_bicycle", "coco_car", "coco_motorcycle", "coco_bus", "coco_train",
    "coco_truck",
})
_ANIMAL = frozenset({
    "coco_bird", "coco_cat", "coco_dog", "coco_horse", "coco_sheep",
    "coco_cow", "coco_elephant", "coco_bear", "coco_zebra", "coco_giraffe",
})
_COLLAPSE = {
    **{name: (0, "person") for name in _PERSON},
    **{name: (1, "vehicle") for name in _VEHICLE},
    **{name: (2, "animal") for name in _ANIMAL},
}
COCO_DYNAMIC_INTERNAL_NAMES = tuple(
    name for name in COCO80_INTERNAL_NAMES if name in _COLLAPSE
)


class COCODynamicObstacleBackend:
    """Keep only COCO classes that can move into the cleaner's path.

    Static structures and small household objects are intentionally ignored
    here.  The independently trained ROADWork segmentation model supplies
    static obstacle evidence; this backend fills its measured dynamic-recall
    gap without broadening the map protocol to 80 classes.
    """

    class_table = OBSTACLE_CLASS_TABLE

    def __init__(self, backend: Any) -> None:
        if tuple(getattr(backend, "class_names", ())) != COCO80_INTERNAL_NAMES:
            raise ValueError("COCO obstacle backend requires the canonical 80-channel contract")
        if not hasattr(backend, "model_info") or not hasattr(backend, "predict"):
            raise TypeError("wrapped backend must expose model_info and predict")
        self._backend = backend
        self.model_info = backend.model_info
        # Benchmark/report code may inspect the verified HBM runtime contract.
        self._detector = getattr(backend, "_detector", None)

    def predict(self, image: Any) -> tuple[list[CandidateDetection], dict[str, float]]:
        detections, timing = self._backend.predict(image)
        output: list[CandidateDetection] = []
        for item in detections:
            collapsed = _COLLAPSE.get(item.class_name)
            if collapsed is None:
                continue
            class_id, class_name = collapsed
            candidate = CandidateDetection(
                class_id=class_id,
                class_name=class_name,
                score=item.score,
                bbox_xyxy_px=item.bbox_xyxy_px,
                polygon_xy_px=item.polygon_xy_px,
            )
            candidate.validate()
            output.append(candidate)
        return output, timing


def dynamic_source_classes() -> dict[str, tuple[str, ...]]:
    """Serializable audit description of the deliberately narrow collapse."""
    return {
        "person": tuple(sorted(_PERSON)),
        "vehicle": tuple(sorted(_VEHICLE)),
        "animal": tuple(sorted(_ANIMAL)),
    }
