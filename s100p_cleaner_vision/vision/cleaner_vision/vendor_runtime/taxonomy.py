from __future__ import annotations


LEAF_NAMES = {"leaf", "leaves", "fallen leaf", "fallen leaves", "leaf pile"}
PLASTIC_NAMES = {
    "other plastic bottle", "clear plastic bottle", "plastic bottle cap",
    "disposable plastic cup", "other plastic cup", "plastic lid", "other plastic",
    "plastic film", "six pack rings", "garbage bag", "other plastic wrapper",
    "single-use carrier bag", "polypropylene bag", "crisp packet", "spread tub",
    "tupperware", "disposable food container", "other plastic container",
    "plastic glooves", "plastic gloves", "plastic utensils", "plastic straw",
    "plastified paper bag", "squeezable tube",
}
PAPER_NAMES = {
    "toilet tube", "other carton", "egg carton", "drink carton", "corrugated carton",
    "meal carton", "pizza box", "paper cup", "magazine paper", "tissues",
    "wrapping paper", "normal paper", "paper bag", "paper straw",
}
METAL_GLASS_NAMES = {
    "aluminium foil", "aluminum foil", "glass bottle", "metal bottle cap",
    "broken glass", "food can", "aerosol", "drink can", "glass cup", "glass jar",
    "metal lid", "pop tab", "scrap metal",
}
ORGANIC_NAMES = {"food waste", "organic", "peel", "fruit peel"}
BULKY_OTHER_NAMES = {
    "battery", "aluminium blister pack", "carded blister pack", "foam cup",
    "foam food container", "rope & strings", "shoe", "styrofoam piece",
    "unlabeled litter", "cigarette", "bulky other", "bulky_other",
}
ANIMAL_NAMES = {
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
}


def normalize_label(label: str) -> str:
    """Collapse public-dataset taxonomies into cleaning-action classes."""
    key = label.strip().lower().replace("_", " ")
    if key in LEAF_NAMES:
        return "leaf"
    if key in PLASTIC_NAMES:
        return "plastic"
    if key in PAPER_NAMES:
        return "paper"
    if key in METAL_GLASS_NAMES:
        return "metal_glass"
    if key in ORGANIC_NAMES:
        return "organic"
    if key in BULKY_OTHER_NAMES:
        return "bulky_other"
    if key in ANIMAL_NAMES:
        return "animal"
    return label.strip().lower().replace(" ", "_")
