"""Validity of user-supplied masks is tied to the loaded image, not Cellpose."""
from dataclasses import replace


def same_segmentation(left, right):
    """Area limits select cells after inference; they do not invalidate raw masks."""
    if left is None or right is None:
        return left == right
    return (left[0] == right[0] and left[2:] == right[2:]
            and replace(left[1], min_area=15, max_area=800)
            == replace(right[1], min_area=15, max_area=800))


def is_imported(record, loaded):
    return loaded is not None and record is not None and record.get("source") == "masks" and record.get("loaded") is loaded


def mask_current(record, loaded, signature, state=None):
    if is_imported(record, loaded):
        return True
    return record is not None and not state and same_segmentation(record.get("signature"), signature)
