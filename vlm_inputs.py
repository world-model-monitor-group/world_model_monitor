"""Outcome-blind image transforms for failure-monitor experiments.

The fixed manipulation crop is deliberately camera-calibrated rather than label- or event-dependent.
Every event, class, source, and observation time receives exactly the same normalized crop.  This
avoids using the simulator outcome (or an injection name) to choose what the monitor sees.
"""

from PIL import Image


CROP_MODES = ("none", "fixed_manipulation")

# Normalized (left, top, right, bottom) coordinates.  The LIBERO agent camera is fixed and the
# grasp interaction occurs in this central/right workspace region.  The wrist view is already a
# close sensor and is kept whole; cropping it risks removing a target that can enter from any edge.
FIXED_MANIPULATION_BOXES = {
    "agentview": (0.25, 0.08, 0.96, 0.92),
    "wrist": (0.0, 0.0, 1.0, 1.0),
}


def normalized_box_to_pixels(size, normalized_box):
    """Convert a normalized crop to a valid integer PIL box."""
    width, height = size
    left, top, right, bottom = normalized_box
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        raise ValueError(f"invalid normalized crop box {normalized_box}")
    box = (
        max(0, min(width - 1, round(left * width))),
        max(0, min(height - 1, round(top * height))),
        max(1, min(width, round(right * width))),
        max(1, min(height, round(bottom * height))),
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"crop {normalized_box} is empty for image size {size}")
    return box


def apply_evidence_crop(image, camera, crop_mode="none"):
    """Return a new RGB image transformed according to the predeclared crop recipe."""
    if crop_mode not in CROP_MODES:
        raise ValueError(f"unknown crop mode {crop_mode!r}")
    if camera not in FIXED_MANIPULATION_BOXES:
        raise ValueError(f"unknown camera {camera!r}")
    if crop_mode == "none":
        return image.copy()
    box = normalized_box_to_pixels(image.size, FIXED_MANIPULATION_BOXES[camera])
    return image.crop(box)


def crop_recipe(crop_mode, cameras=("agentview", "wrist")):
    """Serializable provenance for run_config.json."""
    if crop_mode not in CROP_MODES:
        raise ValueError(f"unknown crop mode {crop_mode!r}")
    return {
        "mode": crop_mode,
        "selection": "fixed_camera_calibration_no_labels_no_event_metadata",
        "boxes_normalized": {
            camera: (list(FIXED_MANIPULATION_BOXES[camera]) if crop_mode != "none"
                     else [0.0, 0.0, 1.0, 1.0])
            for camera in cameras
        },
        "note": ("agentview keeps the fixed LIBERO manipulation region; wrist remains full frame"
                 if crop_mode == "fixed_manipulation" else "unmodified full frames"),
    }


