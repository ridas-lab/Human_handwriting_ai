import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parents[1]
)


PAIRS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "training_pairs"
    / "training_pairs.json"
)


OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "training_ready"
)


IMAGES_DIR = (
    OUTPUT_DIR
    / "images"
)


TRAIN_PATH = (
    OUTPUT_DIR
    / "train.json"
)


VAL_PATH = (
    OUTPUT_DIR
    / "val.json"
)


SUMMARY_PATH = (
    OUTPUT_DIR
    / "dataset_summary.json"
)


# ============================================================
# SETTINGS
# ============================================================

# 80/20 split

TRAIN_RATIO = 0.80

SEED = 42


# All training images will have this handwriting height.
#
# We preserve aspect ratio.

TARGET_HEIGHT = 128


# Add a little white space around the handwriting.

PADDING_X = 15

PADDING_Y = 12


# Minimum usable dimensions.

MIN_WIDTH = 20

MIN_HEIGHT = 10


# ============================================================
# CHECK INPUT
# ============================================================

if not PAIRS_PATH.exists():

    raise FileNotFoundError(
        f"training_pairs.json not found:\n"
        f"{PAIRS_PATH}\n\n"
        f"Complete 8D first."
    )


# ============================================================
# RESET OUTPUT
# ============================================================

if OUTPUT_DIR.exists():

    shutil.rmtree(
        OUTPUT_DIR
    )


IMAGES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD PAIRS
# ============================================================

with open(
    PAIRS_PATH,
    "r",
    encoding="utf-8"
) as file:

    pairs = json.load(
        file
    )


if not isinstance(
    pairs,
    list
):

    raise ValueError(
        "training_pairs.json must contain a list."
    )


print()
print("=" * 65)
print(
    "8E - PREPARING TRAINING DATA"
)
print("=" * 65)

print()

print(
    f"Input pairs: {len(pairs)}"
)

print()


# ============================================================
# BASIC VALIDATION
# ============================================================

valid_pairs = []

invalid_pairs = []


for pair in pairs:

    # --------------------------------------------------------
    # Required fields
    # --------------------------------------------------------

    required_fields = [
        "id",
        "image",
        "text"
    ]


    missing = [
        field
        for field in required_fields
        if field not in pair
    ]


    if missing:

        invalid_pairs.append({
            "id": pair.get(
                "id",
                None
            ),
            "reason": (
                "Missing fields: "
                +
                ", ".join(
                    missing
                )
            )
        })

        continue


    # --------------------------------------------------------
    # Text validation
    # --------------------------------------------------------

    text = str(
        pair["text"]
    ).strip()


    if not text:

        invalid_pairs.append({
            "id": pair["id"],
            "reason": "Empty transcription"
        })

        continue


    # --------------------------------------------------------
    # Image path
    # --------------------------------------------------------

    image_path = Path(
        pair["image"]
    )


    # Windows paths saved in JSON should work directly.
    #
    # If a relative path somehow exists, resolve it from
    # the project root.

    if not image_path.is_absolute():

        image_path = (
            BASE_DIR
            /
            image_path
        )


    if not image_path.exists():

        invalid_pairs.append({
            "id": pair["id"],
            "reason": (
                "Image not found: "
                f"{image_path}"
            )
        })

        continue


    valid_pairs.append({

        "original_id": pair["id"],

        "image_path": image_path,

        "text": text

    })


print(
    f"Valid pairs: {len(valid_pairs)}"
)

print(
    f"Invalid pairs: {len(invalid_pairs)}"
)


# ============================================================
# STOP IF TOO FEW PAIRS
# ============================================================

if len(valid_pairs) < 2:

    raise RuntimeError(
        "Not enough valid pairs to create a dataset."
    )


# ============================================================
# CREATE TRAINING IMAGE
# ============================================================

def prepare_image(
    image_path
):

    # --------------------------------------------------------
    # Read as grayscale
    # --------------------------------------------------------

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )


    if image is None:

        raise ValueError(
            f"Could not read image:\n"
            f"{image_path}"
        )


    # --------------------------------------------------------
    # Make handwriting mask
    #
    # Otsu works well here because these are already-clean
    # continuous-line crops.
    # --------------------------------------------------------

    _, mask = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV
        +
        cv2.THRESH_OTSU
    )


    # --------------------------------------------------------
    # Remove tiny connected components
    # --------------------------------------------------------

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )


    cleaned_mask = np.zeros_like(
        mask
    )


    for component_id in range(
        1,
        count
    ):

        area = int(
            stats[
                component_id,
                cv2.CC_STAT_AREA
            ]
        )


        if area >= 8:

            cleaned_mask[
                labels == component_id
            ] = 255


    # --------------------------------------------------------
    # Find actual handwriting bounding box
    # --------------------------------------------------------

    ys, xs = np.where(
        cleaned_mask > 0
    )


    if len(xs) == 0:

        raise ValueError(
            f"No handwriting found in:\n"
            f"{image_path}"
        )


    x1 = max(
        0,
        int(
            xs.min()
        )
        -
        PADDING_X
    )


    y1 = max(
        0,
        int(
            ys.min()
        )
        -
        PADDING_Y
    )


    x2 = min(
        image.shape[1],
        int(
            xs.max()
        )
        +
        PADDING_X
        +
        1
    )


    y2 = min(
        image.shape[0],
        int(
            ys.max()
        )
        +
        PADDING_Y
        +
        1
    )


    cropped = image[
        y1:y2,
        x1:x2
    ]


    # --------------------------------------------------------
    # Calculate actual ink height
    # --------------------------------------------------------

    cropped_mask = cleaned_mask[
        y1:y2,
        x1:x2
    ]


    mask_ys, mask_xs = np.where(
        cropped_mask > 0
    )


    if len(mask_ys) == 0:

        raise ValueError(
            f"Invalid handwriting crop:\n"
            f"{image_path}"
        )


    ink_height = (
        int(mask_ys.max())
        -
        int(mask_ys.min())
        +
        1
    )


    ink_width = (
        int(mask_xs.max())
        -
        int(mask_xs.min())
        +
        1
    )


    if (
        ink_height
        <
        MIN_HEIGHT
        or
        ink_width
        <
        MIN_WIDTH
    ):

        raise ValueError(
            f"Handwriting region is too small:\n"
            f"{image_path}"
        )


    # --------------------------------------------------------
    # Normalize height
    # --------------------------------------------------------

    scale = (
        TARGET_HEIGHT
        /
        ink_height
    )


    new_width = max(
        1,
        int(
            cropped.shape[1]
            *
            scale
        )
    )


    normalized = cv2.resize(
        cropped,
        (
            new_width,
            TARGET_HEIGHT
        ),
        interpolation=cv2.INTER_AREA
    )


    # --------------------------------------------------------
    # Light contrast normalization
    #
    # Keep it grayscale rather than converting it to hard
    # black/white, so the model can learn the ink appearance.
    # --------------------------------------------------------

    normalized = cv2.normalize(
        normalized,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )


    return {
        "image": normalized,

        "original_width": int(
            image.shape[1]
        ),

        "original_height": int(
            image.shape[0]
        ),

        "ink_width": ink_width,

        "ink_height": ink_height,

        "scale": float(
            scale
        )

    }


# ============================================================
# PROCESS ALL VALID PAIRS
# ============================================================

processed_pairs = []

processing_errors = []


for index, pair in enumerate(
    valid_pairs
):

    print(
        f"[{index + 1:02d}/"
        f"{len(valid_pairs):02d}] "
        f"Processing pair "
        f"{pair['original_id']}"
    )


    try:

        result = prepare_image(
            pair["image_path"]
        )


        # ----------------------------------------------------
        # Filename
        # ----------------------------------------------------

        output_filename = (
            f"pair_"
            f"{pair['original_id']:03d}"
            ".png"
        )


        output_path = (
            IMAGES_DIR
            /
            output_filename
        )


        cv2.imwrite(
            str(output_path),
            result["image"]
        )


        # ----------------------------------------------------
        # Relative path for JSON
        # ----------------------------------------------------

        relative_image = (
            output_path
            .relative_to(
                BASE_DIR
            )
        )


        processed_pairs.append({

            "id": int(
                pair["original_id"]
            ),

            "image": str(
                relative_image
            ),

            "text": pair["text"],

            "original_image": str(
                pair["image_path"]
                .relative_to(
                    BASE_DIR
                )
            ),

            "ink_width": int(
                result["ink_width"]
            ),

            "ink_height": int(
                result["ink_height"]
            ),

            "scale": float(
                result["scale"]
            )

        })


    except Exception as error:

        processing_errors.append({

            "id": pair["original_id"],

            "reason": str(
                error
            )

        })


print()

print(
    f"Successfully processed: "
    f"{len(processed_pairs)}"
)

print(
    f"Processing errors: "
    f"{len(processing_errors)}"
)


# ============================================================
# STOP IF TOO FEW PROCESSED
# ============================================================

if len(processed_pairs) < 2:

    raise RuntimeError(
        "Not enough successfully processed pairs."
    )


# ============================================================
# SHUFFLE
# ============================================================

random.seed(
    SEED
)


random.shuffle(
    processed_pairs
)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

split_index = int(
    len(processed_pairs)
    *
    TRAIN_RATIO
)


# Make sure both datasets contain at least one example.

split_index = max(
    1,
    min(
        split_index,
        len(processed_pairs) - 1
    )
)


train_pairs = (
    processed_pairs[
        :split_index
    ]
)


val_pairs = (
    processed_pairs[
        split_index:
    ]
)


# ============================================================
# SAVE TRAINING DATA
# ============================================================

with open(
    TRAIN_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        train_pairs,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# SAVE VALIDATION DATA
# ============================================================

with open(
    VAL_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        val_pairs,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# DATASET STATISTICS
# ============================================================

widths = np.array([
    pair["ink_width"]
    for pair in processed_pairs
])


heights = np.array([
    pair["ink_height"]
    for pair in processed_pairs
])


scales = np.array([
    pair["scale"]
    for pair in processed_pairs
])


summary = {

    "version": "8E",

    "input_pairs": int(
        len(pairs)
    ),

    "valid_pairs": int(
        len(valid_pairs)
    ),

    "processed_pairs": int(
        len(processed_pairs)
    ),

    "processing_errors": (
        processing_errors
    ),

    "train_pairs": int(
        len(train_pairs)
    ),

    "validation_pairs": int(
        len(val_pairs)
    ),

    "target_height": int(
        TARGET_HEIGHT
    ),

    "random_seed": int(
        SEED
    ),

    "statistics": {

        "median_ink_width": float(
            np.median(
                widths
            )
        ),

        "mean_ink_width": float(
            np.mean(
                widths
            )
        ),

        "median_ink_height": float(
            np.median(
                heights
            )
        ),

        "median_scale": float(
            np.median(
                scales
            )
        )

    },

    "invalid_pairs": (
        invalid_pairs
    )

}


# ============================================================
# SAVE SUMMARY
# ============================================================

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()

print("=" * 65)

print(
    "8E TRAINING DATA PREPARATION COMPLETE"
)

print("=" * 65)

print()

print(
    f"Input pairs:       {len(pairs)}"
)

print(
    f"Valid pairs:       {len(valid_pairs)}"
)

print(
    f"Processed pairs:   {len(processed_pairs)}"
)

print(
    f"Training pairs:    {len(train_pairs)}"
)

print(
    f"Validation pairs:  {len(val_pairs)}"
)

print()

print(
    f"Target height:     {TARGET_HEIGHT}px"
)

print()

print(
    "Training JSON:"
)

print(
    f"  {TRAIN_PATH}"
)

print()

print(
    "Validation JSON:"
)

print(
    f"  {VAL_PATH}"
)

print()

print(
    "Images:"
)

print(
    f"  {IMAGES_DIR}"
)

print()

print(
    "Summary:"
)

print(
    f"  {SUMMARY_PATH}"
)

print()

print("=" * 65)