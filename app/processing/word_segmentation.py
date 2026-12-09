import cv2
import numpy as np
import json
from pathlib import Path


# ==================================================
# PATHS
# ==================================================

lines_dir = Path(
    "data/processed/lines"
)

output_dir = Path(
    "data/processed/words"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# NATURAL HANDWRITING LINES
# ==================================================

NATURAL_LINES = [
    "line_04",
    "line_05",
    "line_06"
]


# ==================================================
# PARAMETERS
# ==================================================

PADDING = 8

# Connect nearby characters belonging to the same
# handwritten word.

HORIZONTAL_SCALE = 0.10
VERTICAL_SCALE = 0.025


# ==================================================
# DELETE OLD OUTPUT
# ==================================================

for old_file in output_dir.rglob("*.png"):
    old_file.unlink()

for old_file in output_dir.rglob("*.json"):
    old_file.unlink()


# ==================================================
# PROCESS EACH NATURAL HANDWRITING LINE
# ==================================================

all_metadata = []


for line_name in NATURAL_LINES:

    line_path = (
        lines_dir /
        f"{line_name}.png"
    )

    if not line_path.exists():

        print(
            f"Skipping missing line: {line_path}"
        )

        continue


    # --------------------------------------------------
    # Read image
    # --------------------------------------------------

    image = cv2.imread(
        str(line_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        print(
            f"Could not read: {line_path}"
        )

        continue


    height, width = image.shape


    # --------------------------------------------------
    # Convert to binary
    # --------------------------------------------------

    binary = (
        image > 0
    ).astype(np.uint8) * 255


    # --------------------------------------------------
    # Create morphology kernel
    # --------------------------------------------------

    horizontal_size = max(
        5,
        int(height * HORIZONTAL_SCALE)
    )

    vertical_size = max(
        1,
        int(height * VERTICAL_SCALE)
    )


    if horizontal_size % 2 == 0:
        horizontal_size += 1

    if vertical_size % 2 == 0:
        vertical_size += 1


    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            horizontal_size,
            vertical_size
        )
    )


    # --------------------------------------------------
    # Connect nearby letters/strokes
    # --------------------------------------------------

    connected = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )


    # --------------------------------------------------
    # Count ink pixels in every column
    # --------------------------------------------------

    column_pixels = np.sum(
        connected > 0,
        axis=0
    )


    active = (
        column_pixels > 0
    )


    # --------------------------------------------------
    # Find continuous horizontal regions
    # --------------------------------------------------

    regions = []

    start = None


    for x, value in enumerate(active):

        if value and start is None:

            start = x


        elif not value and start is not None:

            regions.append(
                [start, x - 1]
            )

            start = None


    if start is not None:

        regions.append(
            [
                start,
                width - 1
            ]
        )


    # --------------------------------------------------
    # Filter tiny isolated regions
    # --------------------------------------------------

    filtered_regions = []


    minimum_width = max(
        4,
        int(height * 0.015)
    )


    minimum_area = max(
        20,
        int(height * height * 0.002)
    )


    for start, end in regions:

        region_width = (
            end -
            start +
            1
        )


        region = image[
            :,
            start:end + 1
        ]


        area = cv2.countNonZero(
            region
        )


        # Keep region if it is sufficiently large
        if (
            region_width >= minimum_width
            and
            area >= minimum_area
        ):

            filtered_regions.append(
                [start, end]
            )


    regions = filtered_regions


    # --------------------------------------------------
    # Output directory for this line
    # --------------------------------------------------

    line_output_dir = (
        output_dir /
        line_name
    )

    line_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    line_metadata = {

        "line": line_name,

        "image_width": int(width),

        "image_height": int(height),

        "kernel_width": int(horizontal_size),

        "kernel_height": int(vertical_size),

        "words": []

    }


    # --------------------------------------------------
    # Extract word images
    # --------------------------------------------------

    for word_index, (
        start,
        end
    ) in enumerate(regions):


        x1 = max(
            0,
            start - PADDING
        )


        x2 = min(
            width,
            end + PADDING + 1
        )


        word_image = image[
            :,
            x1:x2
        ]


        output_path = (
            line_output_dir /
            f"word_{word_index:02d}.png"
        )


        cv2.imwrite(
            str(output_path),
            word_image
        )


        line_metadata[
            "words"
        ].append({

            "word_id": int(word_index),

            "x_start": int(x1),

            "x_end": int(x2),

            "width": int(x2 - x1),

            "height": int(height)

        })


    # --------------------------------------------------
    # Save metadata for this line
    # --------------------------------------------------

    metadata_path = (
        line_output_dir /
        "words.json"
    )


    with open(
        metadata_path,
        "w"
    ) as f:

        json.dump(
            line_metadata,
            f,
            indent=4
        )


    all_metadata.append(
        line_metadata
    )


    # --------------------------------------------------
    # Print result
    # --------------------------------------------------

    print(
        f"{line_name}: "
        f"{len(regions)} "
        f"word regions detected."
    )


# ==================================================
# SAVE GLOBAL METADATA
# ==================================================

global_metadata_path = (
    output_dir /
    "all_words.json"
)


with open(
    global_metadata_path,
    "w"
) as f:

    json.dump(
        all_metadata,
        f,
        indent=4
    )


# ==================================================
# FINAL OUTPUT
# ==================================================

print()
print("Word segmentation complete.")

print(
    f"Output: {output_dir}"
)