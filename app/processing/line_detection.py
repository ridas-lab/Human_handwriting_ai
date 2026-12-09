import cv2
import numpy as np
import json
from pathlib import Path


# ==================================================
# PATHS
# ==================================================

input_path = Path(
    "data/processed/sample_01_binary.png"
)

output_dir = Path(
    "data/processed/lines"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# READ IMAGE
# ==================================================

image = cv2.imread(
    str(input_path),
    cv2.IMREAD_GRAYSCALE
)

if image is None:
    raise FileNotFoundError(
        f"Could not read {input_path}"
)


height, width = image.shape


# ==================================================
# HORIZONTAL PROJECTION
# ==================================================

binary = image > 0

row_pixels = np.sum(
    binary,
    axis=1
).astype(np.float32)


# ==================================================
# SMOOTH THE PROJECTION
# ==================================================

smooth_kernel = (
    np.ones(7, dtype=np.float32)
    / 7
)

smoothed = np.convolve(
    row_pixels,
    smooth_kernel,
    mode="same"
)


# ==================================================
# NORMALIZE
# ==================================================

maximum = smoothed.max()

if maximum > 0:

    normalized = (
        smoothed /
        maximum
    )

else:

    normalized = smoothed


# ==================================================
# FIND ACTIVE ROWS
# ==================================================

threshold = 0.035

active = (
    normalized >
    threshold
)


# ==================================================
# FIND INITIAL GROUPS
# ==================================================

groups = []

start = None


for y, value in enumerate(active):

    if value and start is None:

        start = y


    elif not value and start is not None:

        groups.append(
            [start, y - 1]
        )

        start = None


if start is not None:

    groups.append(
        [start, height - 1]
    )


# ==================================================
# MERGE ONLY SMALL GAPS
# ==================================================

merge_gap = 15

merged = []


for start, end in groups:

    if not merged:

        merged.append(
            [start, end]
        )

        continue


    previous_start, previous_end = (
        merged[-1]
    )


    gap = (
        start -
        previous_end -
        1
    )


    if gap <= merge_gap:

        merged[-1][1] = end

    else:

        merged.append(
            [start, end]
        )


# ==================================================
# REMOVE VERY SMALL DETECTIONS
# ==================================================

minimum_height = 20

clean_groups = []

for start, end in merged:

    line_height = (
        end -
        start +
        1
    )


    if line_height >= minimum_height:

        clean_groups.append(
            [start, end]
        )


# ==================================================
# SORT
# ==================================================

clean_groups.sort(
    key=lambda x: x[0]
)


# ==================================================
# DELETE OLD LINE FILES
# ==================================================

for old_file in output_dir.glob(
    "line_*.png"
):

    old_file.unlink()


# ==================================================
# EXTRACT LINES
# ==================================================

padding = 10

metadata = []


for index, (start, end) in enumerate(
    clean_groups
):

    y1 = max(
        0,
        start - padding
    )

    y2 = min(
        height,
        end + padding
    )


    line = image[
        y1:y2,
        :
    ]


    output_path = (
        output_dir /
        f"line_{index:02d}.png"
    )


    cv2.imwrite(
        str(output_path),
        line
    )


    metadata.append({

        "line_id": index,

        "y_start": int(y1),

        "y_end": int(y2),

        "height": int(y2 - y1),

        "width": int(width)

    })


# ==================================================
# SAVE METADATA
# ==================================================

metadata_path = (
    output_dir /
    "lines.json"
)


with open(
    metadata_path,
    "w"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )


# ==================================================
# LINE ROLES
# ==================================================

line_roles = {}


roles = [
    "uppercase",
    "lowercase",
    "numbers",
    "symbols",
    "natural_01",
    "natural_02",
    "natural_03"
]


for item, role in zip(
    metadata,
    roles
):

    line_roles[
        str(item["line_id"])
    ] = role


roles_path = (
    output_dir /
    "line_roles.json"
)


with open(
    roles_path,
    "w"
) as f:

    json.dump(
        line_roles,
        f,
        indent=4
    )


# ==================================================
# PRINT
# ==================================================

print()
print(
    "Line detection complete."
)

print(
    f"Detected {len(metadata)} writing lines."
)

print()

for item in metadata:

    line_id = item["line_id"]

    role = line_roles.get(
        str(line_id),
        "unknown"
    )


    print(
        f"Line {line_id:02d}: "
        f"{role:12s} "
        f"y={item['y_start']} -> "
        f"{item['y_end']}, "
        f"height={item['height']}"
    )

print()

print(
    f"Saved to: {output_dir}"
)

print(
    f"Roles: {roles_path}"
)