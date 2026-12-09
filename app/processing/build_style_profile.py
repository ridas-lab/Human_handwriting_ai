import cv2
import json
import math
import numpy as np
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parents[2]
)


NATURAL_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "natural"
)


OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "style"
)


PROFILE_PATH = (
    OUTPUT_DIR
    / "style_profile.json"
)


NORMALIZED_DIR = (
    OUTPUT_DIR
    / "normalized_lines"
)


DEBUG_DIR = (
    OUTPUT_DIR
    / "debug"
)


# ============================================================
# SETTINGS
# ============================================================

# Target height for normalized line images.
#
# All natural handwriting lines will be scaled so that their
# typical ink height is comparable.
#
# This is DATA NORMALIZATION, not handwriting generation.

TARGET_LINE_HEIGHT = 128


# Minimum number of pixels required for an image to be treated
# as a usable handwriting line.

MIN_LINE_INK_HEIGHT = 15


# Ignore extremely tiny components.

MIN_COMPONENT_AREA = 8


# ============================================================
# OUTPUT FOLDERS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


NORMALIZED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


DEBUG_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FIND LINE IMAGES
# ============================================================

line_files = []


if not NATURAL_DIR.exists():

    raise FileNotFoundError(
        f"Natural dataset not found:\n"
        f"{NATURAL_DIR}\n\n"
        f"Run natural_dataset.py first."
    )


for page_dir in sorted(
    NATURAL_DIR.glob("page_*")
):

    lines_dir = (
        page_dir
        / "lines"
    )


    if not lines_dir.exists():

        continue


    for line_path in sorted(
        lines_dir.glob("line_*.png")
    ):

        line_files.append(
            line_path
        )


if not line_files:

    raise FileNotFoundError(
        "No line images were found.\n"
        "Run natural_dataset.py first."
    )


# ============================================================
# IMAGE LOADING
# ============================================================

def load_line(
    path
):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )


    if image is None:

        raise ValueError(
            f"Could not read:\n{path}"
        )


    return image


# ============================================================
# CREATE INK MASK
# ============================================================

def create_ink_mask(
    gray
):

    # --------------------------------------------------------
    # Otsu threshold.
    # --------------------------------------------------------

    _, mask = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV
        +
        cv2.THRESH_OTSU
    )


    # --------------------------------------------------------
    # Remove tiny components.
    # --------------------------------------------------------

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )


    cleaned = np.zeros_like(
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


        if (
            area
            >=
            MIN_COMPONENT_AREA
        ):

            cleaned[
                labels == component_id
            ] = 255


    return cleaned


# ============================================================
# GET INK BOUNDING BOX
# ============================================================

def get_ink_bbox(
    mask
):

    ys, xs = np.where(
        mask > 0
    )


    if len(xs) == 0:

        return None


    x1 = int(
        xs.min()
    )

    x2 = int(
        xs.max()
    )

    y1 = int(
        ys.min()
    )

    y2 = int(
        ys.max()
    )


    return (
        x1,
        y1,
        x2,
        y2
    )


# ============================================================
# NORMALIZE LINE
# ============================================================

def normalize_line(
    gray
):

    mask = create_ink_mask(
        gray
    )


    bbox = get_ink_bbox(
        mask
    )


    if bbox is None:

        return None


    x1, y1, x2, y2 = bbox


    ink_width = (
        x2
        -
        x1
        +
        1
    )


    ink_height = (
        y2
        -
        y1
        +
        1
    )


    if (
        ink_height
        <
        MIN_LINE_INK_HEIGHT
    ):

        return None


    # --------------------------------------------------------
    # Crop to actual ink.
    # --------------------------------------------------------

    cropped = gray[
        y1:y2 + 1,
        x1:x2 + 1
    ]


    # --------------------------------------------------------
    # Scale to target height.
    # --------------------------------------------------------

    scale = (
        TARGET_LINE_HEIGHT
        /
        ink_height
    )


    new_width = max(
        1,
        int(
            ink_width
            *
            scale
        )
    )


    new_height = (
        TARGET_LINE_HEIGHT
    )


    normalized = cv2.resize(
        cropped,
        (
            new_width,
            new_height
        ),
        interpolation=cv2.INTER_AREA
    )


    return {
        "image": normalized,
        "mask": mask,
        "bbox": bbox,
        "original_width": ink_width,
        "original_height": ink_height,
        "scale": scale
    }


# ============================================================
# INK DENSITY
# ============================================================

def calculate_ink_density(
    mask
):

    total_pixels = (
        mask.shape[0]
        *
        mask.shape[1]
    )


    if total_pixels == 0:

        return 0.0


    ink_pixels = np.count_nonzero(
        mask
    )


    return (
        ink_pixels
        /
        total_pixels
    )


# ============================================================
# HORIZONTAL OCCUPANCY
# ============================================================

def calculate_horizontal_occupancy(
    mask
):

    bbox = get_ink_bbox(
        mask
    )


    if bbox is None:

        return 0.0


    x1, y1, x2, y2 = bbox


    return (
        x2
        -
        x1
        +
        1
    ) / mask.shape[1]


# ============================================================
# VERTICAL INK DISTRIBUTION
# ============================================================

def calculate_vertical_distribution(
    mask
):

    row_counts = np.sum(
        mask > 0,
        axis=1
    ).astype(
        np.float32
    )


    total = row_counts.sum()


    if total <= 0:

        return {
            "center": 0.0,
            "spread": 0.0
        }


    positions = np.arange(
        len(row_counts),
        dtype=np.float32
    )


    center = (
        np.sum(
            positions
            *
            row_counts
        )
        /
        total
    )


    spread = math.sqrt(
        max(
            0.0,
            np.sum(
                (
                    positions
                    -
                    center
                )
                ** 2
                *
                row_counts
            )
            /
            total
        )
    )


    return {
        "center": float(center),
        "spread": float(spread)
    }


# ============================================================
# ESTIMATE SLANT
# ============================================================
#
# This is a rough statistical measure.
#
# We compare the horizontal position of ink near the upper
# and lower portions of the line.
#
# Positive values generally indicate a rightward tendency.
# Negative values indicate a leftward tendency.
#
# It is only a style feature, not a perfect geometric slant
# detector.
# ============================================================

def calculate_slant(
    mask
):

    ys, xs = np.where(
        mask > 0
    )


    if len(xs) < 20:

        return 0.0


    y_min = ys.min()

    y_max = ys.max()


    height = (
        y_max
        -
        y_min
    )


    if height <= 2:

        return 0.0


    upper_limit = (
        y_min
        +
        height
        *
        0.30
    )


    lower_start = (
        y_min
        +
        height
        *
        0.70
    )


    upper_x = xs[
        ys
        <=
        upper_limit
    ]


    lower_x = xs[
        ys
        >=
        lower_start
    ]


    if (
        len(upper_x) < 5
        or
        len(lower_x) < 5
    ):

        return 0.0


    upper_mean = np.mean(
        upper_x
    )


    lower_mean = np.mean(
        lower_x
    )


    # Normalize by height so images at different scales
    # can be compared.

    slant = (
        lower_mean
        -
        upper_mean
    ) / height


    return float(
        slant
    )


# ============================================================
# ESTIMATE STROKE WIDTH
# ============================================================
#
# Distance transform gives an approximate local ink radius.
# Twice the median radius gives a rough stroke width.
#
# This is not an exact physical pen-pressure measurement.
# ============================================================

def calculate_stroke_width(
    mask
):

    inverted = (
        mask > 0
    ).astype(
        np.uint8
    )


    if np.count_nonzero(
        inverted
    ) == 0:

        return 0.0


    distance = cv2.distanceTransform(
        inverted,
        cv2.DIST_L2,
        3
    )


    ink_distances = (
        distance[
            distance > 0
        ]
    )


    if len(
        ink_distances
    ) == 0:

        return 0.0


    median_radius = np.median(
        ink_distances
    )


    return float(
        median_radius * 2
    )


# ============================================================
# BASELINE VARIATION
# ============================================================
#
# Estimate the center of ink for successive horizontal
# sections and measure how much that center moves.
# ============================================================

def calculate_baseline_variation(
    mask
):

    height, width = mask.shape


    section_count = 8


    centers = []


    for i in range(
        section_count
    ):

        x_start = int(
            i
            *
            width
            /
            section_count
        )


        x_end = int(
            (
                i + 1
            )
            *
            width
            /
            section_count
        )


        section = mask[
            :,
            x_start:x_end
        ]


        ys, xs = np.where(
            section > 0
        )


        if len(ys) < 3:

            continue


        centers.append(
            float(
                np.median(
                    ys
                )
            )
        )


    if len(
        centers
    ) < 3:

        return 0.0


    differences = np.diff(
        centers
    )


    return float(
        np.std(
            differences
        )
    )


# ============================================================
# ANALYZE ONE LINE
# ============================================================

def analyze_line(
    line_path
):

    gray = load_line(
        line_path
    )


    data = normalize_line(
        gray
    )


    if data is None:

        return None


    mask = data[
        "mask"
    ]


    vertical_distribution = (
        calculate_vertical_distribution(
            mask
        )
    )


    statistics = {

        "source": str(
            line_path
        ),

        "width": int(
            data[
                "original_width"
            ]
        ),

        "height": int(
            data[
                "original_height"
            ]
        ),

        "ink_density": (
            calculate_ink_density(
                mask
            )
        ),

        "horizontal_occupancy": (
            calculate_horizontal_occupancy(
                mask
            )
        ),

        "vertical_center": (
            vertical_distribution[
                "center"
            ]
        ),

        "vertical_spread": (
            vertical_distribution[
                "spread"
            ]
        ),

        "slant": (
            calculate_slant(
                mask
            )
        ),

        "stroke_width": (
            calculate_stroke_width(
                mask
            )
        ),

        "baseline_variation": (
            calculate_baseline_variation(
                mask
            )
        ),

        "scale": (
            data[
                "scale"
            ]
        )

    }


    return (
        statistics,
        data
    )


# ============================================================
# PROCESS ALL LINES
# ============================================================

all_statistics = []

valid_count = 0


print()
print("=" * 65)

print(
    "BUILDING MULTI-PAGE HANDWRITING STYLE PROFILE"
)

print("=" * 65)

print()

print(
    f"Natural dataset: "
    f"{NATURAL_DIR}"
)

print(
    f"Line images found: "
    f"{len(line_files)}"
)

print()


for index, line_path in enumerate(
    line_files
):

    print(
        f"[{index + 1:03d}/"
        f"{len(line_files):03d}] "
        f"{line_path.name}"
    )


    result = analyze_line(
        line_path
    )


    if result is None:

        print(
            "      skipped"
        )

        continue


    statistics, normalized = (
        result
    )


    all_statistics.append(
        statistics
    )


    valid_count += 1


    # --------------------------------------------------------
    # Save normalized line.
    # --------------------------------------------------------

    relative_page = (
        line_path.parent.parent.name
    )


    page_dir = (
        NORMALIZED_DIR
        /
        relative_page
    )


    page_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    normalized_path = (
        page_dir
        /
        line_path.name
    )


    cv2.imwrite(
        str(normalized_path),
        normalized[
            "image"
        ]
    )


# ============================================================
# STOP IF NOTHING VALID
# ============================================================

if not all_statistics:

    raise RuntimeError(
        "No valid handwriting lines were found."
    )


# ============================================================
# CONVERT STATISTICS TO ARRAYS
# ============================================================

widths = np.array([
    item["width"]
    for item in all_statistics
])


heights = np.array([
    item["height"]
    for item in all_statistics
])


ink_densities = np.array([
    item["ink_density"]
    for item in all_statistics
])


occupancies = np.array([
    item["horizontal_occupancy"]
    for item in all_statistics
])


vertical_centers = np.array([
    item["vertical_center"]
    for item in all_statistics
])


vertical_spreads = np.array([
    item["vertical_spread"]
    for item in all_statistics
])


slants = np.array([
    item["slant"]
    for item in all_statistics
])


stroke_widths = np.array([
    item["stroke_width"]
    for item in all_statistics
])


baseline_variations = np.array([
    item["baseline_variation"]
    for item in all_statistics
])


scales = np.array([
    item["scale"]
    for item in all_statistics
])


# ============================================================
# ROBUST SUMMARY FUNCTION
# ============================================================

def summarize(
    values
):

    return {

        "mean": float(
            np.mean(
                values
            )
        ),

        "median": float(
            np.median(
                values
            )
        ),

        "std": float(
            np.std(
                values
            )
        ),

        "min": float(
            np.min(
                values
            )
        ),

        "max": float(
            np.max(
                values
            )

        )
    }


# ============================================================
# BUILD PROFILE
# ============================================================

profile = {

    "version": "8C",

    "dataset": {

        "source": (
            "six natural handwriting "
            "image pages"
        ),

        "total_line_images": int(
            len(line_files)
        ),

        "valid_line_images": int(
            valid_count
        )

    },

    "line_statistics": {

        "width": summarize(
            widths
        ),

        "height": summarize(
            heights
        ),

        "ink_density": summarize(
            ink_densities
        ),

        "horizontal_occupancy": summarize(
            occupancies
        ),

        "vertical_center": summarize(
            vertical_centers
        ),

        "vertical_spread": summarize(
            vertical_spreads
        )

    },

    "handwriting_statistics": {

        "slant": summarize(
            slants
        ),

        "stroke_width": summarize(
            stroke_widths
        ),

        "baseline_variation": summarize(
            baseline_variations
        )

    },

    "normalization": {

        "target_line_height": int(
            TARGET_LINE_HEIGHT
        ),

        "scale": summarize(
            scales
        )

    },

    # --------------------------------------------------------
    # Convenient values for the generator.
    # --------------------------------------------------------

    "style_vector": {

        "mean_line_width": float(
            np.median(
                widths
            )
        ),

        "mean_line_height": float(
            np.median(
                heights
            )
        ),

        "mean_ink_density": float(
            np.median(
                ink_densities
            )
        ),

        "mean_horizontal_occupancy": float(
            np.median(
                occupancies
            )
        ),

        "mean_slant": float(
            np.median(
                slants
            )
        ),

        "mean_stroke_width": float(
            np.median(
                stroke_widths
            )
        ),

        "mean_baseline_variation": float(
            np.median(
                baseline_variations
            )
        ),

        "target_line_height": int(
            TARGET_LINE_HEIGHT
        )

    }

}


# ============================================================
# SAVE PROFILE
# ============================================================

with open(
    PROFILE_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        profile,
        file,
        indent=4
    )


# ============================================================
# SAVE RAW STATISTICS
# ============================================================

statistics_path = (
    OUTPUT_DIR
    /
    "line_statistics.json"
)


with open(
    statistics_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_statistics,
        file,
        indent=4
    )


# ============================================================
# CREATE PROFILE DEBUG IMAGE
# ============================================================

debug_canvas = np.full(
    (
        500,
        1000,
        3
    ),
    255,
    dtype=np.uint8
)


def put_text(
    text,
    y,
    size=0.7
):

    cv2.putText(
        debug_canvas,
        text,
        (
            30,
            y
        ),
        cv2.FONT_HERSHEY_SIMPLEX,
        size,
        (
            20,
            20,
            20
        ),
        2
    )


put_text(
    "HANDWRITING STYLE PROFILE - 8C",
    45,
    0.9
)


put_text(
    f"Lines analyzed: {valid_count}",
    90
)


put_text(
    f"Median line height: "
    f"{np.median(heights):.2f}px",
    130
)


put_text(
    f"Median ink density: "
    f"{np.median(ink_densities):.4f}",
    170
)


put_text(
    f"Median slant: "
    f"{np.median(slants):.4f}",
    210
)


put_text(
    f"Median stroke width: "
    f"{np.median(stroke_widths):.2f}px",
    250
)


put_text(
    f"Median baseline variation: "
    f"{np.median(baseline_variations):.2f}px",
    290
)


put_text(
    f"Target normalized height: "
    f"{TARGET_LINE_HEIGHT}px",
    330
)


put_text(
    "Natural word segmentation: OFF",
    370
)


put_text(
    "Continuous line dataset: ON",
    410
)


debug_profile_path = (
    DEBUG_DIR
    /
    "style_profile_debug.png"
)


cv2.imwrite(
    str(debug_profile_path),
    debug_canvas
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()

print("=" * 65)

print(
    "8C STYLE PROFILE COMPLETE"
)

print("=" * 65)

print()

print(
    f"All line images found: "
    f"{len(line_files)}"
)

print(
    f"Valid lines analyzed: "
    f"{valid_count}"
)

print()

print(
    "STYLE PROFILE"
)

print(
    f"Median line height: "
    f"{np.median(heights):.2f}px"
)

print(
    f"Median ink density: "
    f"{np.median(ink_densities):.4f}"
)

print(
    f"Median horizontal occupancy: "
    f"{np.median(occupancies):.4f}"
)

print(
    f"Median slant: "
    f"{np.median(slants):.4f}"
)

print(
    f"Median stroke width: "
    f"{np.median(stroke_widths):.2f}px"
)

print(
    f"Median baseline variation: "
    f"{np.median(baseline_variations):.2f}px"
)

print()

print(
    f"Style profile:"
)

print(
    f"  {PROFILE_PATH}"
)

print()

print(
    f"Raw line statistics:"
)

print(
    f"  {statistics_path}"
)

print()

print(
    f"Normalized lines:"
)

print(
    f"  {NORMALIZED_DIR}"
)

print()

print(
    f"Debug:"
)

print(
    f"  {debug_profile_path}"
)

print()

print("=" * 65) 