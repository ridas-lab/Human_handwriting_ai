import cv2
import json
import shutil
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


INPUT_DIR = (
    BASE_DIR
    / "data"
    / "raw"
)


OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "natural"
)


# ============================================================
# INPUT FILES
# ============================================================

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}


# ============================================================
# FILE SELECTION
# ============================================================

if not INPUT_DIR.exists():

    raise FileNotFoundError(
        f"Input directory does not exist:\n{INPUT_DIR}"
    )


image_files = [

    path

    for path in sorted(
        INPUT_DIR.iterdir()
    )

    if (
        path.is_file()
        and
        path.suffix.lower()
        in VALID_EXTENSIONS
        and
        path.stem.lower().startswith("page_")
    )

]


if not image_files:

    raise FileNotFoundError(
        f"No page_XX images found in:\n"
        f"{INPUT_DIR}"
    )


# ============================================================
# OUTPUT RESET
# ============================================================

if OUTPUT_DIR.exists():

    shutil.rmtree(
        OUTPUT_DIR
    )


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# PAGE CROP
# ============================================================

CROP_TOP = 0.075
CROP_BOTTOM = 0.985

CROP_LEFT = 0.025
CROP_RIGHT = 0.985


# ============================================================
# HANDWRITING EXTRACTION
# ============================================================

GRAY_THRESHOLD = 185

BLUE_SCORE_THRESHOLD = 28

BLUE_VALUE_THRESHOLD = 225

BLUE_SATURATION_THRESHOLD = 35


# ============================================================
# NOISE
# ============================================================

MIN_COMPONENT_AREA = 15


# ============================================================
# LINE DETECTION
# ============================================================

# The horizontal kernel connects characters and words that
# belong to the same handwritten line.
#
# It is intentionally wide but very short vertically.

LINE_CONNECT_WIDTH_RATIO = 0.025

LINE_CONNECT_HEIGHT = 7


# Minimum and maximum expected writing-line heights.

MIN_LINE_HEIGHT = 22

MAX_LINE_HEIGHT = 150


# Small gaps inside the same writing line can be filled.

MAX_INTERNAL_GAP = 12


# ============================================================
# READ IMAGE
# ============================================================

def read_image(
    path
):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )


    if image is None:

        raise ValueError(
            f"Could not read image:\n{path}"
        )


    return image


# ============================================================
# EXTRACT DARK / BLUE HANDWRITING
# ============================================================

def extract_handwriting_mask(
    image
):

    blurred = cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )


    # --------------------------------------------------------
    # Channels
    # --------------------------------------------------------

    gray = cv2.cvtColor(
        blurred,
        cv2.COLOR_BGR2GRAY
    )


    b = blurred[
        :,
        :,
        0
    ].astype(
        np.int16
    )


    g = blurred[
        :,
        :,
        1
    ].astype(
        np.int16
    )


    r = blurred[
        :,
        :,
        2
    ].astype(
        np.int16
    )


    hsv = cv2.cvtColor(
        blurred,
        cv2.COLOR_BGR2HSV
    )


    saturation = hsv[
        :,
        :,
        1
    ]


    value = hsv[
        :,
        :,
        2
    ]


    # --------------------------------------------------------
    # Dark ink
    # --------------------------------------------------------

    dark_mask = (
        gray
        <
        GRAY_THRESHOLD
    )


    # --------------------------------------------------------
    # Strong blue ink
    # --------------------------------------------------------

    blue_score = (
        b - r
    )


    blue_mask = (
        (
            blue_score
            >
            BLUE_SCORE_THRESHOLD
        )
        &
        (
            saturation
            >
            BLUE_SATURATION_THRESHOLD
        )
        &
        (
            value
            <
            BLUE_VALUE_THRESHOLD
        )
    )


    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    mask = (
        dark_mask
        |
        blue_mask
    ).astype(
        np.uint8
    ) * 255


    # --------------------------------------------------------
    # Small morphological cleanup
    # --------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2, 2)
    )


    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )


    # --------------------------------------------------------
    # Remove tiny components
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
# CONNECT EACH WRITING LINE
# ============================================================

def build_line_structure(
    mask
):

    height, width = mask.shape


    kernel_width = max(
        25,
        int(
            width
            *
            LINE_CONNECT_WIDTH_RATIO
        )
    )


    kernel_width = min(
        kernel_width,
        75
    )


    if kernel_width % 2 == 0:

        kernel_width += 1


    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            kernel_width,
            LINE_CONNECT_HEIGHT
        )
    )


    # --------------------------------------------------------
    # CLOSE horizontal gaps.
    #
    # This joins letters/words on the SAME line.
    #
    # Since the kernel is only 7 pixels high, it should not
    # join two separate handwriting lines.
    # --------------------------------------------------------

    connected = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )


    return connected


# ============================================================
# FIND LINE BANDS
# ============================================================

def find_line_bands(
    connected
):

    height, width = connected.shape


    # --------------------------------------------------------
    # Instead of using a tiny percentage of the maximum,
    # use the amount of horizontal ink present in each row.
    # --------------------------------------------------------

    row_counts = np.sum(
        connected > 0,
        axis=1
    ).astype(
        np.float32
    )


    # --------------------------------------------------------
    # Light smoothing.
    # --------------------------------------------------------

    smooth_kernel = np.ones(
        9,
        dtype=np.float32
    ) / 9.0


    smooth = np.convolve(
        row_counts,
        smooth_kernel,
        mode="same"
    )


    if smooth.max() <= 0:

        return []


    # --------------------------------------------------------
    # Estimate meaningful row activity.
    #
    # A writing line normally contains many horizontally
    # distributed pixels.
    # --------------------------------------------------------

    percentile_threshold = np.percentile(
        smooth,
        45
    )


    maximum_threshold = (
        smooth.max()
        *
        0.10
    )


    threshold = max(
        percentile_threshold,
        maximum_threshold
    )


    # Prevent threshold from becoming too aggressive.

    threshold = max(
        threshold,
        width * 0.0025
    )


    active = (
        smooth
        >
        threshold
    )


    # --------------------------------------------------------
    # Fill short inactive gaps inside the same handwriting
    # line.
    # --------------------------------------------------------

    active_uint = (
        active
        .astype(
            np.uint8
        )
        *
        255
    )


    gap_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            1,
            MAX_INTERNAL_GAP
        )
    )


    active_image = active_uint.reshape(
        -1,
        1
    )


    active_image = cv2.morphologyEx(
        active_image,
        cv2.MORPH_CLOSE,
        gap_kernel
    )


    active = (
        active_image[:, 0]
        >
        0
    )


    # --------------------------------------------------------
    # Find row groups.
    # --------------------------------------------------------

    groups = []

    start = None


    for y, state in enumerate(
        active
    ):

        if (
            state
            and
            start is None
        ):

            start = y


        elif (
            not state
            and
            start is not None
        ):

            groups.append(
                [
                    start,
                    y - 1
                ]
            )


            start = None


    if start is not None:

        groups.append(
            [
                start,
                height - 1
            ]
        )


    # --------------------------------------------------------
    # Convert groups to reasonable line bands.
    # --------------------------------------------------------

    cleaned = []


    for start, end in groups:

        group_height = (
            end
            -
            start
            +
            1
        )


        if (
            group_height
            <
            MIN_LINE_HEIGHT
        ):

            continue


        # ----------------------------------------------------
        # If the band is too tall, split it using the
        # horizontal projection valleys.
        # ----------------------------------------------------

        if (
            group_height
            >
            MAX_LINE_HEIGHT
        ):

            subgroups = split_large_band(
                smooth,
                start,
                end
            )


            for sub_start, sub_end in subgroups:

                sub_height = (
                    sub_end
                    -
                    sub_start
                    +
                    1
                )


                if (
                    sub_height
                    >=
                    MIN_LINE_HEIGHT
                ):

                    cleaned.append(
                        [
                            sub_start,
                            sub_end
                        ]
                    )


        else:

            cleaned.append(
                [
                    start,
                    end
                ]
            )


    # --------------------------------------------------------
    # Merge ONLY overlapping/near-identical groups.
    # --------------------------------------------------------

    cleaned.sort(
        key=lambda x: x[0]
    )


    merged = []


    for start, end in cleaned:

        if not merged:

            merged.append(
                [
                    start,
                    end
                ]
            )

            continue


        previous_start, previous_end = (
            merged[-1]
        )


        # Only merge actual overlap or a tiny gap.

        if (
            start
            <=
            previous_end
            +
            2
        ):

            merged[
                -1
            ][1] = max(
                previous_end,
                end
            )

        else:

            merged.append(
                [
                    start,
                    end
                ]
            )


    return merged


# ============================================================
# SPLIT LARGE BAND
# ============================================================

def split_large_band(
    smooth,
    start,
    end
):

    section = smooth[
        start:
        end + 1
    ]


    if len(section) < 2:

        return [
            [
                start,
                end
            ]
        ]


    # --------------------------------------------------------
    # Find local peaks.
    #
    # A normal handwriting line produces a strong density
    # peak. Multiple merged lines therefore create multiple
    # peaks.
    # --------------------------------------------------------

    peaks = []


    for i in range(
        1,
        len(section) - 1
    ):

        if (
            section[i]
            >=
            section[i - 1]
            and
            section[i]
            >=
            section[i + 1]
        ):

            peaks.append(
                i
            )


    # --------------------------------------------------------
    # Keep peaks that are sufficiently separated.
    # --------------------------------------------------------

    minimum_peak_distance = 35


    selected_peaks = []


    for peak in peaks:

        if not selected_peaks:

            selected_peaks.append(
                peak
            )

            continue


        previous_peak = (
            selected_peaks[-1]
        )


        if (
            peak
            -
            previous_peak
            >=
            minimum_peak_distance
        ):

            selected_peaks.append(
                peak
            )

        elif (
            section[peak]
            >
            section[previous_peak]
        ):

            selected_peaks[-1] = (
                peak
            )


    # --------------------------------------------------------
    # If we cannot find multiple peaks, try equal spacing
    # based splitting.
    # --------------------------------------------------------

    if len(selected_peaks) < 2:

        approximate_height = 80


        count = max(
            2,
            int(
                round(
                    len(section)
                    /
                    approximate_height
                )
            )
        )


        boundaries = []


        for i in range(
            count
        ):

            local_start = (
                start
                +
                int(
                    i
                    *
                    len(section)
                    /
                    count
                )
            )


            local_end = (
                start
                +
                int(
                    (
                        i + 1
                    )
                    *
                    len(section)
                    /
                    count
                )
                -
                1
            )


            boundaries.append(
                [
                    local_start,
                    local_end
                ]
            )


        return boundaries


    # --------------------------------------------------------
    # Calculate valleys between peaks.
    # --------------------------------------------------------

    boundaries = []


    for i in range(
        len(selected_peaks) - 1
    ):

        left_peak = (
            selected_peaks[i]
        )

        right_peak = (
            selected_peaks[i + 1]
        )


        valley_region = section[
            left_peak:
            right_peak + 1
        ]


        valley_position = int(
            np.argmin(
                valley_region
            )
        )


        valley = (
            left_peak
            +
            valley_position
        )


        boundaries.append(
            valley
        )


    # --------------------------------------------------------
    # Construct subgroups.
    # --------------------------------------------------------

    result = []


    current_start = start


    for boundary in boundaries:

        current_end = (
            start
            +
            boundary
            -
            1
        )


        result.append(
            [
                current_start,
                current_end
            ]
        )


        current_start = (
            current_end
            +
            1
        )


    result.append(
        [
            current_start,
            end
        ]
    )


    return result


# ============================================================
# CROP CLEAN LINE
# ============================================================

def crop_line(
    original,
    mask,
    y1,
    y2
):

    # --------------------------------------------------------
    # Add a small vertical margin.
    # --------------------------------------------------------

    padding = 10


    y1 = max(
        0,
        y1 - padding
    )


    y2 = min(
        original.shape[0],
        y2 + padding + 1
    )


    original_line = original[
        y1:y2,
        :
    ]


    mask_line = mask[
        y1:y2,
        :
    ]


    # --------------------------------------------------------
    # Clean white background.
    # --------------------------------------------------------

    clean = np.full_like(
        original_line,
        255
    )


    # --------------------------------------------------------
    # Slightly preserve handwriting pixels.
    # --------------------------------------------------------

    preserve_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2, 2)
    )


    preserve_mask = cv2.dilate(
        mask_line,
        preserve_kernel,
        iterations=1
    )


    clean[
        preserve_mask > 0
    ] = original_line[
        preserve_mask > 0
    ]


    return clean, y1, y2


# ============================================================
# CREATE DEBUG IMAGE
# ============================================================

def create_debug_image(
    image,
    line_boxes
):

    debug = image.copy()


    for index, (
        y1,
        y2
    ) in enumerate(
        line_boxes
    ):

        cv2.rectangle(
            debug,
            (
                0,
                y1
            ),
            (
                debug.shape[1] - 1,
                y2
            ),
            (
                0,
                255,
                0
            ),
            3
        )


        cv2.putText(
            debug,
            f"LINE {index}",
            (
                15,
                max(
                    25,
                    y1 - 7
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (
                0,
                255,
                0
            ),
            2
        )


    return debug


# ============================================================
# PROCESS ONE PAGE
# ============================================================

def process_page(
    image_path
):

    print()
    print("=" * 65)

    print(
        f"PROCESSING: {image_path.name}"
    )

    print("=" * 65)


    original = read_image(
        image_path
    )


    original_height, original_width = (
        original.shape[:2]
    )


    print(
        f"Original size: "
        f"{original_width} x "
        f"{original_height}"
    )


    # --------------------------------------------------------
    # Crop header / edges.
    # --------------------------------------------------------

    y1 = int(
        original_height
        *
        CROP_TOP
    )


    y2 = int(
        original_height
        *
        CROP_BOTTOM
    )


    x1 = int(
        original_width
        *
        CROP_LEFT
    )


    x2 = int(
        original_width
        *
        CROP_RIGHT
    )


    cropped = original[
        y1:y2,
        x1:x2
    ]


    # --------------------------------------------------------
    # Extract handwriting.
    # --------------------------------------------------------

    mask = extract_handwriting_mask(
        cropped
    )


    # --------------------------------------------------------
    # Connect writing on each line.
    # --------------------------------------------------------

    line_structure = build_line_structure(
        mask
    )


    # --------------------------------------------------------
    # Detect line bands.
    # --------------------------------------------------------

    line_boxes = find_line_bands(
        line_structure
    )


    print(
        f"Writing lines detected: "
        f"{len(line_boxes)}"
    )


    # --------------------------------------------------------
    # Output directories.
    # --------------------------------------------------------

    page_name = (
        image_path.stem
    )


    page_dir = (
        OUTPUT_DIR
        /
        page_name
    )


    lines_dir = (
        page_dir
        /
        "lines"
    )


    debug_dir = (
        page_dir
        /
        "debug"
    )


    lines_dir.mkdir(
        parents=True
    )


    debug_dir.mkdir(
        parents=True
    )


    # --------------------------------------------------------
    # Save cropped original.
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            page_dir
            /
            "cropped_original.png"
        ),
        cropped
    )


    # --------------------------------------------------------
    # Save handwriting mask.
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            page_dir
            /
            "handwriting_mask.png"
        ),
        mask
    )


    # --------------------------------------------------------
    # Save connected-line visualization.
    # --------------------------------------------------------

    cv2.imwrite(
        str(
            page_dir
            /
            "line_structure.png"
        ),
        line_structure
    )


    # --------------------------------------------------------
    # Save debug image.
    # --------------------------------------------------------

    debug = create_debug_image(
        cropped,
        line_boxes
    )


    cv2.imwrite(
        str(
            page_dir
            /
            "line_debug.png"
        ),
        debug
    )


    # --------------------------------------------------------
    # Manifest.
    # --------------------------------------------------------

    manifest = {

        "source_image": str(
            image_path
        ),

        "page_name": page_name,

        "original_width": int(
            original_width
        ),

        "original_height": int(
            original_height
        ),

        "line_count": len(
            line_boxes
        ),

        "word_segmentation": False,

        "lines": []

    }


    # ========================================================
    # SAVE EACH COMPLETE LINE
    # ========================================================

    for line_index, (
        line_y1,
        line_y2
    ) in enumerate(
        line_boxes
    ):

        clean_line, final_y1, final_y2 = (
            crop_line(
                cropped,
                mask,
                line_y1,
                line_y2
            )
        )


        line_path = (
            lines_dir
            /
            f"line_{line_index:02d}.png"
        )


        cv2.imwrite(
            str(line_path),
            clean_line
        )


        # ----------------------------------------------------
        # Save binary mask for this line.
        # ----------------------------------------------------

        line_mask = mask[
            final_y1:final_y2,
            :
        ]


        mask_path = (
            debug_dir
            /
            f"line_{line_index:02d}_mask.png"
        )


        cv2.imwrite(
            str(mask_path),
            line_mask
        )


        # ----------------------------------------------------
        # Add manifest.
        # ----------------------------------------------------

        manifest[
            "lines"
        ].append({

            "line_id": int(
                line_index
            ),

            "y_start": int(
                final_y1
            ),

            "y_end": int(
                final_y2
            ),

            "height": int(
                final_y2
                -
                final_y1
            ),

            "file": str(
                line_path
            )

        })


        print(
            f"    Line {line_index:02d}: "
            f"y={final_y1}->{final_y2}, "
            f"height={final_y2 - final_y1}"
        )


    # --------------------------------------------------------
    # Save manifest.
    # --------------------------------------------------------

    manifest_path = (
        page_dir
        /
        "manifest.json"
    )


    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )


    return manifest


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 65)

    print(
        "NATURAL HANDWRITING DATASET"
    )

    print(
        "CONTINUOUS LINE EXTRACTION"
    )

    print("=" * 65)

    print()

    print(
        f"Input directory:"
    )

    print(
        f"  {INPUT_DIR}"
    )

    print()

    print(
        f"Images found: "
        f"{len(image_files)}"
    )

    print()

    print(
        "Files:"
    )


    for path in image_files:

        print(
            f"  {path.name}"
        )


    print()

    print(
        "sample_01.jpg is ignored."
    )

    print(
        "Word segmentation is disabled."
    )

    print(
        "Only continuous handwriting lines "
        "will be saved."
    )


    all_manifests = []


    # --------------------------------------------------------
    # Process pages.
    # --------------------------------------------------------

    for image_path in image_files:

        manifest = process_page(
            image_path
        )


        all_manifests.append(
            manifest
        )


    # ========================================================
    # GLOBAL MANIFEST
    # ========================================================

    total_lines = sum(
        manifest["line_count"]
        for manifest in all_manifests
    )


    global_manifest = {

        "source_directory": str(
            INPUT_DIR
        ),

        "image_count": len(
            image_files
        ),

        "data_type": (
            "continuous_handwriting_lines"
        ),

        "word_segmentation": False,

        "total_lines": int(
            total_lines
        ),

        "images": [
            path.name
            for path in image_files
        ],

        "pages": all_manifests

    }


    global_manifest_path = (
        OUTPUT_DIR
        /
        "natural_dataset_manifest.json"
    )


    with open(
        global_manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            global_manifest,
            file,
            indent=4
        )


    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 65)

    print(
        "NATURAL DATASET COMPLETE"
    )

    print("=" * 65)

    print()

    print(
        f"Pages processed: "
        f"{len(image_files)}"
    )

    print(
        f"Total continuous lines: "
        f"{total_lines}"
    )

    print()

    print(
        "Word segmentation: DISABLED"
    )

    print(
        f"Output: {OUTPUT_DIR}"
    )

    print(
        f"Manifest: "
        f"{global_manifest_path}"
    )

    print()

    print(
        "Inspect:"
    )

    print(
        f"  {OUTPUT_DIR / 'page_01' / 'line_debug.png'}"
    )

    print()

    print("=" * 65)


# ============================================================
# PROGRAM ENTRY
# ============================================================

if __name__ == "__main__":

    main()