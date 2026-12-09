import cv2
import fitz
import json
import shutil
import numpy as np
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(
    __file__
).resolve().parents[2]


PDF_PATH = (
    BASE_DIR
    / "data"
    / "raw"
    / "318Economics TMA.pdf"
)


OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "natural"
)


# ============================================================
# PDF SETTINGS
# ============================================================

# PDF pages are 1-indexed for us.
#
# Page 1 = assignment cover
# Pages 2-12 = handwritten content

START_PAGE = 2
END_PAGE = 12


# Rendering resolution.
#
# 200 DPI is a good starting point for the dataset.

DPI = 200


# ============================================================
# CLEAN OLD NATURAL DATASET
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
# REMOVE RULED LINES
# ============================================================

def remove_page_lines(
    gray
):

    # --------------------------------------------------------
    # Adaptive threshold
    #
    # White = handwriting/ink
    # Black = background
    # --------------------------------------------------------

    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )


    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10
    )


    height, width = binary.shape


    # --------------------------------------------------------
    # Remove long horizontal notebook lines
    # --------------------------------------------------------

    horizontal_kernel_width = max(
        30,
        width // 12
    )


    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            horizontal_kernel_width,
            1
        )
    )


    horizontal_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )


    # --------------------------------------------------------
    # Remove long vertical margin lines
    # --------------------------------------------------------

    vertical_kernel_height = max(
        30,
        height // 12
    )


    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            1,
            vertical_kernel_height
        )
    )


    vertical_lines = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        vertical_kernel
    )


    # --------------------------------------------------------
    # Subtract the detected notebook lines
    # --------------------------------------------------------

    cleaned = cv2.subtract(
        binary,
        horizontal_lines
    )


    cleaned = cv2.subtract(
        cleaned,
        vertical_lines
    )


    # --------------------------------------------------------
    # Remove very small specks
    # --------------------------------------------------------

    noise_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2, 2)
    )


    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        noise_kernel
    )


    return cleaned


# ============================================================
# DETECT HANDWRITING LINES
# ============================================================

def detect_lines(
    binary
):

    # --------------------------------------------------------
    # Horizontal projection
    # --------------------------------------------------------

    row_counts = np.sum(
        binary > 0,
        axis=1
    ).astype(
        np.float32
    )


    # --------------------------------------------------------
    # Smooth projection
    # --------------------------------------------------------

    kernel = (
        np.ones(
            7,
            dtype=np.float32
        )
        / 7
    )


    smooth = np.convolve(
        row_counts,
        kernel,
        mode="same"
    )


    if smooth.max() <= 0:

        return []


    # --------------------------------------------------------
    # Dynamic threshold
    # --------------------------------------------------------

    threshold = (
        smooth.max()
        *
        0.035
    )


    active = (
        smooth
        >
        threshold
    )


    # --------------------------------------------------------
    # Find active row groups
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
                len(active) - 1
            ]
        )


    # --------------------------------------------------------
    # Split excessively tall groups
    # --------------------------------------------------------

    final_groups = []

    maximum_line_height = 180


    for group_start, group_end in groups:

        group_height = (
            group_end
            -
            group_start
            +
            1
        )


        if group_height <= maximum_line_height:

            final_groups.append(
                [
                    group_start,
                    group_end
                ]
            )

            continue


        # ----------------------------------------------
        # Search for valleys
        # ----------------------------------------------

        section = smooth[
            group_start:
            group_end + 1
        ]


        valley_threshold = (
            smooth.max()
            *
            0.018
        )


        valley = (
            section
            <
            valley_threshold
        )


        separators = []

        valley_start = None


        for i, state in enumerate(
            valley
        ):

            if (
                state
                and
                valley_start is None
            ):

                valley_start = i


            elif (
                not state
                and
                valley_start is not None
            ):

                valley_end = i - 1


                if (
                    valley_end
                    -
                    valley_start
                    +
                    1
                    >=
                    5
                ):

                    separator = (
                        group_start
                        +
                        (
                            valley_start
                            +
                            valley_end
                        )
                        //
                        2
                    )


                    separators.append(
                        separator
                    )


                valley_start = None


        if valley_start is not None:

            valley_end = (
                len(section) - 1
            )


            if (
                valley_end
                -
                valley_start
                +
                1
                >=
                5
            ):

                separator = (
                    group_start
                    +
                    (
                        valley_start
                        +
                        valley_end
                    )
                    //
                    2
                )


                separators.append(
                    separator
                )


        # ----------------------------------------------
        # Split at separators
        # ----------------------------------------------

        current_start = group_start


        for separator in separators:

            if (
                separator
                -
                current_start
                >=
                15
            ):

                final_groups.append(
                    [
                        current_start,
                        separator
                    ]
                )


                current_start = (
                    separator + 1
                )


        if (
            group_end
            -
            current_start
            >=
            15
        ):

            final_groups.append(
                [
                    current_start,
                    group_end
                ]
            )


    # --------------------------------------------------------
    # Remove tiny groups
    # --------------------------------------------------------

    cleaned_groups = []


    for start, end in sorted(
        final_groups
    ):

        height = (
            end
            -
            start
            +
            1
        )


        if height < 18:

            continue


        # Merge extremely close groups

        if cleaned_groups:

            previous_start, previous_end = (
                cleaned_groups[-1]
            )


            gap = (
                start
                -
                previous_end
                -
                1
            )


            if gap <= 4:

                cleaned_groups[-1][1] = end

                continue


        cleaned_groups.append(
            [
                start,
                end
            ]
        )


    return cleaned_groups


# ============================================================
# SEGMENT WORDS
# ============================================================

def segment_words(
    line
):

    height, width = line.shape


    # --------------------------------------------------------
    # Horizontal morphological closing
    # --------------------------------------------------------

    kernel_width = max(
        7,
        min(
            31,
            int(
                height
                *
                0.10
            )
        )
    )


    if kernel_width % 2 == 0:

        kernel_width += 1


    kernel_height = max(
        1,
        int(
            height
            *
            0.02
        )
    )


    if kernel_height % 2 == 0:

        kernel_height += 1


    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (
            kernel_width,
            kernel_height
        )
    )


    connected = cv2.morphologyEx(
        line,
        cv2.MORPH_CLOSE,
        kernel
    )


    # --------------------------------------------------------
    # Vertical projection
    # --------------------------------------------------------

    column_counts = np.sum(
        connected > 0,
        axis=0
    )


    active = (
        column_counts > 0
    )


    regions = []

    start = None


    for x, state in enumerate(
        active
    ):

        if (
            state
            and
            start is None
        ):

            start = x


        elif (
            not state
            and
            start is not None
        ):

            regions.append(
                [
                    start,
                    x - 1
                ]
            )


            start = None


    if start is not None:

        regions.append(
            [
                start,
                width - 1
            ]
        )


    # --------------------------------------------------------
    # Remove extremely small regions
    # --------------------------------------------------------

    result = []


    minimum_width = max(
        4,
        int(
            height
            *
            0.015
        )
    )


    minimum_area = max(
        20,
        int(
            height
            *
            height
            *
            0.002
        )
    )


    for start, end in regions:

        region_width = (
            end
            -
            start
            +
            1
        )


        area = cv2.countNonZero(
            line[
                :,
                start:end + 1
            ]
        )


        if (
            region_width
            >=
            minimum_width
            and
            area
            >=
            minimum_area
        ):

            result.append(
                [
                    start,
                    end
                ]
            )


    return result


# ============================================================
# SAVE PAGE DATA
# ============================================================

def process_page(
    page_number,
    page_image
):

    height, width = page_image.shape[:2]


    # --------------------------------------------------------
    # Crop header and extreme page edges
    #
    # Removes printed Date/Page/header area while keeping
    # handwritten answers.
    # --------------------------------------------------------

    y_start = int(
        height
        *
        0.09
    )


    y_end = int(
        height
        *
        0.985
    )


    x_start = int(
        width
        *
        0.015
    )


    x_end = int(
        width
        *
        0.985
    )


    cropped = page_image[
        y_start:y_end,
        x_start:x_end
    ]


    # --------------------------------------------------------
    # Remove notebook rules
    # --------------------------------------------------------

    cleaned = remove_page_lines(
        cropped
    )


    page_dir = (
        OUTPUT_DIR
        /
        f"page_{page_number:02d}"
    )


    lines_dir = (
        page_dir
        /
        "lines"
    )


    words_dir = (
        page_dir
        /
        "words"
    )


    lines_dir.mkdir(
        parents=True
    )


    words_dir.mkdir(
        parents=True
    )


    # --------------------------------------------------------
    # Save full cleaned page
    # --------------------------------------------------------

    cleaned_path = (
        page_dir
        /
        "cleaned.png"
    )


    cv2.imwrite(
        str(cleaned_path),
        cleaned
    )


    # --------------------------------------------------------
    # Detect lines
    # --------------------------------------------------------

    line_boxes = detect_lines(
        cleaned
    )


    page_manifest = {

        "page": page_number,

        "image_width": int(
            cleaned.shape[1]
        ),

        "image_height": int(
            cleaned.shape[0]
        ),

        "line_count": len(
            line_boxes
        ),

        "lines": []

    }


    # --------------------------------------------------------
    # Extract lines and words
    # --------------------------------------------------------

    for line_index, (
        start,
        end
    ) in enumerate(
        line_boxes
    ):

        padding = 8


        line_y1 = max(
            0,
            start - padding
        )


        line_y2 = min(
            cleaned.shape[0],
            end + padding + 1
        )


        line = cleaned[
            line_y1:line_y2,
            :
        ]


        line_path = (
            lines_dir
            /
            f"line_{line_index:02d}.png"
        )


        cv2.imwrite(
            str(line_path),
            line
        )


        # ----------------------------------------------------
        # Word segmentation
        # ----------------------------------------------------

        word_regions = segment_words(
            line
        )


        line_manifest = {

            "line_id": line_index,

            "y_start": int(
                line_y1
            ),

            "y_end": int(
                line_y2
            ),

            "word_count": len(
                word_regions
            ),

            "words": []

        }


        line_words_dir = (
            words_dir
            /
            f"line_{line_index:02d}"
        )


        line_words_dir.mkdir(
            parents=True
        )


        for word_index, (
            word_start,
            word_end
        ) in enumerate(
            word_regions
        ):

            word_padding = 8


            x1 = max(
                0,
                word_start - word_padding
            )


            x2 = min(
                line.shape[1],
                word_end
                +
                word_padding
                +
                1
            )


            word = line[
                :,
                x1:x2
            ]


            word_path = (
                line_words_dir
                /
                f"word_{word_index:02d}.png"
            )


            cv2.imwrite(
                str(word_path),
                word
            )


            line_manifest[
                "words"
            ].append({

                "word_id": word_index,

                "x_start": int(x1),

                "x_end": int(x2),

                "width": int(
                    x2 - x1
                ),

                "file": str(
                    word_path
                )

            })


        page_manifest[
            "lines"
        ].append(
            line_manifest
        )


    # --------------------------------------------------------
    # Save manifest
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
            page_manifest,
            file,
            indent=4
        )


    return page_manifest


# ============================================================
# MAIN
# ============================================================

def main():

    if not PDF_PATH.exists():

        raise FileNotFoundError(
            f"PDF not found:\n{PDF_PATH}"
        )


    print()
    print(
        "=" * 60
    )

    print(
        "BUILDING NATURAL HANDWRITING DATASET"
    )

    print(
        "=" * 60
    )


    print()

    print(
        f"PDF: {PDF_PATH}"
    )

    print(
        f"Pages: {START_PAGE} -> {END_PAGE}"
    )

    print(
        f"DPI: {DPI}"
    )


    # --------------------------------------------------------
    # Open PDF
    # --------------------------------------------------------

    document = fitz.open(
        PDF_PATH
    )


    full_manifest = []


    # --------------------------------------------------------
    # Process selected pages
    # --------------------------------------------------------

    for page_number in range(
        START_PAGE,
        END_PAGE + 1
    ):

        print()

        print(
            f"Processing page {page_number}..."
        )


        page = document.load_page(
            page_number - 1
        )


        pixmap = page.get_pixmap(
            dpi=DPI,
            alpha=False
        )


        image_array = np.frombuffer(
            pixmap.samples,
            dtype=np.uint8
        )


        image_array = image_array.reshape(
            pixmap.height,
            pixmap.width,
            pixmap.n
        )


        if pixmap.n == 4:

            page_image = cv2.cvtColor(
                image_array,
                cv2.COLOR_RGBA2BGR
            )

        else:

            page_image = cv2.cvtColor(
                image_array,
                cv2.COLOR_RGB2BGR
            )


        gray = cv2.cvtColor(
            page_image,
            cv2.COLOR_BGR2GRAY
        )


        manifest = process_page(
            page_number,
            gray
        )


        full_manifest.append(
            manifest
        )


        print(
            f"  Lines detected: "
            f"{manifest['line_count']}"
        )


        total_words = sum(
            line["word_count"]
            for line in manifest["lines"]
        )


        print(
            f"  Word regions: "
            f"{total_words}"
        )


    # --------------------------------------------------------
    # Save global manifest
    # --------------------------------------------------------

    global_manifest = (
        OUTPUT_DIR
        /
        "natural_dataset_manifest.json"
    )


    with open(
        global_manifest,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "source": str(
                    PDF_PATH
                ),
                "start_page": START_PAGE,
                "end_page": END_PAGE,
                "dpi": DPI,
                "pages": full_manifest
            },
            file,
            indent=4
        )


    # --------------------------------------------------------
    # Finish
    # --------------------------------------------------------

    print()

    print(
        "=" * 60
    )

    print(
        "NATURAL DATASET COMPLETE"
    )

    print(
        "=" * 60
    )

    print()

    print(
        f"Output: {OUTPUT_DIR}"
    )

    print(
        f"Manifest: {global_manifest}"
    )

    print()


if __name__ == "__main__":

    main()