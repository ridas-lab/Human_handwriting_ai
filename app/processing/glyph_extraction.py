import cv2
import numpy as np
import json
import shutil
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

lines_dir = Path(
    "data/processed/lines"
)

output_dir = Path(
    "data/processed/handwriting"
)

uppercase_dir = (
    output_dir / "uppercase"
)

lowercase_dir = (
    output_dir / "lowercase"
)

numbers_dir = (
    output_dir / "numbers"
)

debug_dir = (
    output_dir / "debug"
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

for directory in [
    output_dir,
    uppercase_dir,
    lowercase_dir,
    numbers_dir,
    debug_dir
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# CLEAR OLD OUTPUT
# ============================================================

for directory in [
    uppercase_dir,
    lowercase_dir,
    numbers_dir,
    debug_dir
]:

    for item in directory.iterdir():

        if item.is_dir():
            shutil.rmtree(item)

        else:
            item.unlink()


# ============================================================
# CALIBRATION CHARACTERS
# ============================================================

UPPERCASE = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

LOWERCASE = "abcdefghijklmnopqrstuvwxyz"

NUMBERS = "0123456789"


# ============================================================
# PARAMETERS
# ============================================================

PADDING_X = 7
PADDING_Y = 7

DOT_MAX_WIDTH = 25
DOT_MAX_HEIGHT = 25

DOT_AREA_RATIO = 0.35

DOT_MAX_HORIZONTAL_DISTANCE = 35

DOT_MAX_VERTICAL_DISTANCE = 110


# ============================================================
# READ LINE IMAGE
# ============================================================

def read_line(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        raise FileNotFoundError(
            f"Could not read {path}"
        )

    return image


# ============================================================
# CLEAN BINARY IMAGE
# ============================================================

def clean_binary(image):

    binary = (
        image > 0
    ).astype(np.uint8) * 255


    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2, 2)
    )


    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )


    return cleaned


# ============================================================
# GET CONNECTED COMPONENTS
# ============================================================

def get_components(binary):

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )


    components = []


    for i in range(1, count):

        x = int(
            stats[i, cv2.CC_STAT_LEFT]
        )

        y = int(
            stats[i, cv2.CC_STAT_TOP]
        )

        w = int(
            stats[i, cv2.CC_STAT_WIDTH]
        )

        h = int(
            stats[i, cv2.CC_STAT_HEIGHT]
        )

        area = int(
            stats[i, cv2.CC_STAT_AREA]
        )


        if area < 15:
            continue


        components.append({

            "x": x,

            "y": y,

            "w": w,

            "h": h,

            "area": area,

            "cx": x + w / 2,

            "cy": y + h / 2

        })


    components.sort(
        key=lambda c: c["x"]
    )


    return components


# ============================================================
# REMOVE PAGE / EDGE ARTIFACTS
# ============================================================

def remove_edge_artifacts(
    components,
    image_width,
    image_height
):

    result = []


    for component in components:

        x = component["x"]
        y = component["y"]
        w = component["w"]
        h = component["h"]


        # Remove anything touching the extreme left edge

        if x <= 3:
            continue


        # Remove abnormally large components

        if w > image_width * 0.30:
            continue


        if h > image_height * 0.80:
            continue


        result.append(
            component
        )


    return result


# ============================================================
# SEPARATE POSSIBLE DOTS FROM LETTER BODIES
# ============================================================

def split_dot_candidates(
    components
):

    if not components:

        return [], []


    areas = np.array([
        c["area"]
        for c in components
    ])


    median_area = float(
        np.median(areas)
    )


    letters = []

    dots = []


    for component in components:

        is_small = (
            component["area"]
            <
            median_area * DOT_AREA_RATIO
        )


        is_small_shape = (
            component["w"]
            <=
            DOT_MAX_WIDTH
            and
            component["h"]
            <=
            DOT_MAX_HEIGHT
        )


        if (
            is_small
            and
            is_small_shape
        ):

            dots.append(
                component
            )

        else:

            letters.append(
                component
            )


    return letters, dots


# ============================================================
# MERGE DOT WITH LETTER
# ============================================================

def merge_dot_with_letter(
    letter,
    dot
):

    x1 = min(
        letter["x"],
        dot["x"]
    )

    y1 = min(
        letter["y"],
        dot["y"]
    )

    x2 = max(
        letter["x"] + letter["w"],
        dot["x"] + dot["w"]
    )

    y2 = max(
        letter["y"] + letter["h"],
        dot["y"] + dot["h"]
    )


    return {

        "x": x1,

        "y": y1,

        "w": x2 - x1,

        "h": y2 - y1,

        "area": (
            letter["area"] +
            dot["area"]
        ),

        "cx": (
            x1 + x2
        ) / 2,

        "cy": (
            y1 + y2
        ) / 2

    }


# ============================================================
# ATTACH DOTS TO LETTER BODIES
# ============================================================

def attach_dots(
    letters,
    dots
):

    result = [
        letter.copy()
        for letter in letters
    ]


    for dot in dots:

        best_index = None

        best_distance = float(
            "inf"
        )


        dot_center_x = (
            dot["x"] +
            dot["w"] / 2
        )

        dot_bottom = (
            dot["y"] +
            dot["h"]
        )


        for index, letter in enumerate(
            result
        ):

            # The letter body must be below the dot

            if (
                letter["y"]
                <=
                dot["y"]
            ):
                continue


            letter_center_x = (
                letter["x"] +
                letter["w"] / 2
            )


            horizontal_distance = abs(
                dot_center_x -
                letter_center_x
            )


            vertical_distance = abs(
                letter["y"] -
                dot_bottom
            )


            if (
                horizontal_distance
                <=
                DOT_MAX_HORIZONTAL_DISTANCE
                and
                vertical_distance
                <=
                DOT_MAX_VERTICAL_DISTANCE
            ):

                distance = (
                    horizontal_distance * 2
                    +
                    vertical_distance
                )


                if (
                    distance
                    <
                    best_distance
                ):

                    best_distance = distance

                    best_index = index


        # Merge dot with its closest suitable letter

        if best_index is not None:

            result[
                best_index
            ] = merge_dot_with_letter(
                result[best_index],
                dot
            )


        else:

            # Preserve unmatched dot rather than deleting it

            result.append(
                dot.copy()
            )


    result.sort(
        key=lambda c: c["x"]
    )


    return result


# ============================================================
# CREATE DEBUG IMAGE
# ============================================================

def create_debug_image(
    image,
    components,
    characters=None
):

    debug = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )


    for index, component in enumerate(
        components
    ):

        x = component["x"]

        y = component["y"]

        w = component["w"]

        h = component["h"]


        cv2.rectangle(
            debug,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


        if characters is not None:

            if index < len(characters):

                label = characters[index]

            else:

                label = "?"

        else:

            label = str(index)


        cv2.putText(
            debug,
            label,
            (
                x,
                max(20, y - 5)
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    return debug


# ============================================================
# CROP ONE GLYPH
# ============================================================

def crop_glyph(
    image,
    component
):

    x = component["x"]

    y = component["y"]

    w = component["w"]

    h = component["h"]


    x1 = max(
        0,
        x - PADDING_X
    )

    y1 = max(
        0,
        y - PADDING_Y
    )

    x2 = min(
        image.shape[1],
        x + w + PADDING_X
    )

    y2 = min(
        image.shape[0],
        y + h + PADDING_Y
    )


    glyph = image[
        y1:y2,
        x1:x2
    ]


    return glyph


# ============================================================
# PROCESS ONE CALIBRATION ROW
# ============================================================

def process_row(
    line_path,
    characters,
    output_category,
    debug_filename,
    trim_extra_from_right=False
):

    image = read_line(
        line_path
    )


    binary = clean_binary(
        image
    )


    components = get_components(
        binary
    )


    print()
    print(
        f"Processing {line_path.name}"
    )


    print(
        f"Initial components: "
        f"{len(components)}"
    )


    # --------------------------------------------------------
    # Remove page artifacts
    # --------------------------------------------------------

    components = remove_edge_artifacts(
        components,
        image.shape[1],
        image.shape[0]
    )


    print(
        f"After artifact removal: "
        f"{len(components)}"
    )


    # --------------------------------------------------------
    # Separate dots from letter bodies
    # --------------------------------------------------------

    letters, dots = split_dot_candidates(
        components
    )


    print(
        f"Letter bodies: "
        f"{len(letters)}"
    )


    print(
        f"Dot candidates: "
        f"{len(dots)}"
    )


    # --------------------------------------------------------
    # Attach dots
    # --------------------------------------------------------

    components = attach_dots(
        letters,
        dots
    )


    print(
        f"After dot handling: "
        f"{len(components)}"
    )


    # --------------------------------------------------------
    # Numbers row:
    #
    # Our sample contains:
    #
    # 0 1 2 3 4 5 6 7 8 9 1
    #
    # We only want the first ten characters.
    # --------------------------------------------------------

    if (
        trim_extra_from_right
        and
        len(components) >
        len(characters)
    ):

        extra_count = (
            len(components)
            -
            len(characters)
        )


        components = components[
            :len(characters)
        ]


        print(
            f"Ignored {extra_count} "
            f"extra component(s) from the right."
        )


    print(
        f"Expected characters: "
        f"{len(characters)}"
    )


    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if len(components) != len(characters):

        print()
        print(
            "WARNING:"
        )


        print(
            "Detected component count does not "
            "match expected character count."
        )


        print(
            "No glyphs will be automatically labelled."
        )


        debug = create_debug_image(
            image,
            components,
            None
        )


        cv2.imwrite(
            str(
                debug_dir /
                debug_filename
            ),
            debug
        )


        return []


    # --------------------------------------------------------
    # Create debug image with actual character labels
    # --------------------------------------------------------

    debug = create_debug_image(
        image,
        components,
        characters
    )


    metadata = []


    # --------------------------------------------------------
    # Save each glyph
    # --------------------------------------------------------

    for index, (
        component,
        character
    ) in enumerate(
        zip(
            components,
            characters
        )
    ):

        glyph = crop_glyph(
            image,
            component
        )


        character_dir = (
            output_category /
            character
        )


        character_dir.mkdir(
            parents=True,
            exist_ok=True
        )


        output_path = (
            character_dir /
            f"{character}_001.png"
        )


        cv2.imwrite(
            str(output_path),
            glyph
        )


        metadata.append({

            "character": character,

            "index": index,

            "x": int(
                component["x"]
            ),

            "y": int(
                component["y"]
            ),

            "width": int(
                component["w"]
            ),

            "height": int(
                component["h"]
            ),

            "file": str(
                output_path
            )

        })


    # --------------------------------------------------------
    # Save debug image
    # --------------------------------------------------------

    debug_path = (
        debug_dir /
        debug_filename
    )


    cv2.imwrite(
        str(debug_path),
        debug
    )


    return metadata


# ============================================================
# UPPERCASE
# ============================================================

uppercase_path = (
    lines_dir /
    "line_00.png"
)


if not uppercase_path.exists():

    raise FileNotFoundError(
        f"Missing {uppercase_path}"
    )


uppercase_metadata = process_row(
    uppercase_path,
    UPPERCASE,
    uppercase_dir,
    "uppercase_debug.png"
)


# ============================================================
# LOWERCASE
# ============================================================

lowercase_path = (
    lines_dir /
    "line_01.png"
)


if not lowercase_path.exists():

    raise FileNotFoundError(
        f"Missing {lowercase_path}"
    )


lowercase_metadata = process_row(
    lowercase_path,
    LOWERCASE,
    lowercase_dir,
    "lowercase_debug.png"
)


# ============================================================
# NUMBERS
# ============================================================

numbers_path = (
    lines_dir /
    "line_02.png"
)


if not numbers_path.exists():

    raise FileNotFoundError(
        f"Missing {numbers_path}"
    )


numbers_metadata = process_row(
    numbers_path,
    NUMBERS,
    numbers_dir,
    "numbers_debug.png",
    trim_extra_from_right=True
)


# ============================================================
# SAVE MASTER METADATA
# ============================================================

metadata = {

    "source_sample": "sample_01",

    "uppercase": uppercase_metadata,

    "lowercase": lowercase_metadata,

    "numbers": numbers_metadata

}


metadata_path = (
    output_dir /
    "glyphs.json"
)


with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metadata,
        f,
        indent=4
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print(
    "Glyph extraction complete."
)

print()
print(
    f"Dataset: {output_dir}"
)

print(
    f"Metadata: {metadata_path}"
)

print()
print(
    "Debug files:"
)

print(
    debug_dir /
    "uppercase_debug.png"
)

print(
    debug_dir /
    "lowercase_debug.png"
)

print(
    debug_dir /
    "numbers_debug.png"
)