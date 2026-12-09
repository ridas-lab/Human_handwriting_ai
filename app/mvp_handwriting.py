import json
import random
import re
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


GLYPH_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "handwriting"
)


UPPERCASE_DIR = (
    GLYPH_DIR
    / "uppercase"
)


LOWERCASE_DIR = (
    GLYPH_DIR
    / "lowercase"
)


NUMBERS_DIR = (
    GLYPH_DIR
    / "numbers"
)


GLYPHS_JSON = (
    GLYPH_DIR
    / "glyphs.json"
)


OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# RENDER SETTINGS
# ============================================================

TARGET_GLYPH_HEIGHT = 78

UPPERCASE_SCALE = 1.08

NUMBER_SCALE = 1.00

LETTER_SPACING = 1

WORD_SPACING = 22

SCALE_VARIATION = 0.025

ROTATION_VARIATION = 1.5

VERTICAL_VARIATION = 2

CANVAS_HEIGHT = 180

MARGIN_X = 30

MARGIN_Y = 45

MAX_LINE_WIDTH = 1800


# ============================================================
# BLUE INK
#
# OpenCV uses BGR.
#
# This corresponds to a blue pen.
# ============================================================

INK_COLOR = (
    190,
    70,
    35
)


# ============================================================
# RANDOMNESS
# ============================================================

RANDOM_SEED = 1234

random.seed(
    RANDOM_SEED
)


# ============================================================
# VALID IMAGE EXTENSIONS
# ============================================================

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp"
}


# ============================================================
# PATH HELPER
# ============================================================

def resolve_path(
    value
):

    if value is None:

        return None


    path = Path(
        str(value)
    )


    if path.is_absolute():

        if path.exists():

            return path


    candidates = [

        BASE_DIR / path,

        GLYPH_DIR / path

    ]


    for candidate in candidates:

        if candidate.exists():

            return candidate


    return None


# ============================================================
# JSON GLYPH LOADER
# ============================================================

def load_from_json():

    glyphs = {}


    if not GLYPHS_JSON.exists():

        return glyphs


    try:

        with open(
            GLYPHS_JSON,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(
                file
            )

    except Exception as error:

        print(
            f"WARNING: Could not read glyphs.json: {error}"
        )

        return glyphs


    def add_glyph(
        character,
        path_value
    ):

        if (
            not isinstance(
                character,
                str
            )
            or
            len(character) != 1
        ):

            return


        path = resolve_path(
            path_value
        )


        if path is None:

            return


        glyphs.setdefault(
            character,
            []
        )


        if path not in glyphs[
            character
        ]:

            glyphs[
                character
            ].append(
                path
            )


    def walk(
        obj,
        fallback_character=None
    ):

        # ----------------------------------------------------
        # DICTIONARY
        # ----------------------------------------------------

        if isinstance(
            obj,
            dict
        ):

            character = fallback_character


            for key in [
                "char",
                "character",
                "label",
                "glyph",
                "symbol"
            ]:

                value = obj.get(
                    key
                )


                if (
                    isinstance(
                        value,
                        str
                    )
                    and
                    len(value) == 1
                ):

                    character = value

                    break


            path_value = None


            for key in [
                "file",
                "path",
                "image",
                "filename",
                "filepath"
            ]:

                if key in obj:

                    possible = obj[
                        key
                    ]


                    if isinstance(
                        possible,
                        str
                    ):

                        path_value = possible

                        break


            if (
                character is not None
                and
                path_value is not None
            ):

                add_glyph(
                    character,
                    path_value
                )


            for key, value in obj.items():

                child_character = (
                    key
                    if (
                        isinstance(
                            key,
                            str
                        )
                        and
                        len(key) == 1
                    )
                    else character
                )


                walk(
                    value,
                    child_character
                )


        # ----------------------------------------------------
        # LIST
        # ----------------------------------------------------

        elif isinstance(
            obj,
            list
        ):

            for item in obj:

                walk(
                    item,
                    fallback_character
                )


        # ----------------------------------------------------
        # STRING
        # ----------------------------------------------------

        elif isinstance(
            obj,
            str
        ):

            if fallback_character is None:

                return


            if not any(
                obj.lower().endswith(
                    extension
                )
                for extension in [
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".webp"
                ]
            ):

                return


            add_glyph(
                fallback_character,
                obj
            )


    walk(
        data
    )


    return glyphs


# ============================================================
# DIRECTORY GLYPH LOADER
# ============================================================

def load_from_directory(
    directory,
    glyphs
):

    if not directory.exists():

        return


    for path in sorted(
        directory.iterdir()
    ):

        if (
            not path.is_file()
            or
            path.suffix.lower()
            not in IMAGE_EXTENSIONS
        ):

            continue


        filename = path.stem


        # ----------------------------------------------------
        # Direct names:
        #
        # a.png
        # A.png
        # 0.png
        # ----------------------------------------------------

        if len(filename) == 1:

            character = filename

            glyphs.setdefault(
                character,
                []
            )


            if path not in glyphs[
                character
            ]:

                glyphs[
                    character
                ].append(
                    path
                )


            continue


        # ----------------------------------------------------
        # Names such as:
        #
        # glyph_a.png
        # char_A.png
        # character_b.png
        # letter_c.png
        # number_5.png
        # ----------------------------------------------------

        match = re.search(
            r"(?i)(?:glyph|char|character|letter|number)[_-]?([A-Za-z0-9])$",
            filename
        )


        if match:

            character = match.group(
                1
            )


            glyphs.setdefault(
                character,
                []
            )


            if path not in glyphs[
                character
            ]:

                glyphs[
                    character
                ].append(
                    path
                )


# ============================================================
# LOAD GLYPH LIBRARY
# ============================================================

def load_glyph_library():

    glyphs = load_from_json()


    load_from_directory(
        UPPERCASE_DIR,
        glyphs
    )


    load_from_directory(
        LOWERCASE_DIR,
        glyphs
    )


    load_from_directory(
        NUMBERS_DIR,
        glyphs
    )


    # --------------------------------------------------------
    # Remove nonexistent files
    # --------------------------------------------------------

    cleaned = {}


    for character, paths in glyphs.items():

        valid_paths = [

            path

            for path in paths

            if path.exists()

        ]


        if valid_paths:

            cleaned[
                character
            ] = valid_paths


    return cleaned


# ============================================================
# LOAD ONE IMAGE
# ============================================================

def load_raw_glyph(
    path
):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )


    if image is None:

        raise ValueError(
            f"Could not read glyph:\n{path}"
        )


    # ========================================================
    # RGBA
    # ========================================================

    if (
        len(image.shape) == 3
        and
        image.shape[2] == 4
    ):

        bgr = image[
            :,
            :,
            :3
        ]


        alpha = image[
            :,
            :,
            3
        ]


        gray = cv2.cvtColor(
            bgr,
            cv2.COLOR_BGR2GRAY
        )


        # ----------------------------------------------------
        # If alpha is meaningful, use it.
        # ----------------------------------------------------

        alpha_min = int(
            alpha.min()
        )


        alpha_max = int(
            alpha.max()
        )


        if (
            alpha_min < 255
            or
            alpha_max < 255
        ):

            return gray, alpha


        # Fully opaque image:
        # determine foreground from grayscale.

        return create_foreground_mask(
            gray
        )


    # ========================================================
    # GRAYSCALE
    # ========================================================

    if len(image.shape) == 2:

        gray = image


    # ========================================================
    # BGR
    # ========================================================

    else:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )


    return create_foreground_mask(
        gray
    )


# ============================================================
# CREATE FOREGROUND MASK
# ============================================================

def create_foreground_mask(
    gray
):

    gray = np.uint8(
        gray
    )


    border = np.concatenate(
        [
            gray[0, :],
            gray[-1, :],
            gray[:, 0],
            gray[:, -1]
        ]
    )


    border_median = float(
        np.median(
            border
        )
    )


    overall_median = float(
        np.median(
            gray
        )
    )


    # ========================================================
    # BLACK BACKGROUND
    #
    # Example:
    #
    # black background
    # white handwriting
    # ========================================================

    if border_median < 100:

        _, mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY
            +
            cv2.THRESH_OTSU
        )


    # ========================================================
    # WHITE BACKGROUND
    #
    # Example:
    #
    # white background
    # dark handwriting
    # ========================================================

    else:

        _, mask = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV
            +
            cv2.THRESH_OTSU
        )


    # --------------------------------------------------------
    # Remove tiny noise.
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
    # Remove very tiny components.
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


        if area >= 6:

            cleaned[
                labels == component_id
            ] = 255


    return gray, cleaned


# ============================================================
# CROP GLYPH
# ============================================================

def crop_glyph(
    gray,
    mask
):

    ys, xs = np.where(
        mask > 0
    )


    if len(xs) == 0:

        raise ValueError(
            "Glyph has no foreground pixels."
        )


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


    padding = 3


    x1 = max(
        0,
        x1 - padding
    )


    y1 = max(
        0,
        y1 - padding
    )


    x2 = min(
        gray.shape[1],
        x2 + padding + 1
    )


    y2 = min(
        gray.shape[0],
        y2 + padding + 1
    )


    gray = gray[
        y1:y2,
        x1:x2
    ]


    mask = mask[
        y1:y2,
        x1:x2
    ]


    return gray, mask


# ============================================================
# PREPARE GLYPH
# ============================================================

def prepare_glyph(
    path,
    character
):

    gray, mask = load_raw_glyph(
        path
    )


    gray, mask = crop_glyph(
        gray,
        mask
    )


    # --------------------------------------------------------
    # Base height.
    # --------------------------------------------------------

    desired_height = (
        TARGET_GLYPH_HEIGHT
    )


    if character.isupper():

        desired_height = int(
            desired_height
            *
            UPPERCASE_SCALE
        )


    elif character.isdigit():

        desired_height = int(
            desired_height
            *
            NUMBER_SCALE
        )


    # --------------------------------------------------------
    # Natural size variation.
    # --------------------------------------------------------

    desired_height = int(
        desired_height
        *
        random.uniform(
            1.0 - SCALE_VARIATION,
            1.0 + SCALE_VARIATION
        )
    )


    desired_height = max(
        12,
        desired_height
    )


    original_height = (
        gray.shape[0]
    )


    original_width = (
        gray.shape[1]
    )


    if original_height <= 0:

        raise ValueError(
            f"Invalid glyph:\n{path}"
        )


    desired_width = max(
        1,
        int(
            original_width
            *
            desired_height
            /
            original_height
        )
    )


    mask = cv2.resize(
        mask,
        (
            desired_width,
            desired_height
        ),
        interpolation=cv2.INTER_AREA
    )


    # --------------------------------------------------------
    # Rotation.
    # --------------------------------------------------------

    angle = random.uniform(
        -ROTATION_VARIATION,
        ROTATION_VARIATION
    )


    center = (
        desired_width / 2.0,
        desired_height / 2.0
    )


    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )


    cosine = abs(
        matrix[0, 0]
    )


    sine = abs(
        matrix[0, 1]
    )


    rotated_width = int(
        desired_height * sine
        +
        desired_width * cosine
    )


    rotated_height = int(
        desired_height * cosine
        +
        desired_width * sine
    )


    matrix[0, 2] += (
        rotated_width / 2
        -
        center[0]
    )


    matrix[1, 2] += (
        rotated_height / 2
        -
        center[1]
    )


    mask = cv2.warpAffine(
        mask,
        matrix,
        (
            rotated_width,
            rotated_height
        ),
        flags=cv2.INTER_LINEAR,
        borderValue=0
    )


    # --------------------------------------------------------
    # Slightly soften antialiasing.
    # --------------------------------------------------------

    mask = cv2.GaussianBlur(
        mask,
        (3, 3),
        0
    )


    # --------------------------------------------------------
    # Build RGBA image.
    #
    # Background alpha = 0
    # Handwriting alpha > 0
    # --------------------------------------------------------

    rgba = np.zeros(
        (
            mask.shape[0],
            mask.shape[1],
            4
        ),
        dtype=np.uint8
    )


    rgba[
        :,
        :,
        0
    ] = INK_COLOR[0]


    rgba[
        :,
        :,
        1
    ] = INK_COLOR[1]


    rgba[
        :,
        :,
        2
    ] = INK_COLOR[2]


    rgba[
        :,
        :,
        3
    ] = mask


    vertical_offset = random.randint(
        -VERTICAL_VARIATION,
        VERTICAL_VARIATION
    )


    return (
        rgba,
        vertical_offset
    )


# ============================================================
# ALPHA COMPOSITE
# ============================================================

def composite_rgba(
    canvas,
    glyph,
    x,
    y
):

    glyph_height, glyph_width = (
        glyph.shape[:2]
    )


    canvas_height, canvas_width = (
        canvas.shape[:2]
    )


    x1 = max(
        0,
        x
    )


    y1 = max(
        0,
        y
    )


    x2 = min(
        canvas_width,
        x + glyph_width
    )


    y2 = min(
        canvas_height,
        y + glyph_height
    )


    if (
        x1 >= x2
        or
        y1 >= y2
    ):

        return


    gx1 = (
        x1 - x
    )


    gy1 = (
        y1 - y
    )


    gx2 = (
        gx1
        +
        x2
        -
        x1
    )


    gy2 = (
        gy1
        +
        y2
        -
        y1
    )


    glyph_crop = glyph[
        gy1:gy2,
        gx1:gx2
    ]


    alpha = (
        glyph_crop[
            :,
            :,
            3
        ].astype(
            np.float32
        )
        /
        255.0
    )


    alpha = alpha[
        :,
        :,
        None
    ]


    foreground = glyph_crop[
        :,
        :,
        :3
    ].astype(
        np.float32
    )


    background = canvas[
        y1:y2,
        x1:x2
    ].astype(
        np.float32
    )


    result = (
        foreground * alpha
        +
        background *
        (
            1.0 - alpha
        )
    )


    canvas[
        y1:y2,
        x1:x2
    ] = np.uint8(
        np.clip(
            result,
            0,
            255
        )
    )


# ============================================================
# GLYPH ADVANCE
# ============================================================

def glyph_advance(
    glyph
):

    alpha = glyph[
        :,
        :,
        3
    ]


    ys, xs = np.where(
        alpha > 10
    )


    if len(xs) == 0:

        return glyph.shape[1]


    actual_width = (
        xs.max()
        -
        xs.min()
        +
        1
    )


    return max(
        5,
        int(
            actual_width
            +
            LETTER_SPACING
        )
    )


# ============================================================
# GET CHARACTER VARIANT
# ============================================================

def choose_glyph(
    character,
    glyphs
):

    if character in glyphs:

        return random.choice(
            glyphs[
                character
            ]
        )


    # --------------------------------------------------------
    # Uppercase → lowercase fallback.
    # --------------------------------------------------------

    if (
        character.isupper()
        and
        character.lower()
        in glyphs
    ):

        return random.choice(
            glyphs[
                character.lower()
            ]
        )


    return None


# ============================================================
# ESTIMATE WIDTH
# ============================================================

def estimate_text_width(
    text,
    glyphs
):

    width = (
        MARGIN_X
    )


    for character in text:

        if character == " ":

            width += (
                WORD_SPACING
            )

            continue


        path = choose_glyph(
            character,
            glyphs
        )


        if path is None:

            width += 25

            continue


        try:

            gray, mask = (
                load_raw_glyph(
                    path
                )
            )


            gray, mask = (
                crop_glyph(
                    gray,
                    mask
                )
            )


            h = gray.shape[0]

            w = gray.shape[1]


            if h <= 0:

                width += 25

                continue


            scale = (
                TARGET_GLYPH_HEIGHT
                /
                h
            )


            width += (
                w
                *
                scale
                +
                LETTER_SPACING
            )


        except Exception:

            width += 25


    width += (
        MARGIN_X
    )


    return int(
        width
    )


# ============================================================
# WRAP TEXT
# ============================================================

def wrap_text(
    text,
    glyphs
):

    words = text.split(
        " "
    )


    lines = []


    current = ""


    for word in words:

        if not current:

            current = word

            continue


        candidate = (
            current
            +
            " "
            +
            word
        )


        width = estimate_text_width(
            candidate,
            glyphs
        )


        if width <= MAX_LINE_WIDTH:

            current = candidate

        else:

            lines.append(
                current
            )


            current = word


    if current:

        lines.append(
            current
        )


    return lines


# ============================================================
# RENDER ONE LINE
# ============================================================

def render_line(
    text,
    glyphs
):

    prepared = []


    total_width = (
        MARGIN_X
    )


    # --------------------------------------------------------
    # Prepare glyphs.
    # --------------------------------------------------------

    for character in text:

        if character == " ":

            prepared.append({
                "type": "space"
            })


            total_width += (
                WORD_SPACING
            )


            continue


        path = choose_glyph(
            character,
            glyphs
        )


        if path is None:

            prepared.append({

                "type": "missing",

                "character": character

            })


            total_width += 25


            continue


        rgba, offset = (
            prepare_glyph(
                path,
                character
            )
        )


        prepared.append({

            "type": "glyph",

            "glyph": rgba,

            "offset": offset,

            "character": character

        })


        total_width += (
            glyph_advance(
                rgba
            )
        )


    total_width += (
        MARGIN_X
    )


    total_width = max(
        250,
        total_width
    )


    # --------------------------------------------------------
    # Canvas.
    # --------------------------------------------------------

    canvas = np.full(
        (
            CANVAS_HEIGHT,
            total_width,
            3
        ),
        255,
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # Baseline.
    # --------------------------------------------------------

    baseline = (
        MARGIN_Y
        +
        TARGET_GLYPH_HEIGHT
    )


    x = (
        MARGIN_X
    )


    # --------------------------------------------------------
    # Place glyphs.
    # --------------------------------------------------------

    for item in prepared:

        item_type = item[
            "type"
        ]


        if item_type == "space":

            x += (
                WORD_SPACING
            )

            continue


        if item_type == "missing":

            x += 25

            continue


        glyph = item[
            "glyph"
        ]


        glyph_height = (
            glyph.shape[0]
        )


        y = (
            baseline
            -
            glyph_height
            +
            item["offset"]
        )


        composite_rgba(
            canvas,
            glyph,
            x,
            y
        )


        x += (
            glyph_advance(
                glyph
            )
        )


    return canvas


# ============================================================
# RENDER COMPLETE TEXT
# ============================================================

def render_text(
    text,
    glyphs
):

    lines = wrap_text(
        text,
        glyphs
    )


    rendered_lines = []


    for line in lines:

        rendered_lines.append(
            render_line(
                line,
                glyphs
            )
        )


    if not rendered_lines:

        raise ValueError(
            "No text to render."
        )


    line_gap = 25


    final_width = max(
        image.shape[1]
        for image in rendered_lines
    )


    final_height = (
        sum(
            image.shape[0]
            for image in rendered_lines
        )
        +
        line_gap
        *
        (
            len(rendered_lines)
            -
            1
        )
        +
        40
    )


    page = np.full(
        (
            final_height,
            final_width,
            3
        ),
        255,
        dtype=np.uint8
    )


    y = 20


    for line_image in rendered_lines:

        height, width = (
            line_image.shape[:2]
        )


        page[
            y:y + height,
            :width
        ] = line_image


        y += (
            height
            +
            line_gap
        )


    return page


# ============================================================
# SAVE OUTPUT
# ============================================================

def save_output(
    image,
    number
):

    output_path = (
        OUTPUT_DIR
        /
        f"8f_mvp_{number:02d}.png"
    )


    success = cv2.imwrite(
        str(output_path),
        image
    )


    if not success:

        raise IOError(
            f"Could not save output:\n"
            f"{output_path}"
        )


    return output_path


# ============================================================
# LIBRARY SUMMARY
# ============================================================

def print_library_summary(
    glyphs
):

    print()
    print(
        "GLYPH LIBRARY"
    )

    print(
        "-" * 60
    )


    uppercase = sum(
        1
        for char in glyphs
        if char.isupper()
    )


    lowercase = sum(
        1
        for char in glyphs
        if char.islower()
    )


    numbers = sum(
        1
        for char in glyphs
        if char.isdigit()
    )


    print(
        f"Uppercase glyphs: {uppercase}"
    )


    print(
        f"Lowercase glyphs: {lowercase}"
    )


    print(
        f"Number glyphs:    {numbers}"
    )


    print(
        f"Total characters: {len(glyphs)}"
    )


    missing = [

        char

        for char in (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "abcdefghijklmnopqrstuvwxyz"
            "0123456789"
        )

        if char not in glyphs

    ]


    if missing:

        print()

        print(
            "Missing glyphs:"
        )

        print(
            " ".join(
                missing
            )
        )


    print(
        "-" * 60
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)

    print(
        "8F - PERSONAL HANDWRITING MVP"
    )

    print("=" * 70)

    print()


    # --------------------------------------------------------
    # Check glyph directory.
    # --------------------------------------------------------

    if not GLYPH_DIR.exists():

        raise FileNotFoundError(
            f"Glyph directory not found:\n"
            f"{GLYPH_DIR}"
        )


    # --------------------------------------------------------
    # Load glyphs.
    # --------------------------------------------------------

    glyphs = load_glyph_library()


    if not glyphs:

        raise RuntimeError(
            "No glyphs were found."
        )


    print_library_summary(
        glyphs
    )


    print()

    print(
        f"Glyph height: "
        f"{TARGET_GLYPH_HEIGHT}px"
    )


    print(
        "Ink color: blue"
    )


    print(
        "Glyph background: transparent"
    )


    print()

    print(
        "Enter text."
    )


    print(
        "Press ENTER on an empty line to exit."
    )


    print()


    generation_number = 1


    while True:

        try:

            text = input(
                "Text > "
            ).strip()


        except (
            KeyboardInterrupt,
            EOFError
        ):

            print()

            break


        if not text:

            break


        print()

        print(
            "Generating..."
        )


        try:

            image = render_text(
                text,
                glyphs
            )


            output_path = save_output(
                image,
                generation_number
            )


            print()

            print(
                "Generated successfully."
            )


            print(
                f"Text: {text}"
            )


            print(
                f"Output:"
            )


            print(
                f"  {output_path}"
            )


            # ------------------------------------------------
            # Missing characters.
            # ------------------------------------------------

            missing = sorted({

                character

                for character in text

                if (
                    character != " "
                    and
                    character not in glyphs
                    and
                    not (
                        character.isupper()
                        and
                        character.lower()
                        in glyphs
                    )
                )

            })


            if missing:

                print()

                print(
                    "WARNING - Missing glyphs:"
                )


                print(
                    " ".join(
                        missing
                    )
                )


            print()


            generation_number += 1


        except Exception as error:

            print()

            print(
                "ERROR:"
            )


            print(
                str(error)
            )


            print()


    print()

    print("=" * 70)

    print(
        "8F MVP CLOSED"
    )

    print("=" * 70)

    print()


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()