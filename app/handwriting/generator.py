import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

HANDWRITING_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "handwriting"
)

WORDS_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "words"
)

STYLE_PATH = (
    HANDWRITING_DIR
    / "style_profile.json"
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
# TEXT INPUT
# ============================================================

print()
print("=" * 60)
print("HANDWRITING AI - TEXT INPUT")
print("=" * 60)
print()
print("Enter the text you want to generate.")
print("You can enter multiple lines.")
print("Press ENTER on an empty line when finished.")
print()

text_lines = []

while True:

    line = input()

    if line == "":
        break

    text_lines.append(line)


TEXT = "\n".join(
    text_lines
)


if not TEXT.strip():

    raise ValueError(
        "No text was entered."
    )


# ============================================================
# PAGE SETTINGS
# ============================================================

PAGE_WIDTH = 1600
PAGE_HEIGHT = 2200

MARGIN_LEFT = 110
MARGIN_RIGHT = 110

MARGIN_TOP = 140
MARGIN_BOTTOM = 120


# ============================================================
# NATURAL VARIATION
# ============================================================

SCALE_VARIATION = 0.035

ROTATION_VARIATION = 1.0

BASELINE_WORD_VARIATION = 2.5

CHARACTER_GAP_VARIATION = 1.5

WORD_GAP_VARIATION = 4.0

CHARACTER_OVERLAP = 1.5

LINE_HEIGHT_MULTIPLIER = 1.55


# ============================================================
# LOAD STYLE PROFILE
# ============================================================

if not STYLE_PATH.exists():

    raise FileNotFoundError(
        "style_profile.json not found.\n"
        "Run style_profile.py first."
    )


with open(
    STYLE_PATH,
    "r",
    encoding="utf-8"
) as file:

    STYLE = json.load(
        file
    )


STYLE_VECTOR = STYLE.get(
    "style_vector",
    {}
)


MEAN_LOWERCASE_HEIGHT = float(
    STYLE_VECTOR.get(
        "mean_lowercase_height",
        80.0
    )
)


MEAN_UPPERCASE_HEIGHT = float(
    STYLE_VECTOR.get(
        "mean_uppercase_height",
        MEAN_LOWERCASE_HEIGHT * 1.25
    )
)


MEAN_CHARACTER_GAP = float(
    STYLE_VECTOR.get(
        "mean_lowercase_character_gap",
        8.0
    )
)


MEAN_WORD_GAP = float(
    STYLE_VECTOR.get(
        "mean_word_gap",
        35.0
    )
)


# ============================================================
# NATURAL WORDS FROM YOUR PRIMARY SAMPLE
# ============================================================

NATURAL_WORD_LAYOUT = {

    "line_04": [
        "The",
        "quick",
        "brown",
        "fox",
        "jumps",
        "over",
        "the",
        "lazy",
        "dog"
    ],

    "line_05": [
        "Pack",
        "my",
        "box",
        "with",
        "five",
        "dozen",
        "liquor",
        "jugs"
    ],

    "line_06": [
        "Sphinx",
        "of",
        "black",
        "quartz",
        "judge",
        "my",
        "vow"
    ]
}


# ============================================================
# CACHES
# ============================================================

glyph_cache = {}

natural_word_cache = {}


# ============================================================
# NORMALIZE WORD
# ============================================================

def normalize_word(word):

    return re.sub(
        r"[^A-Za-z0-9]",
        "",
        word
    ).lower()


# ============================================================
# CONVERT WHITE-ON-BLACK TO BLACK-ON-TRANSPARENT
# ============================================================

def white_ink_to_transparent(
    grayscale
):

    array = np.array(
        grayscale
    )


    rgba = np.zeros(
        (
            array.shape[0],
            array.shape[1],
            4
        ),
        dtype=np.uint8
    )


    # Black ink

    rgba[:, :, 0] = 0
    rgba[:, :, 1] = 0
    rgba[:, :, 2] = 0


    # White handwriting becomes opacity

    rgba[:, :, 3] = array


    return Image.fromarray(
        rgba,
        "RGBA"
    )


# ============================================================
# TRIM EMPTY SPACE
# ============================================================

def trim_to_ink(
    image
):

    alpha = image.getchannel(
        "A"
    )


    bbox = alpha.getbbox()


    if bbox is None:

        return image


    return image.crop(
        bbox
    )


# ============================================================
# FIND NATURAL HANDWRITTEN WORD
# ============================================================

def find_natural_word(
    word
):

    normalized = normalize_word(
        word
    )


    if normalized in natural_word_cache:

        return natural_word_cache[
            normalized
        ]


    for line_name, words in (
        NATURAL_WORD_LAYOUT.items()
    ):

        for index, known_word in enumerate(
            words
        ):

            if (
                normalize_word(
                    known_word
                )
                ==
                normalized
            ):

                word_path = (
                    WORDS_DIR
                    / line_name
                    / f"word_{index:02d}.png"
                )


                if not word_path.exists():

                    continue


                grayscale = Image.open(
                    word_path
                ).convert(
                    "L"
                )


                word_image = (
                    white_ink_to_transparent(
                        grayscale
                    )
                )


                word_image = trim_to_ink(
                    word_image
                )


                natural_word_cache[
                    normalized
                ] = word_image


                return word_image


    natural_word_cache[
        normalized
    ] = None


    return None


# ============================================================
# CALCULATE TARGET HANDWRITING HEIGHT
# ============================================================

def calculate_target_height():

    heights = []


    for line_name, words in (
        NATURAL_WORD_LAYOUT.items()
    ):

        for index in range(
            len(words)
        ):

            path = (
                WORDS_DIR
                / line_name
                / f"word_{index:02d}.png"
            )


            if not path.exists():

                continue


            grayscale = Image.open(
                path
            ).convert(
                "L"
            )


            image = white_ink_to_transparent(
                grayscale
            )


            image = trim_to_ink(
                image
            )


            bbox = (
                image
                .getchannel("A")
                .getbbox()
            )


            if bbox is None:

                continue


            height = (
                bbox[3]
                -
                bbox[1]
            )


            if height > 0:

                heights.append(
                    height
                )


    if not heights:

        return max(
            55.0,
            MEAN_LOWERCASE_HEIGHT
        )


    target = float(
        np.median(
            heights
        )
    )


    return max(
        55.0,
        min(
            target,
            90.0
        )
    )


TARGET_HANDWRITING_HEIGHT = (
    calculate_target_height()
)


# ============================================================
# RESIZE TO INK HEIGHT
# ============================================================

def resize_to_ink_height(
    image,
    target_height
):

    bbox = (
        image
        .getchannel("A")
        .getbbox()
    )


    if bbox is None:

        return image


    current_height = (
        bbox[3]
        -
        bbox[1]
    )


    if current_height <= 0:

        return image


    scale = (
        target_height
        /
        current_height
    )


    new_width = max(
        1,
        int(
            image.width
            *
            scale
        )
    )


    new_height = max(
        1,
        int(
            image.height
            *
            scale
        )
    )


    return image.resize(
        (
            new_width,
            new_height
        ),
        Image.Resampling.LANCZOS
    )


# ============================================================
# PREPARE NATURAL WORD
# ============================================================

def prepare_natural_word(
    word_image
):

    variation = random.uniform(
        1.0 - SCALE_VARIATION,
        1.0 + SCALE_VARIATION
    )


    target_height = (
        TARGET_HANDWRITING_HEIGHT
        *
        variation
    )


    word_image = resize_to_ink_height(
        word_image,
        target_height
    )


    # Don't rotate real handwritten words.
    # Their original slant is already part of the sample.

    return trim_to_ink(
        word_image
    )


# ============================================================
# GET GLYPH PATH
# ============================================================

def get_glyph_path(
    character
):

    if character.isupper():

        return (
            HANDWRITING_DIR
            / "uppercase"
            / character
            / f"{character}_001.png"
        )


    if character.islower():

        return (
            HANDWRITING_DIR
            / "lowercase"
            / character
            / f"{character}_001.png"
        )


    if character.isdigit():

        return (
            HANDWRITING_DIR
            / "numbers"
            / character
            / f"{character}_001.png"
        )


    return None


# ============================================================
# LOAD GLYPH
# ============================================================

def load_glyph(
    character
):

    if character in glyph_cache:

        return glyph_cache[
            character
        ]


    path = get_glyph_path(
        character
    )


    if path is None:

        return None


    grayscale = Image.open(
        path
    ).convert(
        "L"
    )


    glyph = (
        white_ink_to_transparent(
            grayscale
        )
    )


    glyph = trim_to_ink(
        glyph
    )


    glyph_cache[
        character
    ] = glyph


    return glyph


# ============================================================
# PREPARE SYNTHETIC GLYPH
# ============================================================

def prepare_glyph(
    character
):

    glyph = load_glyph(
        character
    )


    if glyph is None:

        return None


    if character.isupper():

        target_height = (
            MEAN_UPPERCASE_HEIGHT
        )

    else:

        target_height = (
            MEAN_LOWERCASE_HEIGHT
        )


    target_height *= random.uniform(
        1.0 - SCALE_VARIATION,
        1.0 + SCALE_VARIATION
    )


    glyph = resize_to_ink_height(
        glyph,
        target_height
    )


    angle = random.uniform(
        -ROTATION_VARIATION,
        ROTATION_VARIATION
    )


    glyph = glyph.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True
    )


    return trim_to_ink(
        glyph
    )


# ============================================================
# CREATE UNKNOWN WORD FROM PERSONAL GLYPHS
# ============================================================

def create_synthetic_word(
    word
):

    glyphs = []


    for character in word:

        glyph = prepare_glyph(
            character
        )


        if glyph is None:

            # Unsupported characters are skipped
            # for this prototype.

            continue


        glyphs.append(
            (
                character,
                glyph
            )
        )


    if not glyphs:

        return None


    # --------------------------------------------------------
    # Calculate dimensions
    # --------------------------------------------------------

    advances = []

    total_width = 10

    max_height = 0


    for character, glyph in glyphs:

        bbox = (
            glyph
            .getchannel("A")
            .getbbox()
        )


        if bbox is None:

            continue


        ink_width = (
            bbox[2]
            -
            bbox[0]
        )


        gap = random.uniform(
            -CHARACTER_GAP_VARIATION,
            CHARACTER_GAP_VARIATION
        )


        advance = (
            ink_width
            +
            MEAN_CHARACTER_GAP
            -
            CHARACTER_OVERLAP
            +
            gap
        )


        advance = max(
            1,
            advance
        )


        advances.append(
            advance
        )


        total_width += advance


        max_height = max(
            max_height,
            glyph.height
        )


    canvas_height = int(
        max(
            max_height * 1.5,
            MEAN_LOWERCASE_HEIGHT * 2.0
        )
    )


    canvas_width = int(
        total_width + 20
    )


    word_canvas = Image.new(
        "RGBA",
        (
            canvas_width,
            canvas_height
        ),
        (
            0,
            0,
            0,
            0
        )
    )


    baseline = int(
        canvas_height * 0.72
    )


    x = 5


    for index, (
        character,
        glyph
    ) in enumerate(
        glyphs
    ):

        bbox = (
            glyph
            .getchannel("A")
            .getbbox()
        )


        if bbox is None:

            continue


        baseline_shift = random.uniform(
            -1.5,
            1.5
        )


        paste_y = int(
            baseline
            -
            bbox[3]
            +
            baseline_shift
        )


        word_canvas.alpha_composite(
            glyph,
            (
                int(x),
                paste_y
            )
        )


        x += advances[index]


    return trim_to_ink(
        word_canvas
    )


# ============================================================
# PREPARE WORD
# ============================================================

def prepare_word(
    word
):

    natural = find_natural_word(
        word
    )


    if natural is not None:

        return (
            prepare_natural_word(
                natural
            ),
            True
        )


    synthetic = create_synthetic_word(
        word
    )


    return (
        synthetic,
        False
    )


# ============================================================
# CREATE UNRULED PAGE
# ============================================================

canvas = Image.new(
    "RGBA",
    (
        PAGE_WIDTH,
        PAGE_HEIGHT
    ),
    (
        255,
        255,
        252,
        255
    )
)


# ============================================================
# PAGE PARAMETERS
# ============================================================

LINE_HEIGHT = max(
    110,
    int(
        TARGET_HANDWRITING_HEIGHT
        *
        LINE_HEIGHT_MULTIPLIER
    )
)


BASELINE_START = (
    MARGIN_TOP
    +
    TARGET_HANDWRITING_HEIGHT
)


current_x = (
    MARGIN_LEFT
)


current_baseline = (
    BASELINE_START
)


# ============================================================
# TOKENIZE TEXT
# ============================================================

tokens = re.findall(
    r"[A-Za-z0-9]+|[.,!?;:]|\n",
    TEXT
)


# ============================================================
# DRAWER
# ============================================================

draw = ImageDraw.Draw(
    canvas
)


# ============================================================
# PROCESS TOKENS
# ============================================================

for token in tokens:

    # --------------------------------------------------------
    # NEW LINE
    # --------------------------------------------------------

    if token == "\n":

        current_x = MARGIN_LEFT

        current_baseline += LINE_HEIGHT

        continue


    # --------------------------------------------------------
    # PUNCTUATION
    # --------------------------------------------------------

    if token in [
        ".",
        ",",
        "!",
        "?",
        ";",
        ":"
    ]:

        if token == ".":

            px = int(
                current_x + 2
            )

            py = int(
                current_baseline - 4
            )


            draw.ellipse(
                (
                    px,
                    py,
                    px + 6,
                    py + 6
                ),
                fill=(
                    20,
                    20,
                    20,
                    255
                )
            )


            current_x += 12


        elif token == ",":

            px = int(
                current_x + 2
            )

            py = int(
                current_baseline - 6
            )


            draw.ellipse(
                (
                    px,
                    py,
                    px + 5,
                    py + 5
                ),
                fill=(
                    20,
                    20,
                    20,
                    255
                )
            )


            draw.line(
                (
                    px + 3,
                    py + 4,
                    px,
                    py + 12
                ),
                fill=(
                    20,
                    20,
                    20,
                    255
                ),
                width=2
            )


            current_x += 12


        elif token == "!":

            draw.line(
                (
                    int(current_x + 3),
                    int(current_baseline - 42),
                    int(current_x + 3),
                    int(current_baseline - 12)
                ),
                fill=(
                    20,
                    20,
                    20,
                    255
                ),
                width=3
            )


            draw.ellipse(
                (
                    int(current_x),
                    int(current_baseline - 7),
                    int(current_x + 6),
                    int(current_baseline - 1)
                ),
                fill=(
                    20,
                    20,
                    20,
                    255
                )
            )


            current_x += 15


        elif token == "?":

            current_x += 16


        else:

            current_x += 15


        continue


    # --------------------------------------------------------
    # PREPARE WORD
    # --------------------------------------------------------

    word_image, is_natural = (
        prepare_word(
            token
        )
    )


    if word_image is None:

        continue


    bbox = (
        word_image
        .getchannel("A")
        .getbbox()
    )


    if bbox is None:

        continue


    word_width = (
        bbox[2]
        -
        bbox[0]
    )


    # --------------------------------------------------------
    # WRAP
    # --------------------------------------------------------

    if (
        current_x
        +
        word_width
        >
        PAGE_WIDTH
        -
        MARGIN_RIGHT
    ):

        current_x = MARGIN_LEFT

        current_baseline += LINE_HEIGHT


    # --------------------------------------------------------
    # SMALL NATURAL POSITION VARIATION
    # --------------------------------------------------------

    horizontal_shift = random.uniform(
        -2.0,
        2.0
    )


    baseline_shift = random.uniform(
        -BASELINE_WORD_VARIATION,
        BASELINE_WORD_VARIATION
    )


    paste_x = int(
        current_x
        -
        bbox[0]
        +
        horizontal_shift
    )


    paste_y = int(
        current_baseline
        -
        bbox[3]
        +
        baseline_shift
    )


    # --------------------------------------------------------
    # PASTE WORD
    # --------------------------------------------------------

    canvas.alpha_composite(
        word_image,
        (
            paste_x,
            paste_y
        )
    )


    # --------------------------------------------------------
    # WORD SPACING
    # --------------------------------------------------------

    gap = (
        MEAN_WORD_GAP
        *
        0.90
        +
        random.uniform(
            -WORD_GAP_VARIATION,
            WORD_GAP_VARIATION
        )
    )


    gap = max(
        18,
        gap
    )


    current_x += (
        word_width
        +
        gap
    )


# ============================================================
# SAVE OUTPUT
# ============================================================

output_path = (
    OUTPUT_DIR /
    "handwriting_test.png"
)


canvas.convert(
    "RGB"
).save(
    output_path
)


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 60)

print(
    "HANDWRITING GENERATION COMPLETE"
)

print("=" * 60)

print()

print(
    f"Output: {output_path}"
)

print(
    f"Target handwriting height: "
    f"{TARGET_HANDWRITING_HEIGHT:.2f}px"
)

print(
    f"Line height: "
    f"{LINE_HEIGHT}px"
)

print(
    f"Character gap: "
    f"{MEAN_CHARACTER_GAP:.2f}px"
)

print(
    f"Word gap: "
    f"{MEAN_WORD_GAP:.2f}px"
)

print()

print(
    "Known words → real handwritten samples"
)

print(
    "Unknown words → personal glyph synthesis"
)

print()

print("=" * 60)