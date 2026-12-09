import cv2
import numpy as np
import json
import math
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

handwriting_dir = Path(
    "data/processed/handwriting"
)

words_dir = Path(
    "data/processed/words"
)

lines_dir = Path(
    "data/processed/lines"
)

output_path = (
    handwriting_dir /
    "style_profile.json"
)


# ============================================================
# CATEGORIES
# ============================================================

CATEGORIES = [
    "uppercase",
    "lowercase",
    "numbers"
]


# ============================================================
# UTILITY
# ============================================================

def read_binary_image(path):

    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        return None

    binary = (
        image > 0
    ).astype(np.uint8)

    return binary


# ============================================================
# GLYPH MEASUREMENT
# ============================================================

def measure_glyph(path):

    binary = read_binary_image(
        path
    )

    if binary is None:
        return None


    ys, xs = np.where(
        binary > 0
    )


    if len(xs) == 0:
        return None


    # --------------------------------------------------------
    # Bounding box
    # --------------------------------------------------------

    x_min = int(
        xs.min()
    )

    x_max = int(
        xs.max()
    )

    y_min = int(
        ys.min()
    )

    y_max = int(
        ys.max()
    )


    width = (
        x_max -
        x_min +
        1
    )

    height = (
        y_max -
        y_min +
        1
    )


    # --------------------------------------------------------
    # Ink area / density
    # --------------------------------------------------------

    ink_area = int(
        len(xs)
    )


    density = (
        ink_area /
        (width * height)
    )


    # --------------------------------------------------------
    # Aspect ratio
    # --------------------------------------------------------

    aspect_ratio = (
        width /
        height
    )


    # --------------------------------------------------------
    # Stroke thickness estimate
    #
    # Distance transform estimates how far each ink pixel
    # is from the boundary.
    #
    # Approximate stroke diameter =
    # 2 × median distance.
    # --------------------------------------------------------

    distance = cv2.distanceTransform(
        (
            binary *
            255
        ).astype(np.uint8),
        cv2.DIST_L2,
        5
    )


    positive_distances = (
        distance[
            binary > 0
        ]
    )


    if len(positive_distances) > 0:

        stroke_thickness = (
            2 *
            float(
                np.median(
                    positive_distances
                )
            )
        )

    else:

        stroke_thickness = 0.0


    # --------------------------------------------------------
    # Slant proxy
    #
    # Fit x as a function of y.
    #
    # This estimates how much the ink drifts horizontally
    # as it moves vertically.
    #
    # This is a proxy, NOT a perfect handwriting-slant
    # measurement.
    # --------------------------------------------------------

    if len(xs) >= 2:

        slope = np.polyfit(
            ys.astype(np.float32),
            xs.astype(np.float32),
            1
        )[0]

        slant_angle = math.degrees(
            math.atan(
                slope
            )
        )

    else:

        slant_angle = 0.0


    return {

        "width": width,

        "height": height,

        "aspect_ratio": float(
            aspect_ratio
        ),

        "ink_area": ink_area,

        "ink_density": float(
            density
        ),

        "stroke_thickness": float(
            stroke_thickness
        ),

        "slant_proxy_degrees": float(
            slant_angle
        )

    }


# ============================================================
# COLLECT GLYPH MEASUREMENTS
# ============================================================

def collect_glyph_measurements(
    category
):

    category_dir = (
        handwriting_dir /
        category
    )


    measurements = []


    if not category_dir.exists():

        return measurements


    for character_dir in sorted(
        category_dir.iterdir()
    ):

        if not character_dir.is_dir():
            continue


        character = (
            character_dir.name
        )


        for image_path in sorted(
            character_dir.glob("*.png")
        ):

            measurement = measure_glyph(
                image_path
            )


            if measurement is None:
                continue


            measurement[
                "character"
            ] = character


            measurement[
                "file"
            ] = str(
                image_path
            )


            measurements.append(
                measurement
            )


    return measurements


# ============================================================
# STATISTICS
# ============================================================

def statistics(values):

    if not values:

        return {}


    array = np.array(
        values,
        dtype=np.float32
    )


    return {

        "count": int(
            len(array)
        ),

        "mean": float(
            np.mean(array)
        ),

        "median": float(
            np.median(array)
        ),

        "std": float(
            np.std(array)
        ),

        "min": float(
            np.min(array)
        ),

        "max": float(
            np.max(array)

        )

    }


# ============================================================
# BUILD CATEGORY PROFILE
# ============================================================

def build_category_profile(
    measurements
):

    if not measurements:

        return {}


    return {

        "sample_count": len(
            measurements
        ),

        "width": statistics([
            m["width"]
            for m in measurements
        ]),

        "height": statistics([
            m["height"]
            for m in measurements
        ]),

        "aspect_ratio": statistics([
            m["aspect_ratio"]
            for m in measurements
        ]),

        "ink_density": statistics([
            m["ink_density"]
            for m in measurements
        ]),

        "stroke_thickness": statistics([
            m["stroke_thickness"]
            for m in measurements
        ]),

        "slant_proxy_degrees": statistics([
            m["slant_proxy_degrees"]
            for m in measurements
        ])

    }


# ============================================================
# CHARACTER SPACING
# ============================================================

def calculate_character_spacing():

    metadata_path = (
        handwriting_dir /
        "glyphs.json"
    )


    if not metadata_path.exists():

        return {}


    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(
            f
        )


    result = {}


    for category in [
        "uppercase",
        "lowercase",
        "numbers"
    ]:

        entries = data.get(
            category
        )


        if not entries:
            continue


        entries = sorted(
            entries,
            key=lambda x: x["x"]
        )


        gaps = []


        for current, next_item in zip(
            entries,
            entries[1:]
        ):

            current_end = (
                current["x"] +
                current["width"]
            )


            gap = (
                next_item["x"] -
                current_end
            )


            if gap >= 0:

                gaps.append(
                    gap
                )


        result[
            category
        ] = statistics(
            gaps
        )


    return result


# ============================================================
# WORD SPACING
# ============================================================

def calculate_word_spacing():

    metadata_path = (
        words_dir /
        "all_words.json"
    )


    if not metadata_path.exists():

        return {}


    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as f:

        data = json.load(
            f
        )


    gaps = []


    for line in data:

        words = line.get(
            "words",
            []
        )


        words = sorted(
            words,
            key=lambda x: x["x_start"]
        )


        for current, next_word in zip(
            words,
            words[1:]
        ):

            current_end = (
                current["x_end"]
            )


            gap = (
                next_word["x_start"] -
                current_end
            )


            if gap >= 0:

                gaps.append(
                    gap
                )


    return statistics(
        gaps
    )


# ============================================================
# BASELINE ESTIMATION
# ============================================================

def estimate_line_baseline(
    image
):

    binary = (
        image > 0
    )


    ys, xs = np.where(
        binary
    )


    if len(ys) == 0:

        return None


    # Use a robust percentile instead of
    # simply taking the lowest pixel because
    # descenders such as g/p/y can extend downward.

    baseline = np.percentile(
        ys,
        75
    )


    return float(
        baseline
    )


# ============================================================
# NATURAL-LINE PROFILE
# ============================================================

def calculate_baseline_profile():

    line_files = []

    for filename in [
        "line_04.png",
        "line_05.png",
        "line_06.png"
    ]:

        path = (
            lines_dir /
            filename
        )


        if path.exists():

            line_files.append(
                path
            )


    baselines = []


    line_details = []


    for line_path in line_files:

        image = cv2.imread(
            str(line_path),
            cv2.IMREAD_GRAYSCALE
        )


        if image is None:
            continue


        baseline = estimate_line_baseline(
            image
        )


        if baseline is None:
            continue


        baselines.append(
            baseline
        )


        line_details.append({

            "line": line_path.stem,

            "height": int(
                image.shape[0]
            ),

            "baseline_y": float(
                baseline
            )

        })


    profile = {

        "line_details": line_details,

        "baseline_y": statistics(
            baselines
        )

    }


    return profile


# ============================================================
# OVERALL STYLE VECTOR
# ============================================================

def build_style_vector(
    category_profiles,
    character_spacing,
    word_spacing
):

    lowercase = category_profiles.get(
        "lowercase",
        {}
    )

    uppercase = category_profiles.get(
        "uppercase",
        {}
    )


    vector = {}


    # --------------------------------------------------------
    # Lowercase writing size
    # --------------------------------------------------------

    if lowercase:

        vector[
            "mean_lowercase_height"
        ] = lowercase[
            "height"
        ][
            "mean"
        ]


        vector[
            "mean_lowercase_width"
        ] = lowercase[
            "width"
        ][
            "mean"
        ]


        vector[
            "mean_lowercase_stroke"
        ] = lowercase[
            "stroke_thickness"
        ][
            "mean"
        ]


        vector[
            "mean_lowercase_density"
        ] = lowercase[
            "ink_density"
        ][
            "mean"
        ]


        vector[
            "mean_lowercase_slant"
        ] = lowercase[
            "slant_proxy_degrees"
        ][
            "mean"
        ]


    # --------------------------------------------------------
    # Uppercase size
    # --------------------------------------------------------

    if uppercase:

        vector[
            "mean_uppercase_height"
        ] = uppercase[
            "height"
        ][
            "mean"
        ]


    # --------------------------------------------------------
    # Character spacing
    # --------------------------------------------------------

    if (
        "lowercase"
        in
        character_spacing
    ):

        vector[
            "mean_lowercase_character_gap"
        ] = character_spacing[
            "lowercase"
        ][
            "mean"
        ]


    # --------------------------------------------------------
    # Word spacing
    # --------------------------------------------------------

    if word_spacing:

        vector[
            "mean_word_gap"
        ] = word_spacing[
            "mean"
        ]


    return vector


# ============================================================
# MAIN
# ============================================================

print()
print("=" * 60)

print(
    "BUILDING PERSONAL HANDWRITING STYLE PROFILE"
)

print("=" * 60)


# ============================================================
# 1. GLYPH MEASUREMENTS
# ============================================================

all_measurements = {}

category_profiles = {}


for category in CATEGORIES:

    measurements = (
        collect_glyph_measurements(
            category
        )
    )


    all_measurements[
        category
    ] = measurements


    category_profiles[
        category
    ] = build_category_profile(
        measurements
    )


    print()

    print(
        f"{category}: "
        f"{len(measurements)} glyphs measured."
    )


# ============================================================
# 2. CHARACTER SPACING
# ============================================================

character_spacing = (
    calculate_character_spacing()
)


# ============================================================
# 3. WORD SPACING
# ============================================================

word_spacing = (
    calculate_word_spacing()
)


# ============================================================
# 4. BASELINE PROFILE
# ============================================================

baseline_profile = (
    calculate_baseline_profile()
)


# ============================================================
# 5. BUILD STYLE VECTOR
# ============================================================

style_vector = build_style_vector(

    category_profiles,

    character_spacing,

    word_spacing

)


# ============================================================
# 6. BUILD FINAL PROFILE
# ============================================================

profile = {

    "version": "1.0",

    "source_sample": "sample_01",

    "category_profiles": category_profiles,

    "character_spacing": character_spacing,

    "word_spacing": word_spacing,

    "baseline": baseline_profile,

    "style_vector": style_vector

}


# ============================================================
# 7. SAVE JSON
# ============================================================

with open(
    output_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        profile,
        f,
        indent=4
    )


# ============================================================
# 8. PRINT HUMAN-READABLE SUMMARY
# ============================================================

print()
print("=" * 60)

print(
    "STYLE PROFILE"
)

print("=" * 60)


for category in CATEGORIES:

    category_profile = (
        category_profiles.get(
            category,
            {}
        )
    )


    if not category_profile:
        continue


    print()
    print(
        category.upper()
    )


    print(
        "Mean width:",
        round(
            category_profile[
                "width"
            ]["mean"],
            2
        )
    )


    print(
        "Mean height:",
        round(
            category_profile[
                "height"
            ]["mean"],
            2
        )
    )


    print(
        "Mean aspect ratio:",
        round(
            category_profile[
                "aspect_ratio"
            ]["mean"],
            3
        )
    )


    print(
        "Mean ink density:",
        round(
            category_profile[
                "ink_density"
            ]["mean"],
            3
        )
    )


    print(
        "Mean stroke thickness:",
        round(
            category_profile[
                "stroke_thickness"
            ]["mean"],
            2
        )
    )


    print(
        "Mean slant proxy:",
        round(
            category_profile[
                "slant_proxy_degrees"
            ]["mean"],
            2
        ),
        "degrees"
    )


# ============================================================
# SPACING
# ============================================================

print()
print(
    "CHARACTER SPACING"
)


for category, stats in (
    character_spacing.items()
):

    print(
        f"{category}: "
        f"{stats.get('mean', 0):.2f} px"
    )


print()

print(
    "WORD SPACING:"
)


if word_spacing:

    print(
        f"{word_spacing['mean']:.2f} px"
    )


# ============================================================
# BASELINE
# ============================================================

baseline_stats = (
    baseline_profile.get(
        "baseline_y",
        {}
    )
)


if baseline_stats:

    print()

    print(
        "BASELINE POSITION:"
    )

    print(
        f"Mean: "
        f"{baseline_stats['mean']:.2f} px"
    )

    print(
        f"Variation (std): "
        f"{baseline_stats['std']:.2f} px"
    )


# ============================================================
# FINAL VECTOR
# ============================================================

print()
print(
    "STYLE VECTOR:"
)


for key, value in style_vector.items():

    print(
        f"{key}: "
        f"{value:.3f}"
    )


print()
print("=" * 60)

print(
    "Style profile created successfully."
)

print(
    f"Saved to: {output_path}"
)

print("=" * 60)