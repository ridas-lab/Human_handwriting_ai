import cv2
from pathlib import Path


# ==================================================
# PATHS
# ==================================================

input_path = Path(
    "data/raw/sample_01.jpeg"
)

output_dir = Path(
    "data/processed"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# READ IMAGE
# ==================================================

image = cv2.imread(
    str(input_path)
)

if image is None:
    raise FileNotFoundError(
        f"Could not read {input_path}"
    )


print(
    f"Original image size: "
    f"{image.shape[1]} x {image.shape[0]}"
)


# ==================================================
# GRAYSCALE
# ==================================================

gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)


# ==================================================
# REDUCE SMALL CAMERA NOISE
# ==================================================

gray_blur = cv2.GaussianBlur(
    gray,
    (3, 3),
    0
)


# ==================================================
# ADAPTIVE THRESHOLD
#
# White = handwriting
# Black = background
# ==================================================

binary = cv2.adaptiveThreshold(
    gray_blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY_INV,
    31,
    10
)


# ==================================================
# REMOVE VERY SMALL NOISE
# ==================================================

kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT,
    (2, 2)
)

binary = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel
)


# ==================================================
# SAVE OUTPUTS
# ==================================================

gray_path = (
    output_dir /
    "sample_01_gray.png"
)

binary_path = (
    output_dir /
    "sample_01_binary.png"
)


cv2.imwrite(
    str(gray_path),
    gray
)

cv2.imwrite(
    str(binary_path),
    binary
)


print()
print("Preprocessing complete.")

print(
    f"Grayscale: {gray_path}"
)

print(
    f"Binary: {binary_path}"
)