import json
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, scrolledtext

from PIL import Image, ImageTk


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
    / "training_pairs"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


PAIRS_PATH = (
    OUTPUT_DIR
    / "training_pairs.json"
)


# ============================================================
# SETTINGS
# ============================================================

# Start with 30 high-quality pairs.
#
# Later we can increase this to 60, 100, etc.

MAX_PAIRS = 30


# Maximum display dimensions for a handwriting line.

DISPLAY_WIDTH = 1100
DISPLAY_HEIGHT = 300


# ============================================================
# FIND ALL LINE IMAGES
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
        "No line images found."
    )


# ============================================================
# LOAD EXISTING PAIRS
# ============================================================

existing_pairs = []


if PAIRS_PATH.exists():

    try:

        with open(
            PAIRS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            existing_pairs = json.load(
                file
            )


        if not isinstance(
            existing_pairs,
            list
        ):

            existing_pairs = []


    except Exception:

        existing_pairs = []


# ============================================================
# EXISTING IMAGE PATHS
# ============================================================

already_paired = {

    str(
        Path(
            pair["image"]
        ).resolve()
    )

    for pair in existing_pairs

    if (
        isinstance(
            pair,
            dict
        )
        and
        "image" in pair
    )

}


# ============================================================
# BUILD REMAINING LIST
# ============================================================

remaining_files = [

    path

    for path in line_files

    if (
        str(
            path.resolve()
        )
        not in
        already_paired
    )

]


# ============================================================
# STOP IF ENOUGH PAIRS ALREADY EXIST
# ============================================================

if len(existing_pairs) >= MAX_PAIRS:

    print()
    print(
        "=" * 60
    )

    print(
        "TRAINING PAIRS ALREADY COMPLETE"
    )

    print(
        "=" * 60
    )

    print()

    print(
        f"Existing pairs: "
        f"{len(existing_pairs)}"
    )

    print(
        f"Target pairs: "
        f"{MAX_PAIRS}"
    )

    print()

    print(
        f"File: {PAIRS_PATH}"
    )

    print()

    raise SystemExit


# ============================================================
# TKINTER APPLICATION
# ============================================================

root = tk.Tk()

root.title(
    "Handwriting AI - 8D Training Pair Builder"
)


root.geometry(
    "1250x750"
)


root.minsize(
    950,
    650
)


# ============================================================
# STATE
# ============================================================

current_index = 0

pairs = list(
    existing_pairs
)

current_image = None

current_photo = None


# ============================================================
# HEADER
# ============================================================

header = tk.Frame(
    root
)

header.pack(
    fill="x",
    padx=20,
    pady=10
)


title_label = tk.Label(
    header,
    text="8D — Text ↔ Handwriting Pair Builder",
    font=(
        "Segoe UI",
        18,
        "bold"
    )
)


title_label.pack(
    anchor="w"
)


progress_label = tk.Label(
    header,
    text="",
    font=(
        "Segoe UI",
        10
    )
)


progress_label.pack(
    anchor="w",
    pady=(4, 0)
)


# ============================================================
# IMAGE FRAME
# ============================================================

image_frame = tk.Frame(
    root,
    bd=1,
    relief="solid"
)

image_frame.pack(
    fill="both",
    expand=False,
    padx=20,
    pady=10
)


image_label = tk.Label(
    image_frame,
    text="Loading...",
    bg="white"
)


image_label.pack(
    fill="both",
    expand=True,
    padx=10,
    pady=10
)


# ============================================================
# SOURCE LABEL
# ============================================================

source_label = tk.Label(
    root,
    text="",
    font=(
        "Segoe UI",
        9
    )
)


source_label.pack(
    anchor="w",
    padx=20
)


# ============================================================
# TEXT LABEL
# ============================================================

text_label = tk.Label(
    root,
    text=(
        "Type the exact transcription of the handwriting "
        "shown above:"
    ),
    font=(
        "Segoe UI",
        11,
        "bold"
    )
)


text_label.pack(
    anchor="w",
    padx=20,
    pady=(12, 5)
)


# ============================================================
# TEXT BOX
# ============================================================

text_box = scrolledtext.ScrolledText(
    root,
    height=5,
    wrap="word",
    font=(
        "Segoe UI",
        12
    )
)


text_box.pack(
    fill="x",
    padx=20
)


# ============================================================
# BUTTON FRAME
# ============================================================

button_frame = tk.Frame(
    root
)

button_frame.pack(
    fill="x",
    padx=20,
    pady=15
)


# ============================================================
# HELPER: SAVE PAIRS
# ============================================================

def save_pairs():

    with open(
        PAIRS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            pairs,
            file,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# HELPER: LOAD CURRENT IMAGE
# ============================================================

def load_current_image():

    global current_image
    global current_photo


    if not remaining_files:

        return


    if current_index >= len(
        remaining_files
    ):

        return


    current_image = (
        remaining_files[
            current_index
        ]
    )


    image = Image.open(
        current_image
    ).convert(
        "RGB"
    )


    # --------------------------------------------------------
    # Resize while maintaining aspect ratio.
    # --------------------------------------------------------

    width, height = image.size


    scale = min(
        DISPLAY_WIDTH / width,
        DISPLAY_HEIGHT / height,
        1.0
    )


    new_width = max(
        1,
        int(
            width * scale
        )
    )


    new_height = max(
        1,
        int(
            height * scale
        )
    )


    image = image.resize(
        (
            new_width,
            new_height
        ),
        Image.Resampling.LANCZOS
    )


    current_photo = ImageTk.PhotoImage(
        image
    )


    image_label.configure(
        image=current_photo,
        text=""
    )


    relative_source = (
        current_image
        .relative_to(
            BASE_DIR
        )
    )


    source_label.configure(
        text=f"Image: {relative_source}"
    )


    progress_label.configure(
        text=(
            f"Existing pairs: {len(pairs)} / {MAX_PAIRS}    "
            f"Current: {current_index + 1} / "
            f"{len(remaining_files)}"
        )
    )


    text_box.delete(
        "1.0",
        tk.END
    )


    text_box.focus_set()


# ============================================================
# SAVE CURRENT PAIR
# ============================================================

def save_current_pair():

    global current_index


    if current_image is None:

        return


    text = text_box.get(
        "1.0",
        tk.END
    ).strip()


    if not text:

        messagebox.showwarning(
            "Missing transcription",
            "Please type the transcription before saving."
        )

        return


    # --------------------------------------------------------
    # Create pair
    # --------------------------------------------------------

    pair = {

        "id": (
            len(pairs) + 1
        ),

        "image": str(
            current_image.resolve()
        ),

        "page": current_image.parent.parent.name,

        "line": current_image.stem,

        "text": text

    }


    pairs.append(
        pair
    )


    save_pairs()


    print()
    print(
        f"Saved pair {len(pairs)}:"
    )

    print(
        f"  Image: {current_image}"
    )

    print(
        f"  Text: {text}"
    )


    # --------------------------------------------------------
    # Target reached
    # --------------------------------------------------------

    if len(pairs) >= MAX_PAIRS:

        messagebox.showinfo(
            "8D Complete",
            (
                f"Created {len(pairs)} training pairs.\n\n"
                f"Saved to:\n{PAIRS_PATH}"
            )
        )


        root.destroy()

        return


    # --------------------------------------------------------
    # Next image
    # --------------------------------------------------------

    current_index += 1


    if current_index >= len(
        remaining_files
    ):

        messagebox.showinfo(
            "Finished",
            (
                f"No more unpaired lines are available.\n\n"
                f"Created {len(pairs)} pairs."
            )
        )


        root.destroy()

        return


    load_current_image()


# ============================================================
# SKIP CURRENT IMAGE
# ============================================================

def skip_current_pair():

    global current_index


    current_index += 1


    if current_index >= len(
        remaining_files
    ):

        messagebox.showinfo(
            "Finished",
            (
                "No more line images are available."
            )
        )


        root.destroy()

        return


    load_current_image()


# ============================================================
# QUIT
# ============================================================

def quit_application():

    save_pairs()

    root.destroy()


# ============================================================
# SAVE BUTTON
# ============================================================

save_button = tk.Button(
    button_frame,
    text="SAVE PAIR",
    command=save_current_pair,
    font=(
        "Segoe UI",
        11,
        "bold"
    ),
    padx=20,
    pady=8
)


save_button.pack(
    side="left"
)


# ============================================================
# SKIP BUTTON
# ============================================================

skip_button = tk.Button(
    button_frame,
    text="SKIP",
    command=skip_current_pair,
    font=(
        "Segoe UI",
        11
    ),
    padx=20,
    pady=8
)


skip_button.pack(
    side="left",
    padx=10
)


# ============================================================
# QUIT BUTTON
# ============================================================

quit_button = tk.Button(
    button_frame,
    text="SAVE & QUIT",
    command=quit_application,
    font=(
        "Segoe UI",
        11
    ),
    padx=20,
    pady=8
)


quit_button.pack(
    side="right"
)


# ============================================================
# KEYBOARD SHORTCUTS
# ============================================================

root.bind(
    "<Control-Return>",
    lambda event: save_current_pair()
)


root.bind(
    "<Control-s>",
    lambda event: save_current_pair()
)


root.bind(
    "<Escape>",
    lambda event: skip_current_pair()
)


# ============================================================
# CLOSE WINDOW SAFELY
# ============================================================

root.protocol(
    "WM_DELETE_WINDOW",
    quit_application
)


# ============================================================
# START
# ============================================================

load_current_image()


root.mainloop()


# ============================================================
# FINAL TERMINAL OUTPUT
# ============================================================

print()
print("=" * 60)

print(
    "8D TRAINING PAIR BUILDER CLOSED"
)

print("=" * 60)

print()

print(
    f"Total saved pairs: "
    f"{len(pairs)}"
)

print()

print(
    f"Dataset:"
)

print(
    f"  {PAIRS_PATH}"
)

print()

print("=" * 60)