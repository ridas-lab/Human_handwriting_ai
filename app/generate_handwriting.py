import json
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parents[1]
)


MODEL_PATH = (
    BASE_DIR
    / "models"
    / "handwriting_baseline.pt"
)


VOCAB_PATH = (
    BASE_DIR
    / "models"
    / "vocabulary.json"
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
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# MODEL SETTINGS
# ============================================================

TARGET_HEIGHT = 128

TARGET_WIDTH = 1024

MAX_TEXT_LENGTH = 120

EMBEDDING_SIZE = 64

HIDDEN_SIZE = 128

LATENT_SIZE = 256


# ============================================================
# CHECK FILES
# ============================================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n"
        f"{MODEL_PATH}"
    )


if not VOCAB_PATH.exists():

    raise FileNotFoundError(
        f"Vocabulary not found:\n"
        f"{VOCAB_PATH}"
    )


# ============================================================
# LOAD VOCABULARY
# ============================================================

with open(
    VOCAB_PATH,
    "r",
    encoding="utf-8"
) as file:

    vocab_data = json.load(
        file
    )


char_to_id = {
    key: int(value)
    for key, value
    in vocab_data["char_to_id"].items()
}


id_to_char = {
    int(key): value
    for key, value
    in vocab_data["id_to_char"].items()
}


PAD_ID = int(
    vocab_data["pad_id"]
)


UNK_ID = int(
    vocab_data["unk_id"]
)


VOCAB_SIZE = len(
    char_to_id
)


# ============================================================
# TEXT ENCODING
# ============================================================

def encode_text(
    text
):

    text = str(
        text
    ).strip()


    if not text:

        raise ValueError(
            "Text cannot be empty."
        )


    text = text[
        :MAX_TEXT_LENGTH
    ]


    ids = [

        char_to_id.get(
            character,
            UNK_ID
        )

        for character in text

    ]


    length = len(
        ids
    )


    if len(ids) < MAX_TEXT_LENGTH:

        ids.extend(
            [
                PAD_ID
            ]
            *
            (
                MAX_TEXT_LENGTH
                -
                len(ids)
            )
        )


    else:

        ids = ids[
            :MAX_TEXT_LENGTH
        ]

        length = MAX_TEXT_LENGTH


    tensor = torch.tensor(
        ids,
        dtype=torch.long
    )


    return tensor, length


# ============================================================
# MODEL
# ============================================================

class HandwritingBaseline(
    nn.Module
):

    def __init__(
        self,
        vocab_size
    ):

        super().__init__()


        # ----------------------------------------------------
        # Character embedding
        # ----------------------------------------------------

        self.embedding = nn.Embedding(
            vocab_size,
            EMBEDDING_SIZE,
            padding_idx=PAD_ID
        )


        # ----------------------------------------------------
        # Bidirectional GRU
        # ----------------------------------------------------

        self.encoder = nn.GRU(
            input_size=EMBEDDING_SIZE,
            hidden_size=HIDDEN_SIZE,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.10
        )


        encoder_output_size = (
            HIDDEN_SIZE * 2
        )


        # ----------------------------------------------------
        # Latent representation
        # ----------------------------------------------------

        self.latent = nn.Sequential(

            nn.Linear(
                encoder_output_size,
                LATENT_SIZE
            ),

            nn.ReLU(),

            nn.Linear(
                LATENT_SIZE,
                32 * 4 * 8
            ),

            nn.ReLU()

        )


        # ----------------------------------------------------
        # CNN decoder
        # ----------------------------------------------------

        self.decoder = nn.Sequential(

            # 4 x 8
            # ↓
            # 8 x 16

            nn.ConvTranspose2d(
                32,
                128,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(
                128
            ),

            nn.ReLU(),


            # 8 x 16
            # ↓
            # 16 x 32

            nn.ConvTranspose2d(
                128,
                64,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(
                64
            ),

            nn.ReLU(),


            # 16 x 32
            # ↓
            # 32 x 64

            nn.ConvTranspose2d(
                64,
                32,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(
                32
            ),

            nn.ReLU(),


            # 32 x 64
            # ↓
            # 64 x 128

            nn.ConvTranspose2d(
                32,
                16,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(
                16
            ),

            nn.ReLU(),


            # 64 x 128
            # ↓
            # 128 x 256

            nn.ConvTranspose2d(
                16,
                8,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(
                8
            ),

            nn.ReLU(),


            # 128 x 256
            # ↓
            # 256 x 512

            nn.ConvTranspose2d(
                8,
                4,
                4,
                2,
                1
            ),

            nn.BatchNorm2d(
                4
            ),

            nn.ReLU(),


            # 256 x 512
            # ↓
            # 512 x 1024

            nn.ConvTranspose2d(
                4,
                2,
                4,
                2,
                1
            ),

            nn.ReLU(),


            # Final image

            nn.Conv2d(
                2,
                1,
                3,
                padding=1
            ),

            nn.Sigmoid()

        )


    def forward(
        self,
        text,
        lengths
    ):

        embedded = self.embedding(
            text
        )


        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )


        packed_output, hidden = (
            self.encoder(
                packed
            )
        )


        forward_hidden = hidden[
            -2
        ]


        backward_hidden = hidden[
            -1
        ]


        representation = torch.cat(
            [
                forward_hidden,
                backward_hidden
            ],
            dim=1
        )


        latent = self.latent(
            representation
        )


        seed = latent.view(
            -1,
            32,
            4,
            8
        )


        output = self.decoder(
            seed
        )


        output = F.interpolate(
            output,
            size=(
                TARGET_HEIGHT,
                TARGET_WIDTH
            ),
            mode="bilinear",
            align_corners=False
        )


        return output


# ============================================================
# LOAD MODEL
# ============================================================

print()
print("=" * 65)
print("8G - HANDWRITING INFERENCE")
print("=" * 65)
print()


print(
    f"Device: {DEVICE}"
)


if torch.cuda.is_available():

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )


print()


checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)


model = HandwritingBaseline(
    VOCAB_SIZE
)


model.load_state_dict(
    checkpoint["model_state_dict"]
)


model = model.to(
    DEVICE
)


model.eval()


print(
    f"Model trained at epoch: "
    f"{checkpoint.get('epoch', 'unknown')}"
)


print(
    f"Validation loss: "
    f"{checkpoint.get('val_loss', 'unknown')}"
)


print()


# ============================================================
# GENERATE IMAGE
# ============================================================

def generate_handwriting(
    text
):

    text_tensor, text_length = (
        encode_text(
            text
        )
    )


    text_tensor = (
        text_tensor
        .unsqueeze(0)
        .to(DEVICE)
    )


    lengths = torch.tensor(
        [text_length],
        dtype=torch.long,
        device=DEVICE
    )


    with torch.no_grad():

        prediction = model(
            text_tensor,
            lengths
        )


    # --------------------------------------------------------
    # [1, 1, 128, 1024]
    # ↓
    # [128, 1024]
    # --------------------------------------------------------

    prediction = (
        prediction[
            0,
            0
        ]
        .cpu()
        .numpy()
    )


    # --------------------------------------------------------
    # Model representation:
    #
    # 0 = white
    # 1 = ink
    #
    # Convert to grayscale:
    #
    # ink = black
    # white = white
    # --------------------------------------------------------

    output = (
        1.0
        -
        prediction
    )


    output = np.clip(
        output,
        0.0,
        1.0
    )


    output = np.uint8(
        output
        *
        255.0
    )


    return output


# ============================================================
# REMOVE EXCESS WHITE SPACE
# ============================================================

def crop_generated_image(
    image
):

    # --------------------------------------------------------
    # Find pixels that are darker than near-white.
    # --------------------------------------------------------

    mask = (
        image
        <
        245
    )


    ys, xs = np.where(
        mask
    )


    if len(xs) == 0:

        return image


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


    padding_x = 20

    padding_y = 12


    x1 = max(
        0,
        x1 - padding_x
    )


    y1 = max(
        0,
        y1 - padding_y
    )


    x2 = min(
        image.shape[1],
        x2 + padding_x
    )


    y2 = min(
        image.shape[0],
        y2 + padding_y
    )


    return image[
        y1:y2 + 1,
        x1:x2 + 1
    ]


# ============================================================
# SAVE IMAGE
# ============================================================

def save_generated_image(
    image,
    number
):

    cropped = crop_generated_image(
        image
    )


    output_path = (
        OUTPUT_DIR
        /
        f"8g_generated_{number:02d}.png"
    )


    Image.fromarray(
        cropped,
        mode="L"
    ).save(
        output_path
    )


    return output_path


# ============================================================
# INPUT LOOP
# ============================================================

print(
    "Enter a NEW sentence to generate."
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


    # --------------------------------------------------------
    # Check unknown characters.
    # --------------------------------------------------------

    unknown_characters = sorted({

        character

        for character in text

        if (
            character
            not in
            char_to_id
        )

    })


    if unknown_characters:

        print()

        print(
            "WARNING: These characters are not in "
            "the training vocabulary:"
        )

        print(
            " ",
            repr(
                unknown_characters
            )
        )

        print(
            "They will be replaced by <UNK>."
        )

        print()


    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    print(
        "Generating..."
    )


    image = generate_handwriting(
        text
    )


    output_path = save_generated_image(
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
        f"Output: {output_path}"
    )

    print()


    generation_number += 1


# ============================================================
# FINISH
# ============================================================

print()
print("=" * 65)
print("8G INFERENCE FINISHED")
print("=" * 65)
print()