import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = (
    Path(__file__)
    .resolve()
    .parents[1]
)


TRAIN_JSON = (
    BASE_DIR
    / "data"
    / "processed"
    / "training_ready"
    / "train.json"
)


VAL_JSON = (
    BASE_DIR
    / "data"
    / "processed"
    / "training_ready"
    / "val.json"
)


MODEL_DIR = (
    BASE_DIR
    / "models"
)


OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
)


MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


BEST_MODEL_PATH = (
    MODEL_DIR
    / "handwriting_baseline.pt"
)


VOCAB_PATH = (
    MODEL_DIR
    / "vocabulary.json"
)


# ============================================================
# SETTINGS
# ============================================================

SEED = 42

BATCH_SIZE = 4

EPOCHS = 100

LEARNING_RATE = 1e-3

WEIGHT_DECAY = 1e-4


TARGET_HEIGHT = 128

TARGET_WIDTH = 1024


MAX_TEXT_LENGTH = 120


EMBEDDING_SIZE = 64

HIDDEN_SIZE = 128

LATENT_SIZE = 256


# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(
    SEED
)

np.random.seed(
    SEED
)

torch.manual_seed(
    SEED
)


if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        SEED
    )


# ============================================================
# INFORMATION
# ============================================================

print()
print("=" * 70)
print("8F - HANDWRITING NEURAL MODEL")
print("=" * 70)
print()

print(
    f"Device: {DEVICE}"
)


if torch.cuda.is_available():

    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

else:

    print(
        "GPU not available. Using CPU."
    )


print()


# ============================================================
# CHECK DATA FILES
# ============================================================

if not TRAIN_JSON.exists():

    raise FileNotFoundError(
        f"Training dataset not found:\n"
        f"{TRAIN_JSON}"
    )


if not VAL_JSON.exists():

    raise FileNotFoundError(
        f"Validation dataset not found:\n"
        f"{VAL_JSON}"
    )


# ============================================================
# LOAD DATA
# ============================================================

with open(
    TRAIN_JSON,
    "r",
    encoding="utf-8"
) as file:

    train_records = json.load(
        file
    )


with open(
    VAL_JSON,
    "r",
    encoding="utf-8"
) as file:

    val_records = json.load(
        file
    )


if not train_records:

    raise RuntimeError(
        "Training dataset is empty."
    )


if not val_records:

    raise RuntimeError(
        "Validation dataset is empty."
    )


print(
    f"Training examples: "
    f"{len(train_records)}"
)

print(
    f"Validation examples: "
    f"{len(val_records)}"
)

print()


# ============================================================
# BUILD CHARACTER VOCABULARY
# ============================================================

SPECIAL_CHARS = [
    "<PAD>",
    "<UNK>"
]


characters = set()


for record in (
    train_records
    +
    val_records
):

    text = str(
        record["text"]
    )


    for character in text:

        characters.add(
            character
        )


vocabulary = (
    SPECIAL_CHARS
    +
    sorted(
        characters
    )
)


char_to_id = {

    character: index

    for index, character in enumerate(
        vocabulary
    )

}


id_to_char = {

    index: character

    for character, index
    in char_to_id.items()

}


PAD_ID = char_to_id[
    "<PAD>"
]


UNK_ID = char_to_id[
    "<UNK>"
]


VOCAB_SIZE = len(
    vocabulary
)


print(
    f"Vocabulary size: "
    f"{VOCAB_SIZE}"
)

print()


# ============================================================
# SAVE VOCABULARY
# ============================================================

with open(
    VOCAB_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(

        {
            "vocabulary": vocabulary,

            "char_to_id": char_to_id,

            "id_to_char": {
                str(k): v
                for k, v in id_to_char.items()
            },

            "pad_id": PAD_ID,

            "unk_id": UNK_ID

        },

        file,

        indent=4,

        ensure_ascii=False

    )


# ============================================================
# ENCODE TEXT
# ============================================================

def encode_text(
    text
):

    text = str(
        text
    )[:MAX_TEXT_LENGTH]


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
# LOAD IMAGE
# ============================================================

def load_training_image(
    image_path
):

    image = Image.open(
        image_path
    ).convert(
        "L"
    )


    # --------------------------------------------------------
    # Convert explicitly to float32.
    # --------------------------------------------------------

    image = np.asarray(
        image,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # CRITICAL:
    #
    # PNG is 0-255.
    #
    # Convert to 0-1 explicitly.
    # --------------------------------------------------------

    image = (
        image
        /
        255.0
    )


    # --------------------------------------------------------
    # Safety check.
    # --------------------------------------------------------

    image_min = float(
        image.min()
    )

    image_max = float(
        image.max()
    )


    if (
        image_min < 0.0
        or
        image_max > 1.0
    ):

        raise ValueError(
            "Image normalization failed.\n"
            f"Path: {image_path}\n"
            f"Min: {image_min}\n"
            f"Max: {image_max}"
        )


    # --------------------------------------------------------
    # PIL for resizing.
    # --------------------------------------------------------

    image_uint8 = np.uint8(
        np.clip(
            image * 255.0,
            0,
            255
        )
    )


    pil = Image.fromarray(
        image_uint8,
        mode="L"
    )


    original_width, original_height = (
        pil.size
    )


    if original_height <= 0:

        raise ValueError(
            f"Invalid image height:\n"
            f"{image_path}"
        )


    # --------------------------------------------------------
    # Normalize height to 128 px.
    # --------------------------------------------------------

    scale = (
        TARGET_HEIGHT
        /
        original_height
    )


    new_width = max(
        1,
        int(
            original_width
            *
            scale
        )
    )


    pil = pil.resize(
        (
            new_width,
            TARGET_HEIGHT
        ),
        Image.Resampling.LANCZOS
    )


    # --------------------------------------------------------
    # Back to float32 0-1.
    # --------------------------------------------------------

    image = np.asarray(
        pil,
        dtype=np.float32
    )


    image = (
        image
        /
        255.0
    )


    # --------------------------------------------------------
    # Crop if excessively long.
    # --------------------------------------------------------

    if image.shape[1] > TARGET_WIDTH:

        image = image[
            :,
            :TARGET_WIDTH
        ]


    # --------------------------------------------------------
    # Pad with WHITE.
    #
    # White = 0 in our ink representation below.
    # --------------------------------------------------------

    if image.shape[1] < TARGET_WIDTH:

        padded = np.ones(
            (
                TARGET_HEIGHT,
                TARGET_WIDTH
            ),
            dtype=np.float32
        )


        padded[
            :,
            :image.shape[1]
        ] = image


        image = padded


    # --------------------------------------------------------
    # Convert:
    #
    # White background → 0
    # Dark ink       → 1
    #
    # This makes the target directly represent ink.
    # --------------------------------------------------------

    ink = (
        1.0
        -
        image
    )


    ink = np.clip(
        ink,
        0.0,
        1.0
    )


    # --------------------------------------------------------
    # Final safety check.
    # --------------------------------------------------------

    if (
        float(ink.min()) < 0.0
        or
        float(ink.max()) > 1.0
    ):

        raise ValueError(
            "Final image tensor is outside 0-1."
        )


    tensor = torch.from_numpy(
        ink
    ).float()


    tensor = tensor.unsqueeze(
        0
    )


    return tensor


# ============================================================
# DATASET
# ============================================================

class HandwritingDataset(
    Dataset
):

    def __init__(
        self,
        records
    ):

        self.records = records


    def __len__(
        self
    ):

        return len(
            self.records
        )


    def __getitem__(
        self,
        index
    ):

        record = self.records[
            index
        ]


        image_path = Path(
            record["image"]
        )


        if not image_path.is_absolute():

            image_path = (
                BASE_DIR
                /
                image_path
            )


        if not image_path.exists():

            raise FileNotFoundError(
                f"Image not found:\n"
                f"{image_path}"
            )


        text_tensor, text_length = (
            encode_text(
                record["text"]
            )
        )


        image_tensor = (
            load_training_image(
                image_path
            )
        )


        return (
            text_tensor,
            torch.tensor(
                text_length,
                dtype=torch.long
            ),
            image_tensor
        )


# ============================================================
# DATA LOADERS
# ============================================================

train_dataset = (
    HandwritingDataset(
        train_records
    )
)


val_dataset = (
    HandwritingDataset(
        val_records
    )
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)


val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ============================================================
# TARGET SANITY CHECK
# ============================================================

print(
    "Running target sanity check..."
)


check_text, check_length, check_image = (
    train_dataset[0]
)


check_min = float(
    check_image.min()
)


check_max = float(
    check_image.max()
)


check_mean = float(
    check_image.mean()
)


print(
    f"Target min:  {check_min:.6f}"
)

print(
    f"Target max:  {check_max:.6f}"
)

print(
    f"Target mean: {check_mean:.6f}"
)

print()


if (
    check_min < 0.0
    or
    check_max > 1.0
):

    raise RuntimeError(
        "STOP: target image is not normalized to 0-1."
    )


print(
    "Target sanity check PASSED."
)

print()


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
        # Text representation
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
        # Decoder
        # ----------------------------------------------------

        self.decoder = nn.Sequential(

            # 4x8 → 8x16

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


            # 8x16 → 16x32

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


            # 16x32 → 32x64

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


            # 32x64 → 64x128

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


            # 64x128 → 128x256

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


            # 128x256 → 256x512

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


            # 256x512 → 512x1024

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

        # ----------------------------------------------------
        # Embedding
        # ----------------------------------------------------

        embedded = self.embedding(
            text
        )


        # ----------------------------------------------------
        # Packed sequence
        #
        # Prevent padded characters from influencing the
        # representation.
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Last forward + backward states.
        # ----------------------------------------------------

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


        # ----------------------------------------------------
        # Latent
        # ----------------------------------------------------

        latent = self.latent(
            representation
        )


        # ----------------------------------------------------
        # Reshape
        # ----------------------------------------------------

        seed = latent.view(
            -1,
            32,
            4,
            8
        )


        # ----------------------------------------------------
        # Decode
        # ----------------------------------------------------

        output = self.decoder(
            seed
        )


        # ----------------------------------------------------
        # Guarantee target dimensions.
        # ----------------------------------------------------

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
# CREATE MODEL
# ============================================================

model = (
    HandwritingBaseline(
        VOCAB_SIZE
    )
    .to(
        DEVICE
    )
)


parameter_count = sum(
    p.numel()
    for p in model.parameters()
)


print(
    f"Model parameters: "
    f"{parameter_count:,}"
)

print()


# ============================================================
# LOSS
# ============================================================

def handwriting_loss(
    prediction,
    target
):

    # --------------------------------------------------------
    # Standard pixel reconstruction.
    # --------------------------------------------------------

    mse = F.mse_loss(
        prediction,
        target
    )


    # --------------------------------------------------------
    # Give additional weight to actual ink.
    #
    # White background target ~ 0
    # Ink target            ~ 1
    # --------------------------------------------------------

    weight = (
        1.0
        +
        4.0
        *
        target
    )


    weighted_mse = torch.mean(
        weight
        *
        (
            prediction
            -
            target
        )
        ** 2
    )


    return (
        0.5 * mse
        +
        0.5 * weighted_mse
    )


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# SCHEDULER
# ============================================================

scheduler = (
    torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=8
    )
)


# ============================================================
# VALIDATION
# ============================================================

def evaluate():

    model.eval()


    losses = []


    with torch.no_grad():

        for (
            text,
            lengths,
            target
        ) in val_loader:

            text = text.to(
                DEVICE
            )


            lengths = lengths.to(
                DEVICE
            )


            target = target.to(
                DEVICE
            )


            prediction = model(
                text,
                lengths
            )


            loss = handwriting_loss(
                prediction,
                target
            )


            losses.append(
                loss.item()
            )


    if not losses:

        return float(
            "inf"
        )


    return float(
        np.mean(
            losses
        )
    )


# ============================================================
# PREVIEW SAVER
# ============================================================

def save_preview(
    epoch
):

    model.eval()


    record = val_records[0]


    image_path = Path(
        record["image"]
    )


    if not image_path.is_absolute():

        image_path = (
            BASE_DIR
            /
            image_path
        )


    text_tensor, text_length = (
        encode_text(
            record["text"]
        )
    )


    text_tensor = (
        text_tensor
        .unsqueeze(0)
        .to(DEVICE)
    )


    lengths = torch.tensor(
        [
            text_length
        ],
        dtype=torch.long,
        device=DEVICE
    )


    with torch.no_grad():

        prediction = model(
            text_tensor,
            lengths
        )


    prediction = (
        prediction[0, 0]
        .cpu()
        .numpy()
    )


    # --------------------------------------------------------
    # Ink 0-1 → grayscale
    #
    # Ink 1 = black
    # Ink 0 = white
    # --------------------------------------------------------

    output_image = (
        1.0
        -
        prediction
    )


    output_image = np.clip(
        output_image,
        0.0,
        1.0
    )


    output_array = np.uint8(
        output_image
        *
        255
    )


    output_path = (
        OUTPUT_DIR
        /
        f"8f_preview_epoch_{epoch:03d}.png"
    )


    Image.fromarray(
        output_array,
        mode="L"
    ).save(
        output_path
    )


    return output_path


# ============================================================
# TRAIN
# ============================================================

best_val_loss = float(
    "inf"
)


print(
    "Starting training..."
)

print()


for epoch in range(
    1,
    EPOCHS + 1
):

    model.train()


    epoch_losses = []


    progress = tqdm(
        train_loader,
        desc=(
            f"Epoch "
            f"{epoch:03d}/"
            f"{EPOCHS:03d}"
        )
    )


    for (
        text,
        lengths,
        target
    ) in progress:

        text = text.to(
            DEVICE
        )


        lengths = lengths.to(
            DEVICE
        )


        target = target.to(
            DEVICE
        )


        # ----------------------------------------------------
        # SANITY CHECK DURING TRAINING
        # ----------------------------------------------------

        if (
            float(target.min()) < 0.0
            or
            float(target.max()) > 1.0
        ):

            raise RuntimeError(
                "Target tensor left the 0-1 range."
            )


        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        prediction = model(
            text,
            lengths
        )


        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        loss = handwriting_loss(
            prediction,
            target
        )


        # ----------------------------------------------------
        # Backprop
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )


        loss.backward()


        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )


        optimizer.step()


        epoch_losses.append(
            loss.item()
        )


        progress.set_postfix(
            loss=f"{loss.item():.5f}"
        )


    train_loss = float(
        np.mean(
            epoch_losses
        )
    )


    val_loss = evaluate()


    scheduler.step(
        val_loss
    )


    current_lr = (
        optimizer
        .param_groups[0]["lr"]
    )


    print()

    print(
        f"Epoch {epoch:03d}: "
        f"train={train_loss:.6f} "
        f"val={val_loss:.6f} "
        f"lr={current_lr:.7f}"
    )


    # --------------------------------------------------------
    # Save best
    # --------------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = (
            val_loss
        )


        checkpoint = {

            "model_state_dict":
                model.state_dict(),

            "vocab_size":
                VOCAB_SIZE,

            "target_height":
                TARGET_HEIGHT,

            "target_width":
                TARGET_WIDTH,

            "max_text_length":
                MAX_TEXT_LENGTH,

            "embedding_size":
                EMBEDDING_SIZE,

            "hidden_size":
                HIDDEN_SIZE,

            "latent_size":
                LATENT_SIZE,

            "pad_id":
                PAD_ID,

            "unk_id":
                UNK_ID,

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_loss":
                val_loss

        }


        torch.save(
            checkpoint,
            BEST_MODEL_PATH
        )


        print(
            "  Best model saved."
        )


    # --------------------------------------------------------
    # Periodic preview
    # --------------------------------------------------------

    if (
        epoch == 1
        or
        epoch % 10 == 0
    ):

        preview_path = save_preview(
            epoch
        )


        print(
            f"  Preview: "
            f"{preview_path}"
        )


    print()


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 70)
print("8F TRAINING COMPLETE")
print("=" * 70)

print()

print(
    f"Best validation loss: "
    f"{best_val_loss:.6f}"
)

print()

print(
    f"Model:"
)

print(
    f"  {BEST_MODEL_PATH}"
)

print()

print(
    f"Vocabulary:"
)

print(
    f"  {VOCAB_PATH}"
)

print()

print(
    "Preview images:"
)

print(
    f"  {OUTPUT_DIR}"
)

print()

print("=" * 70)