
from pathlib import Path

import torch

from model.tokenizer import CharacterTokenizer
from model.model import TinyTransformer


# -----------------------------
# Configuration
# -----------------------------

DATA_PATH = Path("data/train.txt")
CHECKPOINT_DIR = Path("checkpoints")

BLOCK_SIZE = 128
BATCH_SIZE = 32
MAX_ITERS = 3000
LEARNING_RATE = 3e-4

N_EMBD = 128
N_HEADS = 4
N_LAYERS = 4
DROPOUT = 0.1

EVAL_INTERVAL = 300

torch.manual_seed(1337)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# -----------------------------
# Load training data
# -----------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Training file not found: {DATA_PATH}"
    )

text = DATA_PATH.read_text(encoding="utf-8")

if len(text) < BLOCK_SIZE + 2:
    raise ValueError(
        f"Training text is too short. Add at least "
        f"{BLOCK_SIZE + 2} characters to {DATA_PATH}"
    )

print("Training characters:", len(text))


# -----------------------------
# Train tokenizer
# -----------------------------

tokenizer = CharacterTokenizer()
tokenizer.train(text)

print("Tokenizer vocabulary size:", tokenizer.vocab_size)

encoded = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

# Split into training and validation sets
split_index = int(0.9 * len(encoded))

train_data = encoded[:split_index]
val_data = encoded[split_index:]

if len(train_data) <= BLOCK_SIZE:
    raise ValueError("Training data is too small for BLOCK_SIZE.")


def get_batch(split):
    data = train_data if split == "train" else val_data

    if len(data) <= BLOCK_SIZE:
        data = train_data

    ix = torch.randint(
        len(data) - BLOCK_SIZE,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        data[i:i + BLOCK_SIZE]
        for i in ix
    ])

    y = torch.stack([
        data[i + 1:i + BLOCK_SIZE + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)


# -----------------------------
# Create model
# -----------------------------

model = TinyTransformer(
    vocab_size=tokenizer.vocab_size,
    n_embd=N_EMBD,
    n_heads=N_HEADS,
    n_layers=N_LAYERS,
    block_size=BLOCK_SIZE,
    dropout=DROPOUT
).to(device)

print(
    "Model parameters:",
    sum(p.numel() for p in model.parameters())
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# Estimate loss
# -----------------------------

@torch.no_grad()
def estimate_loss():
    model.eval()

    results = {}

    for split in ["train", "val"]:
        losses = []

        for _ in range(10):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()
    return results


# -----------------------------
# Training loop
# -----------------------------

model.train()

for step in range(MAX_ITERS):

    if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:
        losses = estimate_loss()

        print(
            f"Step {step:4d} | "
            f"Train loss: {losses['train']:.4f} | "
            f"Val loss: {losses['val']:.4f}"
        )

    x, y = get_batch("train")

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()


# -----------------------------
# Save model
# -----------------------------

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer.save(CHECKPOINT_DIR / "tokenizer.json")

checkpoint = {
    "model_state_dict": model.state_dict(),
    "vocab_size": tokenizer.vocab_size,
    "block_size": BLOCK_SIZE,
    "n_embd": N_EMBD,
    "n_heads": N_HEADS,
    "n_layers": N_LAYERS,
    "dropout": DROPOUT
}

torch.save(
    checkpoint,
    CHECKPOINT_DIR / "tiny_transformer.pt"
)

print("Training complete!")
print("Saved model to checkpoints/tiny_transformer.pt")
