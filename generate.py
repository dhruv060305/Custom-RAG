
from pathlib import Path

import torch

from model.tokenizer import CharacterTokenizer
from model.model import TinyTransformer


CHECKPOINT_PATH = Path("checkpoints/tiny_transformer.pt")
TOKENIZER_PATH = Path("checkpoints/tokenizer.json")

device = "cuda" if torch.cuda.is_available() else "cpu"

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        "Model checkpoint not found. Run python train.py first."
    )

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=True
)

tokenizer = CharacterTokenizer()
tokenizer.load(TOKENIZER_PATH)

model = TinyTransformer(
    vocab_size=checkpoint["vocab_size"],
    n_embd=checkpoint["n_embd"],
    n_heads=checkpoint["n_heads"],
    n_layers=checkpoint["n_layers"],
    block_size=checkpoint["block_size"],
    dropout=checkpoint["dropout"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Custom Transformer loaded!")
print("Device:", device)

while True:
    prompt = input("\nEnter prompt (or 'exit'): ")

    if prompt.lower() == "exit":
        break

    token_ids = tokenizer.encode(prompt)

    if not token_ids:
        token_ids = [0]

    context = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    output = model.generate(
        context,
        max_new_tokens=300,
        temperature=0.8
    )

    generated_text = tokenizer.decode(
        output[0].tolist()
    )

    print("\nGenerated text:\n")
    print(generated_text)
