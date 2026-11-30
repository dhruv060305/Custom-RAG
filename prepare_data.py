
from pathlib import Path
import random

CORPUS_DIR = Path("data/corpus")
OUTPUT_FILE = Path("data/train.txt")

CORPUS_DIR.mkdir(parents=True, exist_ok=True)

text_parts = []

for file_path in CORPUS_DIR.rglob("*.txt"):
    text = file_path.read_text(encoding="utf-8").strip()

    if text:
        text_parts.append(text)
        print(f"Loaded: {file_path} ({len(text):,} characters)")

if not text_parts:
    raise ValueError(
        "No .txt files found in data/corpus. "
        "Add some training text first."
    )

# Shuffle document order so the model does not always
# see the same document sequence.
random.Random(42).shuffle(text_parts)

combined_text = "\n\n".join(text_parts)

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE.write_text(combined_text, encoding="utf-8")

print("\nDataset prepared!")
print(f"Documents: {len(text_parts)}")
print(f"Total characters: {len(combined_text):,}")
print(f"Saved to: {OUTPUT_FILE}")
