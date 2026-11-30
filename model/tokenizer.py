
import json
from pathlib import Path


class CharacterTokenizer:
    """A simple tokenizer built from characters in the training text."""

    def __init__(self):
        self.chars = []
        self.stoi = {}
        self.itos = {}

    def train(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text: str):
        # Ignore characters that were not present during tokenizer training.
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, token_ids):
        return "".join(self.itos[int(i)] for i in token_ids)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chars, f, ensure_ascii=False, indent=2)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.chars = json.load(f)

        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
