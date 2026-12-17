import re


class Tokenizer:
    PAD, UNK = "<PAD>", "<UNK>"

    def __init__(self, corpus):
        words = sorted({w for text in corpus for w in self.tokenize(text)})
        self.itos = [self.PAD, self.UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.pad_id = self.stoi[self.PAD]
        self.unk_id = self.stoi[self.UNK]

    @staticmethod
    def tokenize(text):
        # Lowercase, then split into words and punctuation marks
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def encode(self, text):
        return [self.stoi.get(w, self.unk_id) for w in self.tokenize(text)]

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids if i != self.pad_id)

    def __len__(self):
        return len(self.itos)
