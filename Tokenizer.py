import re
import torch

class CustomTokenizer:
    def __init__(self, text):
        self.pattern = r"\w+|\s|[^\w\s]"
        tokens = re.findall(self.pattern, text)

        self.vocab = sorted(set(tokens))
        self.vocab_size = len(self.vocab)

        self.vocab_to_index = {v: i for i, v in enumerate(self.vocab)}
        self.index_to_vocab = {i: v for i, v in enumerate(self.vocab)}

    def encode(self, text: str) -> list[int]:
        tokens = re.findall(self.pattern, text)
        return [self.vocab_to_index[v] for v in tokens]

    def decode(self, ids: list[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        return "".join(self.index_to_vocab[i] for i in ids)


"""with open("data.txt", encoding="utf-8") as file:
    data = file.read()
tokenizer = CustomTokenizer(data)
print(len(tokenizer.encode(data)))"""