import os
from pathlib import Path
import numpy as np
from src.ch17 import Tensor, Inferencer
from src.ch18 import CharDataset
from src.ch25 import GPT


class GPTInferencer(Inferencer):

    def generate(self, prompt, steps=256, temperature=1.0, top_k=None, top_p=None):
        tokens = self.dataset.encode(prompt)
        with Tensor.no_grad():
            for _ in range(steps):
                feature = Tensor([tokens[-self.dataset.context_size:]])
                logits = self.model(feature)
                last_logits = logits.data[0, -1]
                if temperature == 0:
                    probs = np.zeros(len(last_logits))
                    probs[np.argmax(last_logits)] = 1.0
                else:
                    last_logits = last_logits / temperature
                    if top_k is not None:
                        k = min(top_k, len(last_logits))
                        threshold = np.partition(last_logits, -k)[-k]
                        last_logits = np.where(last_logits < threshold, -np.inf, last_logits)
                    if top_p is not None:
                        sorted_indices = np.argsort(last_logits)[::-1]
                        sorted_logits = last_logits[sorted_indices]
                        exp = np.exp(sorted_logits - np.max(sorted_logits))
                        cumulative_probs = np.cumsum(exp / np.sum(exp))
                        cutoff = np.searchsorted(cumulative_probs, top_p)
                        last_logits[sorted_indices[cutoff + 1:]] = -np.inf
                    exp = np.exp(last_logits - np.max(last_logits))
                    probs = exp / np.sum(exp)
                token = np.random.choice(len(probs), p=probs)
                tokens.append(token)
        return self.dataset.decode(tokens)

    def load(self, filename):
        if os.path.isfile(filename):
            data = np.load(filename, allow_pickle=False)
            for i, p in enumerate(self.model.parameters):
                p.data = data[f"param_{i}"]
                p.grad = np.zeros_like(p.data)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    BATCH_SIZE = 16
    CONTEXT_SIZE = 256
    EMBEDDING_SIZE = 384
    HEADS = 6
    BLOCKS = 6

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    MODEL_FILE = str(ROOT / "data" / "tinyshakespeare-gpt.npz")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPT(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    inferencer = GPTInferencer(dataset, model)
    inferencer.load(MODEL_FILE)

    print(inferencer.generate("ROMEO:", temperature=0.0))

    print(inferencer.generate("ROMEO:", temperature=0.8))

    print(inferencer.generate("ROMEO:", temperature=1.0, top_k=5))

    print(inferencer.generate("ROMEO:", temperature=1.0, top_p=0.9))

    print(inferencer.generate("ROMEO:", temperature=0.9, top_k=5, top_p=0.9))
