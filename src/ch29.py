import os
import time
from pathlib import Path
import numpy as np
from src.ch17 import Tensor, Composite, Inferencer
from src.ch18 import CharDataset
from src.ch19 import GPTEmbedding
from src.ch25 import GPTAttention, GPTFeedForward, GPTOutput


class GPTEmbeddingWithCache(GPTEmbedding):

    def forward(self, x: Tensor, offset=0):
        token = self.embedding(x)
        position = self.positional_embedding(Tensor(range(offset, offset + x.shape[1])))
        return token + position


class GPTAttentionWithCache(GPTAttention):

    def forward(self, x: Tensor, use_cache=False, cache=None):
        head_embedding_size = self.embedding_size // self.heads
        multi_head_shape = (-1, x.shape[1], self.heads, head_embedding_size)
        shape = (-1, x.shape[1], self.embedding_size)
        norm = self.normalize(x)
        query = self.query(norm).reshape(multi_head_shape).transpose((0, 2, 1, 3))
        key = self.key(norm).reshape(multi_head_shape).transpose((0, 2, 3, 1))
        value = self.value(norm).reshape(multi_head_shape).transpose((0, 2, 1, 3))
        if use_cache and cache is not None:
            key = Tensor(np.concatenate([cache[0].data, key.data], axis=3))
            value = Tensor(np.concatenate([cache[1].data, value.data], axis=2))
        new_cache = (key, value) if use_cache else None
        scale = Tensor(np.array(1.0 / np.sqrt(head_embedding_size)))
        scores = query @ key * scale
        if cache is None:
            scores = self.mask(scores)
        weights = self.softmax(scores)
        return x + self.output((weights @ value).transpose((0, 2, 1, 3)).reshape(shape)), new_cache


class GPTTransformerWithCache(Composite):

    def __init__(self, embedding_size, heads):
        self.attention = GPTAttentionWithCache(embedding_size, heads)
        self.feed_forward = GPTFeedForward(embedding_size)
        super().__init__([self.attention,
                          self.feed_forward])

    def forward(self, x: Tensor, use_cache=False, cache=None):
        x, new_cache = self.attention(x, use_cache, cache)
        return self.feed_forward(x), new_cache


class GPTWithCache(Composite):

    def __init__(self, vocab_size, context_size, embedding_size, heads, blocks):
        self.embedding = GPTEmbeddingWithCache(vocab_size, context_size, embedding_size)
        self.transformers = [GPTTransformerWithCache(embedding_size, heads) for _ in range(blocks)]
        self.output = GPTOutput(embedding_size, vocab_size)
        super().__init__([self.embedding] + self.transformers + [self.output])

    def forward(self, x: Tensor, use_cache=False, caches=None, offset=0):
        x = self.embedding(x, offset)
        new_caches = []
        for i, layer in enumerate(self.transformers):
            cache = caches[i] if caches is not None else None
            x, new_cache = layer(x, use_cache, cache)
            new_caches.append(new_cache)
        return self.output(x), new_caches


class GPTInferencer(Inferencer):

    def generate(self, prompt, steps=256, temperature=1.0, top_k=None, top_p=None, stop_sequences=None,
                 use_cache=True):
        tokens = self.dataset.encode(prompt)
        prompt_len = len(tokens)
        stops = [self.dataset.encode(s) for s in (stop_sequences or [])]
        caches = None
        with Tensor.no_grad():
            for _ in range(steps):
                if use_cache and caches is not None and len(tokens) <= self.dataset.context_size:
                    feature = Tensor([tokens[-1:]])
                    offset = len(tokens) - 1
                else:
                    feature = Tensor([tokens[-self.dataset.context_size:]])
                    offset = 0
                    caches = None
                logits, caches = self.model(feature, use_cache, caches, offset)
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
                generated = tokens[prompt_len:]
                hit = next((s for s in stops if self._ends_with(generated, s)), None)
                if hit is not None:
                    break
        return self.dataset.decode(tokens)

    @staticmethod
    def _ends_with(tokens, sequence):
        return len(tokens) >= len(sequence) and tokens[-len(sequence):] == sequence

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
    model = GPTWithCache(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    inferencer = GPTInferencer(dataset, model)
    inferencer.load(MODEL_FILE)

    np.random.seed(42)
    start = time.time()
    print(inferencer.generate("ROMEO:", use_cache=False))
    print(f"\n{time.time() - start:.8f} seconds")

    np.random.seed(42)
    start = time.time()
    print(inferencer.generate("ROMEO:", use_cache=True))
    print(f"\n{time.time() - start:.8f} seconds")
