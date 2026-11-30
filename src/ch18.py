from pathlib import Path
import numpy as np
from src.ch17 import (
    Tensor, Layer, Linear, Composite, Embedding, Loss, AdamWOptimizer,
    WarmupCosineScheduler, Dataset, Trainer, Inferencer
)


class CharDataset(Dataset):

    def __init__(self, filename, batch_size=1, context_size=64, stride=None, split=0.9):
        self.filename = filename
        self.context_size = context_size
        self.stride = stride if stride is not None else context_size // 2
        self.split = split
        super().__init__(batch_size)

    def load(self):
        with open(self.filename, encoding="utf-8") as f:
            text = f.read()
        self.vocab = sorted(set(text))
        self.vocab_size = len(self.vocab)
        self.stoi = {ch: i for i, ch in enumerate(self.vocab)}
        self.itos = {i: ch for i, ch in enumerate(self.vocab)}
        self.tokens = self.encode(text)
        split = int(len(self.tokens) * self.split)
        self.train_data = self._pack(self.tokens[:split])
        self.test_data = self._pack(self.tokens[split:])

    def _pack(self, tokens):
        x, y = [], []
        for i in range(0, len(tokens) - self.context_size - 1, self.stride):
            x.append(tokens[i: i + self.context_size])
            y.append(tokens[i + 1: i + self.context_size + 1])
        return x, y

    def encode(self, symbols):
        return [self.stoi[s] for s in symbols]

    def decode(self, tokens):
        return "".join(self.itos[t] for t in tokens)


class GELU(Layer):

    def __init__(self):
        self.c = np.sqrt(2.0 / np.pi)

    def forward(self, x: Tensor):
        tanh = np.tanh(self.c * (x.data + 0.044715 * x.data ** 3))
        a = Tensor(0.5 * x.data * (1.0 + tanh))

        def gradient_fn():
            grad = 0.5 * (1.0 + tanh) + 0.5 * x.data * (1.0 - tanh ** 2) * self.c * (1.0 + 3.0 * 0.044715 * x.data ** 2)
            x.grad += a.grad * grad

        return a.attach(gradient_fn, parents=[x])


class GPTLoss(Loss):

    def loss(self, p: Tensor, y: Tensor):
        exp = np.exp(p.data - np.max(p.data, axis=-1, keepdims=True))
        softmax = exp / np.sum(exp, axis=-1, keepdims=True)
        flat_softmax = softmax.reshape(-1, softmax.shape[-1])
        flat_y = y.data.reshape(-1).astype(np.int64)
        rows = np.arange(len(flat_y))
        log = np.log(np.clip(flat_softmax[rows, flat_y], 1e-10, 1))
        ce = Tensor(0 - np.sum(log) / len(flat_y))

        def gradient_fn():
            flat_grad = flat_softmax.copy()
            flat_grad[rows, flat_y] -= 1
            p.grad += ce.grad * flat_grad.reshape(softmax.shape) / len(flat_y)

        return ce.attach(gradient_fn, parents=[p])


class GPTEmbedding(Composite):

    def __init__(self, vocab_size, embedding_size):
        self.embedding = Embedding(vocab_size, embedding_size)
        super().__init__([self.embedding])

    def forward(self, x: Tensor):
        return self.embedding(x)


class GPTFeedForward(Composite):

    def __init__(self, embedding_size):
        self.input = Linear(embedding_size, embedding_size * 4)
        self.gelu = GELU()
        self.output = Linear(embedding_size * 4, embedding_size)
        super().__init__([self.input,
                          self.gelu,
                          self.output])

    def forward(self, x: Tensor):
        h = self.gelu(self.input(x))
        return self.output(h)


class GPTTransformer(Composite):

    def __init__(self, embedding_size):
        self.feed_forward = GPTFeedForward(embedding_size)
        super().__init__([self.feed_forward])

    def forward(self, x: Tensor):
        return self.feed_forward(x)


class GPTOutput(Composite):

    def __init__(self, embedding_size, vocab_size):
        self.output = Linear(embedding_size, vocab_size)
        super().__init__([self.output])

    def forward(self, x: Tensor):
        return self.output(x)


class GPT(Composite):

    def __init__(self, vocab_size, embedding_size, blocks):
        self.embedding = GPTEmbedding(vocab_size, embedding_size)
        self.transformers = [GPTTransformer(embedding_size) for _ in range(blocks)]
        self.output = GPTOutput(embedding_size, vocab_size)
        super().__init__([self.embedding] + self.transformers + [self.output])

    def forward(self, x: Tensor):
        x = self.embedding(x)
        for t in self.transformers:
            x = t(x)
        return self.output(x)


class GPTTrainer(Trainer, Inferencer):

    def train(self, epochs, scheduler=None):
        self.dataset.train()
        steps = 0
        for epoch in range(epochs):
            for i in range(len(self.dataset)):
                feature, label = self.dataset[i]
                if scheduler is not None:
                    self.optimizer.lr = scheduler.step(steps)
                self.optimizer.zero_grad()
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label)
                loss.backward()
                self.optimizer.clip_grad_norm()
                self.optimizer.step()
                steps += 1

    def test(self):
        self.dataset.eval()
        predictions = []
        total_loss = 0.0
        with Tensor.no_grad():
            for i in range(len(self.dataset)):
                feature, label = self.dataset[i]
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label)
                predictions.append(prediction)
                total_loss += float(loss.data)
        loss = total_loss / len(self.dataset)
        self.dataset.train()
        return predictions, loss

    def generate(self, prompt, steps=256):
        tokens = self.dataset.encode(prompt)
        with Tensor.no_grad():
            for _ in range(steps):
                feature = Tensor([tokens[-self.dataset.context_size:]])
                logits = self.model(feature)
                last_logits = logits.data[0, -1]
                exp = np.exp(last_logits - np.max(last_logits))
                probs = exp / np.sum(exp)
                token = np.random.choice(len(probs), p=probs)
                tokens.append(token)
        return self.dataset.decode(tokens)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.001
    BATCH_SIZE = 4
    EPOCHS = 2
    CONTEXT_SIZE = 32
    EMBEDDING_SIZE = 64

    BLOCKS = 2

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPT(dataset.vocab_size, EMBEDDING_SIZE, BLOCKS)
    loss_fn = GPTLoss()
    optimizer = AdamWOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = GPTTrainer(dataset, model, loss_fn, optimizer)

    scheduler = WarmupCosineScheduler(LEARNING_RATE, EPOCHS * len(dataset), 100, LEARNING_RATE / 10)
    trainer.train(EPOCHS, scheduler)

    prediction, loss = trainer.test()
    print(f'prediction:\t{len(prediction)} steps, each {prediction[0].data.shape}\nloss:\t{loss}')

    print(trainer.generate("ROMEO:"))
