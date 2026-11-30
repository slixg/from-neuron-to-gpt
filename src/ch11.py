from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
from src.ch04 import Tensor
from src.ch06 import SGDOptimizer
from src.ch07 import MSELoss
from src.ch09 import Linear, Sequential
from src.ch10 import ReLU, Softmax


class Dataset(ABC):

    def __init__(self, batch_size=1):
        self.batch_size = batch_size
        self.load()
        self.train()

    @abstractmethod
    def load(self):
        pass

    def train(self):
        self.data = self.train_data

    def eval(self):
        self.data = self.test_data

    def all(self):
        x, y = self.data
        return Tensor(x), Tensor(y)

    def __len__(self):
        x, *_ = self.data
        return len(x) // self.batch_size

    def __getitem__(self, index):
        s = slice(index * self.batch_size, (index + 1) * self.batch_size)
        x, y = self.data
        return Tensor(x[s]), Tensor(y[s])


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
        self.onehots = np.eye(self.vocab_size)
        self.tokens = self.encode(text)
        split = int(len(self.tokens) * self.split)
        self.train_data = self._pack(self.tokens[:split])
        self.test_data = self._pack(self.tokens[split:])

    def _pack(self, tokens):
        x, y = [], []
        for i in range(0, len(tokens) - self.context_size - 1, self.stride):
            x.append(self.onehots[tokens[i: i + self.context_size]].sum(axis=0))
            y.append(self.onehots[tokens[i + self.context_size]])
        return x, y

    def encode(self, symbols):
        return [self.stoi[s] for s in symbols]

    def decode(self, tokens):
        return "".join(self.itos[t] for t in tokens)


class Trainer:

    def __init__(self, dataset, model, loss_fn, optimizer):
        self.dataset = dataset
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def train(self, epochs):
        self.dataset.train()
        for epoch in range(epochs):
            for i in range(len(self.dataset)):
                feature, label = self.dataset[i]

                self.optimizer.zero_grad()
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label)
                loss.backward()
                self.optimizer.step()

    def test(self):
        self.dataset.eval()
        feature, label = self.dataset.all()
        prediction = self.model(feature)
        loss = self.loss_fn(prediction, label)
        return prediction, loss

    def generate(self, prompt, steps=256):
        tokens = self.dataset.encode(prompt)
        for _ in range(steps):
            context = tokens[-self.dataset.context_size:]
            feature = Tensor([self.dataset.onehots[context].sum(axis=0)])
            prediction = self.model(feature)
            probs = prediction.data[0] / np.sum(prediction.data[0])
            token = np.random.choice(len(probs), p=probs)
            tokens.append(token)
        return self.dataset.decode(tokens)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.01
    BATCH_SIZE = 4
    EPOCHS = 10

    CONTEXT_SIZE = 32

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = Sequential([
        Linear(dataset.vocab_size, dataset.vocab_size * 2),
        ReLU(),
        Linear(dataset.vocab_size * 2, dataset.vocab_size),
        Softmax()
    ])
    loss_fn = MSELoss()
    optimizer = SGDOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = Trainer(dataset, model, loss_fn, optimizer)

    trainer.train(EPOCHS)

    prediction, loss = trainer.test()
    print(f'prediction:\t{prediction.data.shape}\nloss:\t{loss}')

    print(trainer.generate("ROMEO:"))
