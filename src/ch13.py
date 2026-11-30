from abc import ABC, abstractmethod
from pathlib import Path
import numpy as np
from src.ch04 import Tensor
from src.ch06 import SGDOptimizer
from src.ch09 import Linear, Sequential
from src.ch10 import ReLU
from src.ch12 import CharDataset, Embedding, MeanPool


class Loss(ABC):

    def __call__(self, p, y):
        return self.loss(p, y)

    @abstractmethod
    def loss(self, p: Tensor, y: Tensor):
        pass


class MSELoss(Loss):

    def loss(self, p: Tensor, y: Tensor):
        mse = Tensor(np.mean(np.square(y.data - p.data)))

        def gradient_fn():
            p.grad += -2 * (y.data - p.data) / y.data.size

        mse.gradient_fn = gradient_fn
        mse.parents = [p]
        return mse


class CELoss(Loss):

    def loss(self, p: Tensor, y: Tensor):
        exp = np.exp(p.data - np.max(p.data, axis=-1, keepdims=True))
        softmax = exp / np.sum(exp, axis=-1, keepdims=True)
        log = np.log(np.clip(softmax, 1e-10, 1.0))
        ce = Tensor(-np.mean(np.sum(y.data * log, axis=-1)))

        def gradient_fn():
            p.grad += (softmax - y.data) / y.data.shape[0]

        ce.gradient_fn = gradient_fn
        ce.parents = [p]
        return ce


class BCELoss(Loss):

    def loss(self, p: Tensor, y: Tensor):
        data = np.clip(p.data, 1e-7, 1 - 1e-7)
        bce = Tensor(-np.mean(y.data * np.log(data) + (1 - y.data) * np.log(1 - data)))

        def gradient_fn():
            p.grad += (p.data - y.data) / (p.data * (1 - p.data)) / y.data.size

        bce.gradient_fn = gradient_fn
        bce.parents = [p]
        return bce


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
            feature = Tensor([context])
            prediction = self.model(feature)
            exp = np.exp(prediction.data[0] - np.max(prediction.data[0]))
            probs = exp / np.sum(exp)
            token = np.random.choice(len(probs), p=probs)
            tokens.append(token)
        return self.dataset.decode(tokens)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.001
    BATCH_SIZE = 4
    EPOCHS = 10
    CONTEXT_SIZE = 32
    EMBEDDING_SIZE = 16

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = Sequential([
        Embedding(dataset.vocab_size, EMBEDDING_SIZE),
        MeanPool(),
        Linear(EMBEDDING_SIZE, EMBEDDING_SIZE * 2),
        ReLU(),
        Linear(EMBEDDING_SIZE * 2, dataset.vocab_size)
    ])
    loss_fn = CELoss()
    optimizer = SGDOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = Trainer(dataset, model, loss_fn, optimizer)

    trainer.train(EPOCHS)

    prediction, loss = trainer.test()
    print(f'prediction:\t{prediction.data.shape}\nloss:\t{loss}')

    print(trainer.generate("ROMEO:"))
