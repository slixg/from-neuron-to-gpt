from abc import ABC, abstractmethod
import numpy as np
from src.ch04 import Tensor
from src.ch06 import SGDOptimizer
from src.ch07 import Dataset, MSELoss
from src.ch08 import Trainer


class Layer(ABC):

    def __call__(self, x):
        return self.forward(x)

    @abstractmethod
    def forward(self, x: Tensor):
        pass

    @property
    def parameters(self):
        return []


class Linear(Layer):

    def __init__(self, in_size, out_size):
        self.weight = Tensor(np.random.randn(out_size, in_size) * np.sqrt(2 / in_size))
        self.bias = Tensor(np.zeros(out_size))

    def forward(self, x: Tensor):
        p = Tensor(x.data @ self.weight.data.T + self.bias.data)

        def gradient_fn():
            self.weight.grad += p.grad.T @ x.data
            self.bias.grad += np.sum(p.grad, axis=0)
            x.grad += p.grad @ self.weight.data

        p.gradient_fn = gradient_fn
        p.parents = [x]
        return p

    @property
    def parameters(self):
        return [self.weight, self.bias]


class Sequential(Layer):

    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x: Tensor):
        for l in self.layers:
            x = l(x)
        return x

    @property
    def parameters(self):
        return [p for l in self.layers for p in l.parameters]


if __name__ == '__main__':
    np.random.seed(42)

    LEARNING_RATE = 0.00001
    BATCH_SIZE = 2
    EPOCHS = 1000

    dataset = Dataset(BATCH_SIZE)
    model = Sequential([
        Linear(2, 4),
        Linear(4, 1)
    ])
    loss_fn = MSELoss()
    optimizer = SGDOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = Trainer(dataset, model, loss_fn, optimizer)

    trainer.train(EPOCHS)

    prediction, loss = trainer.test()
    print(f'prediction:\t{prediction}\nloss:\t{loss}')
