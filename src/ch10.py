import numpy as np
from src.ch04 import Tensor
from src.ch06 import SGDOptimizer
from src.ch07 import Dataset, MSELoss
from src.ch08 import Trainer
from src.ch09 import Layer, Linear, Sequential


class ReLU(Layer):

    def forward(self, x: Tensor):
        a = Tensor(np.maximum(0, x.data))

        def gradient_fn():
            x.grad += a.grad * (a.data > 0)

        a.gradient_fn = gradient_fn
        a.parents = [x]
        return a


class Tanh(Layer):

    def forward(self, x: Tensor):
        a = Tensor(np.tanh(x.data))

        def gradient_fn():
            x.grad += a.grad * (1 - a.data ** 2)

        a.gradient_fn = gradient_fn
        a.parents = [x]
        return a


class Sigmoid(Layer):

    def __init__(self, clip_range=(-100, 100)):
        self.clip_range = clip_range

    def forward(self, x: Tensor):
        z = np.clip(x.data, self.clip_range[0], self.clip_range[1])
        a = Tensor(1 / (1 + np.exp(-z)))

        def gradient_fn():
            x.grad += a.grad * a.data * (1 - a.data)

        a.gradient_fn = gradient_fn
        a.parents = [x]
        return a


class Softmax(Layer):

    def __init__(self, axis=-1):
        self.axis = axis

    def forward(self, x: Tensor):
        exp = np.exp(x.data - np.max(x.data, axis=self.axis, keepdims=True))
        a = Tensor(exp / np.sum(exp, axis=self.axis, keepdims=True))

        def gradient_fn():
            grad = np.sum(a.data * a.grad, axis=self.axis, keepdims=True)
            x.grad += a.data * (a.grad - grad)

        a.gradient_fn = gradient_fn
        a.parents = [x]
        return a


if __name__ == '__main__':
    np.random.seed(42)

    LEARNING_RATE = 0.00001
    BATCH_SIZE = 2
    EPOCHS = 1000

    dataset = Dataset(BATCH_SIZE)
    model = Sequential([
        Linear(2, 4),
        ReLU(),
        Linear(4, 1)
    ])
    loss_fn = MSELoss()
    optimizer = SGDOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = Trainer(dataset, model, loss_fn, optimizer)

    trainer.train(EPOCHS)

    prediction, loss = trainer.test()
    print(f'prediction:\t{prediction}\nloss:\t{loss}')
