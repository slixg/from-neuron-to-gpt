import numpy as np
from src.ch04 import Tensor
from src.ch06 import SGDOptimizer


class Dataset:

    def __init__(self, batch_size=1):
        self.batch_size = batch_size
        self.load()
        self.train()

    def load(self):
        self.train_data = ([[22.5, 72.0], [31.4, 45.0], [19.8, 85.0], [27.6, 63.0]],
                           [[95], [210], [70], [155]])
        self.test_data = ([[28.1, 58.0]],
                          [[165]])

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


class Linear:

    def __init__(self, in_size, out_size):
        self.weight = Tensor(np.ones((out_size, in_size)) / in_size)
        self.bias = Tensor(np.zeros(out_size))

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x: Tensor):
        p = Tensor(x.data @ self.weight.data.T + self.bias.data)

        def gradient_fn():
            self.weight.grad += p.grad.T @ x.data
            self.bias.grad += np.sum(p.grad, axis=0)

        p.gradient_fn = gradient_fn
        return p

    @property
    def parameters(self):
        return [self.weight, self.bias]


class MSELoss:

    def __call__(self, p, y):
        return self.loss(p, y)

    def loss(self, p: Tensor, y: Tensor):
        mse = Tensor(np.mean(np.square(y.data - p.data)))

        def gradient_fn():
            p.grad += -2 * (y.data - p.data) / y.data.size

        mse.gradient_fn = gradient_fn
        mse.parents = [p]
        return mse


if __name__ == '__main__':
    LEARNING_RATE = 0.00001

    BATCH_SIZE = 2

    dataset = Dataset(BATCH_SIZE)
    model = Linear(2, 1)
    loss_fn = MSELoss()
    optimizer = SGDOptimizer(model.parameters, lr=LEARNING_RATE)

    for i in range(len(dataset)):
        feature, label = dataset[i]
        optimizer.zero_grad()
        prediction = model(feature)
        loss = loss_fn(prediction, label)
        loss.backward()
        optimizer.step()

    dataset.eval()
    feature, label = dataset.all()
    prediction = model(feature)
    print(f'prediction:\t{prediction}')

    loss = loss_fn(prediction, label)
    print(f'loss:\t{loss}')
