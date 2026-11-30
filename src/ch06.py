import numpy as np
from src.ch04 import Tensor, MSELoss
from src.ch05 import Linear


class Dataset:

    def __init__(self):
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
        return len(x)

    def __getitem__(self, index):
        x, y = self.data
        return Tensor(x[index]), Tensor(y[index])


class SGDOptimizer:

    def __init__(self, parameters, lr):
        self.parameters = list(parameters)
        self.lr = lr

    def step(self):
        for p in self.parameters:
            p.data -= p.grad * self.lr

    def zero_grad(self):
        for p in self.parameters:
            p.grad = np.zeros_like(p.data)


if __name__ == '__main__':
    LEARNING_RATE = 0.00001

    dataset = Dataset()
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
