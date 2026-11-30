import numpy as np


class Linear:

    def __init__(self, in_size, out_size):
        self.weight = np.ones((out_size, in_size)) / in_size
        self.bias = np.zeros(out_size)

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        return x @ self.weight.T + self.bias

    def backward(self, d, x):
        self.weight -= d * x
        self.bias -= np.sum(d)


class MSELoss:

    def __call__(self, p, y):
        return self.loss(p, y)

    def loss(self, p, y):
        return np.mean(np.square(y - p))

    def gradient(self, p, y):
        return -2 * (y - p)


if __name__ == '__main__':
    feature = np.array([28.1, 58.0])
    label = np.array([165])

    model = Linear(2, 1)
    loss_fn = MSELoss()

    prediction = model(feature)
    delta = loss_fn.gradient(prediction, label)
    model.backward(delta, feature)

    prediction = model(feature)
    print(f'prediction:\t{prediction}')

    loss = loss_fn(prediction, label)
    print(f'loss:\t{loss}')
