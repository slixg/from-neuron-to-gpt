import numpy as np


class Tensor:

    def __init__(self, data):
        self.data = np.array(data)
        self.grad = np.zeros_like(self.data)
        self.gradient_fn = None
        self.parents = []

    def backward(self):
        if self.gradient_fn is not None:
            self.gradient_fn()

        for p in self.parents:
            p.backward()

    def __str__(self):
        return f'Tensor({self.data})'


class Linear:

    def __init__(self, in_size, out_size):
        self.weight = Tensor(np.ones((out_size, in_size)) / in_size)
        self.bias = Tensor(np.zeros(out_size))

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x: Tensor):
        p = Tensor(x.data @ self.weight.data.T + self.bias.data)

        def gradient_fn():
            self.weight.grad += p.grad * x.data
            self.bias.grad += np.sum(p.grad)

        p.gradient_fn = gradient_fn
        return p

    def backward(self):
        self.weight.data -= self.weight.grad
        self.bias.data -= self.bias.grad


class MSELoss:

    def __call__(self, p, y):
        return self.loss(p, y)

    def loss(self, p: Tensor, y: Tensor):
        mse = Tensor(np.mean(np.square(y.data - p.data)))

        def gradient_fn():
            p.grad += -2 * (y.data - p.data)

        mse.gradient_fn = gradient_fn
        mse.parents = [p]
        return mse


if __name__ == '__main__':
    feature = Tensor([28.1, 58.0])
    label = Tensor([165])

    model = Linear(2, 1)
    loss_fn = MSELoss()

    prediction = model(feature)
    loss = loss_fn(prediction, label)
    loss.backward()
    model.backward()

    prediction = model(feature)
    print(f'prediction:\t{prediction}')

    loss = loss_fn(prediction, label)
    print(f'loss:\t{loss}')
