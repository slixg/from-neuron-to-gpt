import numpy as np


class Linear:

    def __init__(self, in_size, out_size):
        self.weight = np.ones((out_size, in_size)) / in_size
        self.bias = np.zeros(out_size)

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        return x @ self.weight.T + self.bias


if __name__ == '__main__':
    feature = np.array([28.1, 58.0])

    model = Linear(2, 1)

    prediction = model(feature)
    print(f'prediction:\t{prediction}')
