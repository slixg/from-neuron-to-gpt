import numpy as np
from src.ch01 import Linear


class MSELoss:

    def __call__(self, p, y):
        return self.loss(p, y)

    def loss(self, p, y):
        return np.mean(np.square(y - p))


if __name__ == '__main__':
    feature = np.array([28.1, 58.0])
    label = np.array([165])

    model = Linear(2, 1)
    loss_fn = MSELoss()

    prediction = model(feature)
    print(f'prediction:\t{prediction}')

    loss = loss_fn(prediction, label)
    print(f'loss:\t{loss}')
