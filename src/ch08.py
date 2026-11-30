from src.ch06 import SGDOptimizer
from src.ch07 import Dataset, Linear, MSELoss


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


if __name__ == '__main__':
    LEARNING_RATE = 0.00001
    BATCH_SIZE = 2

    EPOCHS = 1000

    dataset = Dataset(BATCH_SIZE)
    model = Linear(2, 1)
    loss_fn = MSELoss()
    optimizer = SGDOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = Trainer(dataset, model, loss_fn, optimizer)

    trainer.train(EPOCHS)

    prediction, loss = trainer.test()
    print(f'prediction:\t{prediction}\nloss:\t{loss}')
