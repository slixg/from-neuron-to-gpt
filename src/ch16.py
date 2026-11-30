import math
from pathlib import Path
import numpy as np
from src.ch14 import Tensor, CharDataset, CELoss, RNN, Trainer
from src.ch15 import AdamWOptimizer


class WarmupCosineScheduler:

    def __init__(self, lr, total_steps, warmup_steps, min_lr=0.0):
        self.lr = lr
        self.total_steps = max(total_steps, 1)
        self.warmup_steps = max(min(warmup_steps, self.total_steps), 0)
        self.min_lr = min_lr

    def step(self, current_step):
        if self.warmup_steps > 0 and current_step < self.warmup_steps:
            return self.lr * (current_step + 1) / self.warmup_steps
        if current_step >= self.total_steps:
            return self.min_lr
        progress = (current_step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.lr - self.min_lr) * cosine


class RNNTrainer(Trainer):

    def train(self, epochs, scheduler=None):
        self.dataset.train()
        steps = 0
        for epoch in range(epochs):
            for i in range(len(self.dataset)):
                feature, label = self.dataset[i]
                if scheduler is not None:
                    self.optimizer.lr = scheduler.step(steps)
                self.optimizer.zero_grad()
                prediction, _ = self.model(feature)
                loss = Tensor(0.0)
                for t in range(len(prediction)):
                    loss += self.loss_fn(prediction[t], Tensor(label.data[:, t]))
                loss.backward()
                self.optimizer.clip_grad_norm()
                self.optimizer.step()
                steps += 1

    def test(self):
        self.dataset.eval()
        feature, label = self.dataset.all()
        prediction, _ = self.model(feature)
        loss = Tensor(0.0)
        for t in range(len(prediction)):
            loss += self.loss_fn(prediction[t], Tensor(label.data[:, t]))
        return prediction, loss

    def generate(self, prompt, steps=256):
        tokens = self.dataset.encode(prompt)
        h = Tensor(np.zeros((1, self.model.embedding_size * 2)))
        for token in tokens:
            p, h = self.model.step_forward(Tensor([token]), h)
        for _ in range(steps):
            exp = np.exp(p.data[0] - np.max(p.data[0]))
            probs = exp / np.sum(exp)
            token = np.random.choice(len(probs), p=probs)
            tokens.append(token)
            p, h = self.model.step_forward(Tensor([token]), h)
        return self.dataset.decode(tokens)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.005
    BATCH_SIZE = 4
    EPOCHS = 2
    CONTEXT_SIZE = 32
    EMBEDDING_SIZE = 16

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = RNN(dataset.vocab_size, EMBEDDING_SIZE)
    loss_fn = CELoss()
    optimizer = AdamWOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = RNNTrainer(dataset, model, loss_fn, optimizer)

    scheduler = WarmupCosineScheduler(LEARNING_RATE, EPOCHS * len(dataset), 100, LEARNING_RATE / 10)
    trainer.train(EPOCHS, scheduler)

    prediction, loss = trainer.test()
    print(f'prediction:\t{len(prediction)} steps, each {prediction[0].data.shape}\ntotal loss:\t{loss}')

    print(trainer.generate("ROMEO:"))
