import os
from pathlib import Path
import numpy as np
from src.ch17 import (
    Tensor, AdamWOptimizer, WarmupCosineScheduler, Trainer, Inferencer
)
from src.ch18 import CharDataset, GPTLoss
from src.ch25 import GPT


class GPTTrainer(Trainer, Inferencer):

    def train(self, epochs, scheduler=None, filename=None):
        self.dataset.train()
        steps = 0
        best_losses = float('inf')
        for epoch in range(epochs):
            order = list(range(len(self.dataset)))
            np.random.shuffle(order)
            total_loss = 0.0
            for step, i in enumerate(order):
                feature, label = self.dataset[i]
                if scheduler is not None:
                    self.optimizer.lr = scheduler.step(steps)
                self.optimizer.zero_grad()
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label)
                loss.backward()
                total_loss += float(loss.data)
                self.optimizer.clip_grad_norm()
                self.optimizer.step()
                steps += 1
                if (step + 1) % 1000 == 0:
                    lr = f" lr {self.optimizer.lr:.6f}" if scheduler is not None else ""
                    print(f"epoch {epoch + 1} step {step + 1}/{len(self.dataset)} loss {(total_loss / 1000):.4f}{lr}")
                    total_loss = 0.0
            _, total_loss = self.test()
            print(f"epoch {epoch + 1} done, test loss {total_loss:.4f}")
            if total_loss < best_losses and filename is not None:
                best_losses = total_loss
                self.save(filename)
                print(f"epoch {epoch + 1} saved model to {filename}")
        print("GPT-training completed")

    def test(self):
        self.dataset.eval()
        predictions = []
        total_loss = 0.0
        with Tensor.no_grad():
            for i in range(len(self.dataset)):
                feature, label = self.dataset[i]
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label)
                predictions.append(prediction)
                total_loss += float(loss.data)
        loss = total_loss / len(self.dataset)
        self.dataset.train()
        return predictions, loss

    def generate(self, prompt, steps=256):
        tokens = self.dataset.encode(prompt)
        with Tensor.no_grad():
            for _ in range(steps):
                feature = Tensor([tokens[-self.dataset.context_size:]])
                logits = self.model(feature)
                last_logits = logits.data[0, -1]
                exp = np.exp(last_logits - np.max(last_logits))
                probs = exp / np.sum(exp)
                token = np.random.choice(len(probs), p=probs)
                tokens.append(token)
        return self.dataset.decode(tokens)

    def save(self, filename):
        params = {f"param_{i}": p.data for i, p in enumerate(self.model.parameters)}
        np.savez(filename, **params)

    def load(self, filename):
        if os.path.isfile(filename):
            data = np.load(filename, allow_pickle=False)
            for i, p in enumerate(self.model.parameters):
                p.data = data[f"param_{i}"]
                p.grad = np.zeros_like(p.data)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.001
    BATCH_SIZE = 16
    EPOCHS = 10
    CONTEXT_SIZE = 256
    EMBEDDING_SIZE = 384
    HEADS = 6
    BLOCKS = 6

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPT(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    loss_fn = GPTLoss()
    optimizer = AdamWOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = GPTTrainer(dataset, model, loss_fn, optimizer)

    MODEL_FILE = str(ROOT / "data" / "tinyshakespeare-gpt.npz")
    scheduler = WarmupCosineScheduler(LEARNING_RATE, EPOCHS * len(dataset), 100, LEARNING_RATE / 10)
    trainer.train(EPOCHS, scheduler, MODEL_FILE)

    prediction, loss = trainer.test()
    print(f'prediction:\t{len(prediction)} steps, each {prediction[0].data.shape}\nloss:\t{loss}')

    trainer.load(MODEL_FILE)
    print(trainer.generate("ROMEO:"))
