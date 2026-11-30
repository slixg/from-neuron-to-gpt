import pickle
from pathlib import Path
import numpy as np
from src.ch17 import Tensor, Loss, AdamWOptimizer, Dataset
from src.ch18 import CharDataset
from src.ch25 import GPT
from src.ch26 import GPTTrainer
from src.ch29 import GPTWithCache, GPTInferencer


class SFTDataset(Dataset):

    def __init__(self, filename, context_size, split=0.9):
        self.filename = filename
        self.context_size = context_size
        self.split = split
        super().__init__(1)

    def load(self):
        with open(self.filename, "rb") as f:
            examples = pickle.load(f)
        split = int(len(examples) * self.split)
        self.train_data = self._pack(examples[:split])
        self.test_data = self._pack(examples[split:])

    def _pack(self, examples):
        xs, ys, masks = [], [], []
        for prompt, response in examples:
            x, y, mask = self._build_example(prompt, response)
            xs.append(x)
            ys.append(y)
            masks.append(mask)
        return xs, ys, masks

    def _build_example(self, prompt, response):
        tokens = list(prompt) + list(response)
        if len(tokens) > self.context_size + 1:
            overflow = len(tokens) - (self.context_size + 1)
            prompt = prompt[overflow:] if overflow < len(prompt) else []
            tokens = list(prompt) + list(response)
            tokens = tokens[-(self.context_size + 1):]
        response_start = len(prompt)
        x = np.array(tokens[:-1], dtype=np.int64)
        y = np.array(tokens[1:], dtype=np.int64)
        mask = np.arange(len(y)) + 1 >= response_start
        return x, y, mask

    def __getitem__(self, index):
        s = slice(index * self.batch_size, (index + 1) * self.batch_size)
        x, y, mask = self.data
        return Tensor(x[s]), Tensor(y[s]), Tensor(mask[s])


class SFTLoss(Loss):

    def loss(self, p: Tensor, y: Tensor, mask):
        exp = np.exp(p.data - np.max(p.data, axis=-1, keepdims=True))
        softmax = exp / np.sum(exp, axis=-1, keepdims=True)
        flat_softmax = softmax.reshape(-1, softmax.shape[-1])
        flat_y = y.data.reshape(-1).astype(np.int64)
        flat_mask = mask.data.reshape(-1)
        n = max(np.sum(flat_mask), 1.0)
        rows = np.arange(len(flat_y))
        log = np.log(np.clip(flat_softmax[rows, flat_y], 1e-10, 1))
        ce = Tensor(0 - np.sum(log * flat_mask) / n)

        def gradient_fn():
            flat_grad = flat_softmax.copy()
            flat_grad[rows, flat_y] -= 1
            flat_grad *= flat_mask[:, None]
            p.grad += ce.grad * flat_grad.reshape(softmax.shape) / n

        return ce.attach(gradient_fn, parents=[p])


class SFTTrainer(GPTTrainer):

    def train(self, epochs, scheduler=None, filename=None):
        self.dataset.train()
        steps = 0
        for epoch in range(epochs):
            order = list(range(len(self.dataset)))
            np.random.shuffle(order)
            total_loss = 0.0
            for step, i in enumerate(order):
                if scheduler is not None:
                    self.optimizer.lr = scheduler.step(steps)
                feature, label, mask = self.dataset[i]
                self.optimizer.zero_grad()
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label, mask)
                loss.backward()
                total_loss += float(loss.data)
                self.optimizer.clip_grad_norm()
                self.optimizer.step()
                steps += 1
                if (step + 1) % 100 == 0:
                    lr = f" lr {self.optimizer.lr:.6f}" if scheduler is not None else ""
                    print(f"epoch {epoch + 1} "
                          f"step {step + 1}/{len(self.dataset)} "
                          f"loss {(total_loss / 100):.4f}{lr}")
                    total_loss = 0.0
            if filename is not None:
                self.save(filename)
                print(f"epoch {epoch + 1} saved SFT model to {filename}")

    def test(self):
        self.dataset.eval()
        total_loss = 0.0
        with Tensor.no_grad():
            for i in range(len(self.dataset)):
                feature, label, mask = self.dataset[i]
                prediction = self.model(feature)
                loss = self.loss_fn(prediction, label, mask)
                total_loss += float(loss.data)
        return total_loss / len(self.dataset)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.0001
    BATCH_SIZE = 16
    CONTEXT_SIZE = 256
    EMBEDDING_SIZE = 384
    HEADS = 6
    BLOCKS = 6

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    MODEL_FILE = str(ROOT / "data" / "tinyshakespeare-gpt.npz")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPT(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    loss_fn = SFTLoss()
    optimizer = AdamWOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = SFTTrainer(dataset, model, loss_fn, optimizer)
    trainer.load(MODEL_FILE)

    SFT_SAMPLES = str(ROOT / "data" / "sft-samples.pkl")
    sft_dataset = SFTDataset(SFT_SAMPLES, CONTEXT_SIZE)
    trainer.dataset = sft_dataset

    print(f"test loss: {trainer.test():.4f}")

    SFT_MODEL = str(ROOT / "data" / "tinyshakespeare-sft.npz")
    trainer.train(1, None, SFT_MODEL)

    print(f"test loss: {trainer.test():.4f}")

    with open(SFT_SAMPLES, "rb") as f:
        samples = pickle.load(f)
    prompt = dataset.decode(samples[int(len(samples) * 0.9)][0])
    model = GPTWithCache(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    inferencer = GPTInferencer(dataset, model)
    inferencer.load(MODEL_FILE)
    print(inferencer.generate(prompt, stop_sequences=["--END--"]))

    inferencer.load(SFT_MODEL)
    print(inferencer.generate(prompt, stop_sequences=["--END--"]))
