import os
import pickle
from pathlib import Path
import numpy as np
from src.ch17 import Tensor, Loss, AdamWOptimizer, Dataset
from src.ch18 import CharDataset
from src.ch25 import GPT
from src.ch26 import GPTTrainer
from src.ch29 import GPTWithCache, GPTInferencer


class DPODataset(Dataset):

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
        cxs, cys, cmasks, rxs, rys, rmasks = [], [], [], [], [], []
        for prompt, chosen, rejected in examples:
            x, y, m = self._build_example(prompt, chosen)
            cxs.append(x)
            cys.append(y)
            cmasks.append(m)
            x, y, m = self._build_example(prompt, rejected)
            rxs.append(x)
            rys.append(y)
            rmasks.append(m)
        return cxs, cys, cmasks, rxs, rys, rmasks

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
        cx, cy, cmask, rx, ry, rmask = self.data
        return (Tensor(cx[s]), Tensor(cy[s]), Tensor(cmask[s]),
                Tensor(rx[s]), Tensor(ry[s]), Tensor(rmask[s]))


class DPOLoss(Loss):

    def __init__(self, beta=0.1):
        self.beta = beta

    def loss(self, pc: Tensor, pr: Tensor, rc, rr):
        p_diff = pc.data - pr.data
        r_diff = np.asarray(rc) - np.asarray(rr)
        margin = self.beta * (p_diff - r_diff)
        sig = 1.0 / (1.0 + np.exp(-margin))
        e = Tensor(-np.sum(np.log(np.clip(sig, 1e-10, 1.0))) / pc.shape[0])

        def gradient_fn():
            common = (sig - 1.0) / pc.shape[0] * self.beta * e.grad
            pc.grad += common
            pr.grad += -common

        return e.attach(gradient_fn, parents=[pc, pr])


class DPOTrainer(GPTTrainer):

    def __init__(self, dataset, model, loss_fn, optimizer, reference):
        super().__init__(dataset, model, loss_fn, optimizer)
        self.reference = reference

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
                cx, cy, cm, rx, ry, rm = self.dataset[i]
                self.optimizer.zero_grad()
                policy_chosen = self._sequence_log_prob(self.model(cx), cy, cm)
                policy_rejected = self._sequence_log_prob(self.model(rx), ry, rm)
                with Tensor.no_grad():
                    ref_chosen = self._sequence_log_prob(self.reference(cx), cy, cm).data
                    ref_rejected = self._sequence_log_prob(self.reference(rx), ry, rm).data
                loss = self.loss_fn(policy_chosen, policy_rejected, ref_chosen, ref_rejected)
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
                print(f"epoch {epoch + 1} saved DPO model to {filename}")

    def test(self):
        return None

    @staticmethod
    def _sequence_log_prob(x, y, mask):
        exp = np.exp(x.data - np.max(x.data, axis=-1, keepdims=True))
        softmax = exp / np.sum(exp, axis=-1, keepdims=True)

        y = np.asarray(y.data, dtype=np.int64)
        mask = np.asarray(mask.data, dtype=softmax.dtype)
        picked = np.take_along_axis(softmax, y[..., None], axis=-1).squeeze(-1)
        picked = np.clip(picked, 1e-10, 1)
        p = Tensor(np.sum(np.log(picked) * mask, axis=-1))

        def gradient_fn():
            grad = -softmax.copy()
            target_grad = np.take_along_axis(grad, y[..., None], axis=-1) + 1.0
            np.put_along_axis(grad, y[..., None], target_grad, axis=-1)
            grad *= mask[..., None]
            x.grad += p.grad[:, None, None] * grad

        return p.attach(gradient_fn, [x])

    def load_reference(self, filename):
        if os.path.isfile(filename):
            data = np.load(filename, allow_pickle=False)
            for i, p in enumerate(self.reference.parameters):
                p.data = data[f"param_{i}"]
                p.grad = np.zeros_like(p.data)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.00001
    BATCH_SIZE = 16
    CONTEXT_SIZE = 256
    EMBEDDING_SIZE = 384
    HEADS = 6
    BLOCKS = 6

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    MODEL_FILE = str(ROOT / "data" / "tinyshakespeare-sft.npz")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPT(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    loss_fn = DPOLoss()
    optimizer = AdamWOptimizer(model.parameters, lr=LEARNING_RATE)
    reference = GPT(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    trainer = DPOTrainer(dataset, model, loss_fn, optimizer, reference)
    trainer.load(MODEL_FILE)
    trainer.load_reference(MODEL_FILE)

    DPO_SAMPLES = str(ROOT / "data" / "dpo-samples.pkl")
    dpo_dataset = DPODataset(DPO_SAMPLES, CONTEXT_SIZE)
    trainer.dataset = dpo_dataset

    DPO_MODEL = str(ROOT / "data" / "tinyshakespeare-dpo.npz")
    trainer.train(1, None, DPO_MODEL)

    SFT_SAMPLES = str(ROOT / "data" / "sft-samples.pkl")
    with open(SFT_SAMPLES, "rb") as f:
        samples = pickle.load(f)
    prompt = dataset.decode(samples[int(len(samples) * 0.9)][0])
    model = GPTWithCache(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    inferencer = GPTInferencer(dataset, model)
    inferencer.load(DPO_MODEL)
    print(inferencer.generate(prompt, stop_sequences=["--END--"]))
