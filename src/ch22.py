from pathlib import Path
import numpy as np
from src.ch17 import (
    Tensor, Linear, Composite, Softmax, AdamWOptimizer, WarmupCosineScheduler
)
from src.ch18 import (
    CharDataset, GPTLoss, GPTFeedForward, GPTOutput, GPTTrainer
)
from src.ch19 import GPTEmbedding
from src.ch21 import Tril


class GPTAttention(Composite):

    def __init__(self, embedding_size):
        self.embedding_size = embedding_size
        self.query = Linear(embedding_size, embedding_size)
        self.key = Linear(embedding_size, embedding_size)
        self.value = Linear(embedding_size, embedding_size)
        self.mask = Tril()
        self.softmax = Softmax()
        self.output = Linear(embedding_size, embedding_size)
        super().__init__([self.query,
                          self.key,
                          self.value,
                          self.mask,
                          self.softmax,
                          self.output])

    def forward(self, x: Tensor):
        query = self.query(x)
        key = self.key(x).transpose((0, 2, 1))
        value = self.value(x)
        scale = Tensor(np.array(1.0 / np.sqrt(self.embedding_size)))
        scores = query @ key * scale
        scores = self.mask(scores)
        weights = self.softmax(scores)
        return self.output(weights @ value)


class GPTTransformer(Composite):

    def __init__(self, embedding_size):
        self.attention = GPTAttention(embedding_size)
        self.feed_forward = GPTFeedForward(embedding_size)
        super().__init__([self.attention,
                          self.feed_forward])

    def forward(self, x: Tensor):
        x = self.attention(x)
        return self.feed_forward(x)


class GPT(Composite):

    def __init__(self, vocab_size, context_size, embedding_size, blocks):
        self.embedding = GPTEmbedding(vocab_size, context_size, embedding_size)
        self.transformers = [GPTTransformer(embedding_size) for _ in range(blocks)]
        self.output = GPTOutput(embedding_size, vocab_size)
        super().__init__([self.embedding] + self.transformers + [self.output])

    def forward(self, x: Tensor):
        x = self.embedding(x)
        for t in self.transformers:
            x = t(x)
        return self.output(x)


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    LEARNING_RATE = 0.001
    BATCH_SIZE = 4
    EPOCHS = 2
    CONTEXT_SIZE = 32
    EMBEDDING_SIZE = 64
    BLOCKS = 2

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPT(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, BLOCKS)
    loss_fn = GPTLoss()
    optimizer = AdamWOptimizer(model.parameters, lr=LEARNING_RATE)
    trainer = GPTTrainer(dataset, model, loss_fn, optimizer)

    scheduler = WarmupCosineScheduler(LEARNING_RATE, EPOCHS * len(dataset), 100, LEARNING_RATE / 10)
    trainer.train(EPOCHS, scheduler)

    prediction, loss = trainer.test()
    print(f'prediction:\t{len(prediction)} steps, each {prediction[0].data.shape}\nloss:\t{loss}')

    print(trainer.generate("ROMEO:"))
