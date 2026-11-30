import pickle
from itertools import pairwise
from pathlib import Path
import numpy as np
from src.ch18 import CharDataset
from src.ch29 import GPTWithCache, GPTInferencer
from src.ch30 import generate_pairs


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    BATCH_SIZE = 16
    CONTEXT_SIZE = 256
    EMBEDDING_SIZE = 384
    HEADS = 6
    BLOCKS = 6

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    MODEL_FILE = str(ROOT / "data" / "tinyshakespeare-sft.npz")
    dataset = CharDataset(DATA_FILE, BATCH_SIZE, CONTEXT_SIZE)
    model = GPTWithCache(dataset.vocab_size, CONTEXT_SIZE, EMBEDDING_SIZE, HEADS, BLOCKS)
    inferencer = GPTInferencer(dataset, model)
    inferencer.load(MODEL_FILE)

    pairs = list(pairwise(generate_pairs(DATA_FILE)))
    np.random.shuffle(pairs)
    pairs = pairs[:256]
    samples = []
    for i, ((speaker_a, content_a), (speaker_b, content_b)) in enumerate(pairs):
        prompt = f"{speaker_a}:\n{content_a}\n\n"
        chosen = f"{speaker_b}:\n{content_b}\n--END--"
        rejected = inferencer.generate(prompt, stop_sequences=["--END--"], use_cache=True)
        rejected = rejected[len(prompt):]
        if rejected.endswith("--END--") and rejected != chosen:
            samples.append((dataset.encode(prompt),
                            dataset.encode(chosen),
                            dataset.encode(rejected)))
        if (i + 1) % 64 == 0:
            print(f"generated {len(samples)}/{len(pairs)} DPO samples")

    DPO_SAMPLES = str(ROOT / "data" / "dpo-samples.pkl")
    with open(DPO_SAMPLES, "wb") as f:
        pickle.dump(samples, f)
    print(f"saved {len(samples)} DPO samples to {DPO_SAMPLES}")

    sample = samples[0]
    print(f"{dataset.decode(sample[0])}\n"
          f"{dataset.decode(sample[1])}\n\n"
          f"{dataset.decode(sample[2])}")
