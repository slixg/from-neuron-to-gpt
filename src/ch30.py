import pickle
import re
from itertools import pairwise
from pathlib import Path
import numpy as np
from src.ch18 import CharDataset


def generate_pairs(filename, split=0.9, max_turn_chars=256):
    with open(filename, encoding="utf-8") as f:
        text = f.read()
    blocks = re.split(r"\n\s*\n", text.strip())
    turns = []
    split = int(len(blocks) * split)
    for block in blocks[split:]:
        lines = block.strip("\n").split("\n")
        if not lines:
            continue
        m = re.compile(r"^([A-Z][A-Za-z' ]{0,30}):\s*$").match(lines[0].strip())
        if not m:
            continue
        speaker = m.group(1).strip()
        content_lines = []
        length = 0
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            if length + len(line) + 1 > max_turn_chars:
                break
            content_lines.append(line)
            length += len(line) + 1
        if not content_lines:
            continue
        turns.append((speaker, "\n".join(content_lines)))
    return turns


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[1]

    np.random.seed(42)

    CONTEXT_SIZE = 256

    DATA_FILE = str(ROOT / "data" / "tinyshakespeare.txt")
    dataset = CharDataset(DATA_FILE, 1, CONTEXT_SIZE)

    pairs = list(pairwise(generate_pairs(DATA_FILE)))
    np.random.shuffle(pairs)
    pairs = pairs[:512]
    samples = []
    for i, ((speaker_a, content_a), (speaker_b, content_b)) in enumerate(pairs):
        prompt = f"{speaker_a}:\n{content_a}\n\n"
        response = f"{speaker_b}:\n{content_b}\n--END--"
        samples.append((dataset.encode(prompt),
                        dataset.encode(response)))
        if (i + 1) % 64 == 0:
            print(f"generated {len(samples)}/{len(pairs)} SFT samples")

    SFT_SAMPLES = str(ROOT / "data" / "sft-samples.pkl")
    with open(SFT_SAMPLES, "wb") as f:
        pickle.dump(samples, f)
    print(f"saved {len(samples)} SFT samples to {SFT_SAMPLES}")

    sample = samples[0]
    print(f"{dataset.decode(sample[0])}\n"
          f"{dataset.decode(sample[1])}")
