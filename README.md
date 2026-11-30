# From Neuron to GPT

Companion code for the book **From Neuron to GPT: Build a GPT from Scratch with NumPy** by Steven Li.

The book starts from a single neuron and builds a complete GPT model step by step, using only NumPy: automatic differentiation, layers, optimizers, attention, the transformer, pre-training, inference and fine-tuning (SFT and DPO). No deep learning framework and no GPU are needed.

This repository contains the code only. The explanations, figures and exercises are in the book.

## Contents

```text
.
├── tutorials/
│   ├── en/        # One Jupyter notebook per chapter: code, outputs and section headings (English)
│   └── zh/        # The same notebooks with Chinese headings and comments
├── src/           # Code for each chapter (ch01.py ... ch33.py); later chapters import from earlier ones
├── data/          # Download script for the training data; trained models and samples are saved here
├── requirements.txt
└── LICENSE
```

## Quick Start

Requires Python 3.10 or later.

```bash
git clone https://github.com/slixg/from-neuron-to-gpt.git
cd from-neuron-to-gpt
pip install -r requirements.txt

# Download the training data (tinyshakespeare) to data/tinyshakespeare.txt
cd data
python tinyshakespeare.py
cd ..
```

The notebooks import code from `src`, so the repository root must be on the Python path. Start Jupyter from the repository root:

```bash
pip install jupyterlab
PYTHONPATH="$PWD" jupyter lab
# Windows (PowerShell): $env:PYTHONPATH = (Get-Location).Path; jupyter lab
```

Then open the notebooks under `tutorials/en` (or `tutorials/zh`) in numerical order. In PyCharm or VS Code, open the repository root as the project.

Each chapter can also be run as a script from the repository root, for example:

```bash
python -m src.ch26
```

### Dependencies Between Chapters

Chapter 26 trains and saves the pre-trained GPT model (about 1 hour on a laptop CPU). The inference chapters (27–29) load it, and the fine-tuning chapters (30–33) must be run in order, because each one uses the samples or model produced by the one before it.

## License

The code in this repository (notebooks and `src`) is released under the [MIT License](LICENSE).

The text of the book is not part of this repository and is not covered by this license.

The training data, tinyshakespeare, comes from Andrej Karpathy's [char-rnn](https://github.com/karpathy/char-rnn) project.

---

# 从神经元到大模型

本仓库是《从神经元到大模型》（From Neuron to GPT，作者李晓光）一书的配套代码。

本书从单个神经元出发，只用 NumPy，一步步实现自动微分、网络层、优化器、注意力、Transformer、预训练、推理和微调（SFT、DPO），最终搭建出一个完整的 GPT 模型。不需要深度学习框架，也不需要 GPU。

仓库中只有代码，原理讲解、插图和课后练习都在书中。

## 目录

```text
.
├── tutorials/
│   ├── en/        # 每章一个 Jupyter Notebook：代码、运行结果和段落标题（英文）
│   └── zh/        # 同样的 Notebook，标题和注释为中文
├── src/           # 每章的代码（ch01.py ... ch33.py），后面的章节从前面的章节导入
├── data/          # 训练数据的下载脚本；训练得到的模型和样本也保存在这里
├── requirements.txt
└── LICENSE
```

## 快速开始

需要 Python 3.10 及以上版本。

```bash
git clone https://github.com/slixg/from-neuron-to-gpt.git
cd from-neuron-to-gpt
pip install -r requirements.txt

# 下载训练数据（tinyshakespeare），保存为 data/tinyshakespeare.txt
cd data
python tinyshakespeare.py
cd ..
```

Notebook 需要从 `src` 导入代码，所以要把仓库根目录加入 Python 路径。在仓库根目录启动 Jupyter：

```bash
pip install jupyterlab
PYTHONPATH="$PWD" jupyter lab
# Windows（PowerShell）：$env:PYTHONPATH = (Get-Location).Path; jupyter lab
```

然后按编号顺序打开 `tutorials/zh`（或 `tutorials/en`）下的 Notebook。使用 PyCharm 或 VS Code 时，把仓库根目录作为项目打开即可。

每一章也可以在仓库根目录作为脚本运行，例如：

```bash
python -m src.ch26
```

### 章节之间的依赖

第 26 章训练并保存预训练的 GPT 模型（在笔记本电脑的 CPU 上大约需要 1 小时）。推理各章（第 27–29 章）要加载这个模型；微调各章（第 30–33 章）要按顺序运行，因为每一章都要用到上一章生成的样本或模型。

## 许可证

本仓库中的代码（Notebook 和 `src`）采用 [MIT 许可证](LICENSE)。

书的正文不在本仓库中，也不适用本许可证。

训练数据 tinyshakespeare 来自 Andrej Karpathy 的 [char-rnn](https://github.com/karpathy/char-rnn) 项目。
