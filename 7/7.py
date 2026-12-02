import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

# ----------------------------- настройки -----------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
TEXT_FILE = BASE / "king_in_yellow.txt"
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]")

D_MODEL = 128
DIM_FF = 256
N_LAYERS = 2
DROPOUT = 0.3
BATCH = 20
EPOCHS = 12
LR = 1e-3
MAX_WORDS = 100000

device = torch.device("cpu")


# ----------------------------- данные -----------------------------
def read_lines(path):
    raw = path.read_text(encoding="utf-8")
    start = raw.find("*** START")
    end = raw.find("*** END")
    if start != -1:
        raw = raw[raw.find("\n", start) + 1:]
    if end != -1:
        raw = raw[:raw.find("*** END")]
    lines = []
    total = 0
    for line in raw.splitlines():
        words = TOKEN_RE.findall(line.lower())
        if not words:
            continue
        lines.append(words)
        total += len(words) + 1
        if total >= MAX_WORDS:
            break
    return lines


def build_vocab(lines, min_count=2):
    counts = {}
    for words in lines:
        for word in words + ["<eos>"]:
            counts[word] = counts.get(word, 0) + 1
    word2idx = {"<unk>": 0}
    idx2word = ["<unk>"]
    for word, count in counts.items():
        if count >= min_count:
            word2idx[word] = len(idx2word)
            idx2word.append(word)
    return word2idx, idx2word


def encode(lines, word2idx):
    ids = []
    for words in lines:
        ids.extend(word2idx.get(word, 0) for word in words + ["<eos>"])
    return torch.tensor(ids, dtype=torch.long)


def batchify(data, bsz):
    nbatch = data.size(0) // bsz
    data = data.narrow(0, 0, nbatch * bsz)
    return data.view(bsz, -1).t().contiguous()


def get_batch(source, i, seq_len):
    length = min(seq_len, len(source) - 1 - i)
    data = source[i:i + length]
    target = source[i + 1:i + 1 + length].reshape(-1)
    return data, target


# ----------------------------- модель -----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=512):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(1))

    def forward(self, x):
        return self.dropout(x + self.pe[:x.size(0)])


class TransformerLM(nn.Module):
    def __init__(self, ntoken, d_model, nhead, dim_ff, nlayers, dropout):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(ntoken, d_model)
        self.pos = PositionalEncoding(d_model, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=nlayers,
                                             enable_nested_tensor=False)
        self.fc = nn.Linear(d_model, ntoken)
        nn.init.uniform_(self.emb.weight, -0.1, 0.1)
        nn.init.zeros_(self.fc.bias)
        nn.init.uniform_(self.fc.weight, -0.1, 0.1)

    def forward(self, x, mask=None):
        x = self.emb(x) * math.sqrt(self.d_model)
        x = self.pos(x)
        x = self.encoder(x, mask=mask)
        return F.log_softmax(self.fc(x), dim=-1)


def causal_mask(size):
    return torch.triu(torch.full((size, size), float("-inf")),
                      diagonal=1)


# ----------------------------- обучение -----------------------------
def evaluate(model, data, seq_len, criterion):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for i in range(0, data.size(0) - 1, seq_len):
            x, y = get_batch(data, i, seq_len)
            out = model(x, causal_mask(len(x)))
            loss = criterion(out.reshape(-1, out.size(-1)), y)
            total += loss.item() * y.numel()
            count += y.numel()
    return total / count


def train_model(train_data, val_data, nhead, seq_len, epochs=EPOCHS,
                tag=""):
    model = TransformerLM(len(vocab), D_MODEL, nhead, DIM_FF,
                          N_LAYERS, DROPOUT).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.NLLLoss()
    history = {"train": [], "val": []}
    best_loss = float("inf")
    best_state = None
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for i in range(0, train_data.size(0) - 1, seq_len):
            x, y = get_batch(train_data, i, seq_len)
            opt.zero_grad()
            out = model(x, causal_mask(len(x)))
            loss = criterion(out.reshape(-1, out.size(-1)), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * y.numel()
            count += y.numel()

        train_loss = total / count
        val_loss = evaluate(model, val_data, seq_len, criterion)
        history["train"].append(train_loss)
        history["val"].append(val_loss)
        print(f"{tag:>18s} | эпоха {epoch:2d}/{epochs} | "
              f"train {train_loss:.4f} | val {val_loss:.4f} | "
              f"ppl {math.exp(val_loss):7.1f} | {time.time() - start:5.1f} c")

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, history, time.time() - start, best_loss


# ----------------------------- генерация -----------------------------
def generate(model, prompt, n_words=70, temperature=1.0, seed=7):
    model.eval()
    torch.manual_seed(seed)
    ids = [vocab.get(w, 0) for w in prompt.split()]
    x = torch.tensor(ids, dtype=torch.long).view(-1, 1)
    words = []
    with torch.no_grad():
        for _ in range(n_words):
            out = model(x, causal_mask(len(x)))[-1, 0]
            probs = (out / temperature).exp()
            idx = torch.multinomial(probs, 1).item()
            x = torch.cat([x, torch.tensor([[idx]])])
            words.append(idx2word[idx])
    text = " ".join(words)
    text = text.replace(" <eos>", ". ").replace("<eos>", ". ")
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = text.strip()
    return text[:1].upper() + text[1:]


def show_text(title, text):
    print(f"\n--- {title} ---")
    print(text)


# ----------------------------- рисунки -----------------------------
def plot_curves(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, hist in histories.items():
        epochs = range(1, len(hist["train"]) + 1)
        axes[0].plot(epochs, hist["train"], label=name)
        axes[1].plot(epochs, hist["val"], label=name)
    for ax, title in zip(axes, ["Ошибка на обучении", "Ошибка на валидации"]):
        ax.set_xlabel("эпоха")
        ax.set_ylabel("cross-entropy")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bars(values, path, xlabel, title):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    keys = sorted(values.keys())
    ax.bar([str(k) for k in keys], [values[k] for k in keys],
           color="tab:gray")
    for i, k in enumerate(keys):
        ax.text(i, values[k], f"{values[k]:.1f}", ha="center",
                va="bottom", fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("perplexity на валидации")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------- основной сценарий -----------------------------
def main():
    lines = read_lines(TEXT_FILE)
    cut = int(0.9 * len(lines))
    train_lines, val_lines = lines[:cut], lines[cut:]

    global vocab, idx2word
    vocab, idx2word = build_vocab(train_lines)
    train_data = batchify(encode(train_lines, vocab), BATCH)
    val_data = batchify(encode(val_lines, vocab), BATCH)

    print(f"Строк: {len(lines)}, обучающих: {len(train_lines)}, "
          f"валидационных: {len(val_lines)}")
    print(f"Слов в словаре: {len(vocab)}")
    print(f"Токенов в обучении: {train_data.numel()}, "
          f"в валидации: {val_data.numel()}")

    # базовая модель и влияние числа головок
    heads_results = {}
    histories = {}
    samples = {}
    models = {}
    for nhead in [1, 2, 4]:
        tag = f"heads={nhead}"
        model, hist, spent, val_loss = train_model(
            train_data, val_data, nhead=nhead, seq_len=32, tag=tag)
        ppl = math.exp(val_loss)
        heads_results[nhead] = ppl
        histories[tag] = hist
        models[nhead] = model
        samples[nhead] = generate(model, "the", temperature=1.0)
        print(f"ИТОГ {tag}: val loss {val_loss:.4f}, ppl {ppl:.1f}, "
              f"время {spent:.1f} с")
        show_text(f"{tag}, T=1.0", samples[seq_len])

    best_head = min(heads_results, key=heads_results.get)
    print(f"\nЛучшее число головок: {best_head}")

    # влияние длины контекста
    # для 32 используем уже обученную лучшую модель, чтобы не учить её дважды
    context_results = {32: heads_results[best_head]}
    context_histories = {f"ctx=32": histories[f"heads={best_head}"]}
    models = {32: models[best_head]}
    for seq_len in [16, 64]:
        tag = f"ctx={seq_len}"
        model, hist, spent, val_loss = train_model(
            train_data, val_data, nhead=best_head, seq_len=seq_len, tag=tag)
        ppl = math.exp(val_loss)
        context_results[seq_len] = ppl
        context_histories[tag] = hist
        models[seq_len] = model
        samples[seq_len] = generate(model, "the", temperature=1.0)
        print(f"ИТОГ {tag}: val loss {val_loss:.4f}, ppl {ppl:.1f}, "
              f"время {spent:.1f} с")
        show_text(f"{tag}, T=1.0", samples[seq_len])

    best_context = min(context_results, key=context_results.get)
    model = models[best_context]
    print(f"\nЛучшая длина контекста: {best_context}")

    # температура на лучшей модели
    print("\nГенерация при разной температуре")
    temperature_samples = {}
    for temp in [0.5, 0.8, 1.0, 1.3]:
        text = generate(model, "the", temperature=temp, seed=7)
        temperature_samples[temp] = text
        show_text(f"температура {temp}", text)

    plot_curves(histories, FIG / "fig1_heads_curves.png")
    plot_bars(heads_results, FIG / "fig2_heads_ppl.png",
              "число головок", "Влияние числа головок")
    plot_curves(context_histories, FIG / "fig3_context_curves.png")
    plot_bars(context_results, FIG / "fig4_context_ppl.png",
              "длина контекста", "Влияние длины контекста")

    print("\nСводка по головкам (perplexity):")
    for k, v in heads_results.items():
        print(f"  {k}: {v:.1f}")
    print("Сводка по контексту (perplexity):")
    for k, v in context_results.items():
        print(f"  {k}: {v:.1f}")


if __name__ == "__main__":
    main()
