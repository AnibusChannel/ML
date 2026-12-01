import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torchvision import datasets, transforms

sys.stdout.reconfigure(encoding="utf-8")

# ----------------------------- параметры -----------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)

DATA = Path.home() / "datasets"
CLASSES = ["airplanes", "Motorbikes"]

IMG = 64
BATCH = 64
EPOCHS = 30
LR = 1e-3
NOISE_LEVELS = [0.03, 0.10, 0.20]


# ----------------------------- данные -----------------------------
def load_data():
    tf = transforms.Compose([
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
    ])
    ds = datasets.Caltech101(root=str(DATA), download=True, transform=tf)
    labels = np.array(ds.y)

    keep = [ds.categories.index(name) for name in CLASSES]
    idx = np.where(np.isin(labels, keep))[0]
    train_idx, test_idx = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=labels[idx])

    def collect(indices):
        xs, ys = [], []
        for i in indices:
            x, y = ds[i]
            xs.append(x)
            ys.append(y)
        return torch.stack(xs), torch.tensor(ys)

    train_x, train_y = collect(train_idx)
    test_x, test_y = collect(test_idx)
    print("Классы:", CLASSES)
    print("Обучающих изображений:", len(train_x),
          "тестовых:", len(test_x))
    return train_x, train_y, test_x, test_y, keep


# ----------------------------- сеть -----------------------------
class Autoencoder(nn.Module):
    """Кодировщик 2 слоя, декодировщик 2 слоя."""

    def __init__(self, latent=30):
        super().__init__()
        self.latent = latent
        self.encoder = nn.Sequential(
            nn.Linear(3 * IMG * IMG, 256),
            nn.ReLU(),
            nn.Linear(256, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, 256),
            nn.ReLU(),
            nn.Linear(256, 3 * IMG * IMG),
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.encoder(x.flatten(1))

    def decode(self, z):
        return self.decoder(z).view(-1, 3, IMG, IMG)

    def forward(self, x):
        return self.decode(self.encode(x))


def mse_loss(model, inputs, targets):
    model.eval()
    with torch.no_grad():
        out = model(inputs)
        return nn.functional.mse_loss(out, targets).item()


def psnr(mse):
    return -10 * np.log10(mse)


def train_model(train_x, test_x, latent=30, noise=0.0, tag=""):
    model = Autoencoder(latent)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train": [], "test": []}

    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(train_x))
        total = 0.0
        for i in range(0, len(train_x), BATCH):
            clean = train_x[order[i:i + BATCH]]
            noisy = clean
            if noise > 0:
                noisy = (clean + noise * torch.randn_like(clean)).clamp(0, 1)
            opt.zero_grad()
            out = model(noisy)
            loss = nn.functional.mse_loss(out, clean)
            loss.backward()
            opt.step()
            total += loss.item() * len(clean)

        history["train"].append(total / len(train_x))
        history["test"].append(mse_loss(model, test_x, test_x))
        print(f"{tag:>10s} эпоха {epoch:2d}/{EPOCHS}: "
              f"train {history['train'][-1]:.4f}  "
              f"test {history['test'][-1]:.4f}  "
              f"({time.time() - start:.1f} c)")

    return model, history, time.time() - start


def make_noisy(x, sigma):
    gen = torch.Generator().manual_seed(123)
    noise = torch.randn(x.shape, generator=gen) * sigma
    return (x + noise).clamp(0, 1)


def evaluate(model, test_x, noisy_tests):
    result = {"clean": mse_loss(model, test_x, test_x)}
    for sigma in NOISE_LEVELS:
        noisy = noisy_tests[sigma]
        result[sigma] = mse_loss(model, noisy, test_x)
    return result


# ----------------------------- рисунки -----------------------------
def show_examples(train_x, train_y, keep):
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
    for row, cls in enumerate(keep):
        idx = (train_y == cls).nonzero(as_tuple=True)[0][:4]
        for col, i in enumerate(idx):
            ax = axes[row][col]
            ax.imshow(train_x[i].permute(1, 2, 0), vmin=0, vmax=1)
            ax.set_title(CLASSES[row])
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_examples.png", dpi=150)
    plt.close(fig)


def plot_base(model, history, test_x):
    fig = plt.figure(figsize=(12, 7))
    grid = fig.add_gridspec(3, 8, height_ratios=[1.3, 1, 1])

    ax = fig.add_subplot(grid[0, :])
    epochs = range(1, len(history["train"]) + 1)
    ax.plot(epochs, history["train"], label="обучение")
    ax.plot(epochs, history["test"], label="тест")
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE")
    ax.set_title("Ошибка восстановления")
    ax.grid(alpha=0.3)
    ax.legend()

    with torch.no_grad():
        out = model(test_x[:8])
    for i in range(8):
        ax1 = fig.add_subplot(grid[1, i])
        ax1.imshow(test_x[i].permute(1, 2, 0), vmin=0, vmax=1)
        ax1.axis("off")
        ax2 = fig.add_subplot(grid[2, i])
        ax2.imshow(out[i].permute(1, 2, 0), vmin=0, vmax=1)
        ax2.axis("off")
    fig.text(0.01, 0.37, "исходные", rotation=90, va="center", fontsize=9)
    fig.text(0.01, 0.13, "восстановленные", rotation=90, va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_base.png", dpi=150)
    plt.close(fig)


def plot_latent(results):
    sizes = list(results.keys())
    mse = [results[s]["mse"] for s in sizes]

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot(sizes, mse, "o-")
    axes[0].set_xlabel("число признаков")
    axes[0].set_ylabel("MSE на тесте")
    axes[0].set_title("Ошибка восстановления")
    axes[0].grid(alpha=0.3)

    params = [results[s]["params"] / 1e6 for s in sizes]
    axes[1].bar([str(s) for s in sizes], params, color="tab:gray")
    for i, value in enumerate(params):
        axes[1].text(i, value, f"{value:.2f}", ha="center", va="bottom",
                     fontsize=9)
    axes[1].set_ylim(6.0, 6.6)
    axes[1].set_xlabel("число признаков")
    axes[1].set_ylabel("млн параметров")
    axes[1].set_title("Размер сети")
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_latent.png", dpi=150)
    plt.close(fig)


def plot_noise(test_x, histories):
    fig = plt.figure(figsize=(11, 6))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.5])

    image = test_x[0]
    images = [image] + [make_noisy(image.unsqueeze(0), s)[0]
                        for s in NOISE_LEVELS]
    titles = ["без шума"] + [f"шум σ={s}" for s in NOISE_LEVELS]
    for i in range(4):
        ax = fig.add_subplot(grid[0, i])
        ax.imshow(images[i].permute(1, 2, 0).clamp(0, 1), vmin=0, vmax=1)
        ax.set_title(titles[i], fontsize=9)
        ax.axis("off")

    ax = fig.add_subplot(grid[1, :])
    for name, hist in histories.items():
        ax.plot(range(1, len(hist["test"]) + 1), hist["test"], label=name)
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE на чистом тесте")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "fig4_noise.png", dpi=150)
    plt.close(fig)


def show_interpolation(model, test_x, test_y, keep):
    model.eval()
    alphas = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]

    fig, axes = plt.subplots(2, 8, figsize=(13, 4.2))
    for row, cls in enumerate(keep):
        idx = (test_y == cls).nonzero(as_tuple=True)[0]
        img1, img2 = test_x[idx[0]], test_x[idx[1]]

        with torch.no_grad():
            z = model.encode(torch.stack([img1, img2]))
            zs = torch.stack([a * z[0] + (1 - a) * z[1] for a in alphas])
            recs = model.decode(zs)

        for ax in axes[row]:
            ax.axis("off")
        axes[row][0].imshow(img1.permute(1, 2, 0), vmin=0, vmax=1)
        axes[row][0].set_title(f"{CLASSES[row]}, исходное 1", fontsize=8)
        for j, (rec, a) in enumerate(zip(recs, alphas)):
            axes[row][j + 1].imshow(rec.permute(1, 2, 0).clamp(0, 1),
                                    vmin=0, vmax=1)
            axes[row][j + 1].set_title(f"α={a:.1f}", fontsize=8)
        axes[row][7].imshow(img2.permute(1, 2, 0), vmin=0, vmax=1)
        axes[row][7].set_title(f"{CLASSES[row]}, исходное 2", fontsize=8)

    fig.tight_layout(h_pad=1.5)
    fig.savefig(FIG / "fig5_interp.png", dpi=150)
    plt.close(fig)


# ----------------------------- основной сценарий -----------------------------
def main():
    train_x, train_y, test_x, test_y, keep = load_data()
    show_examples(train_x, train_y, keep)

    noisy_tests = {s: make_noisy(test_x, s) for s in NOISE_LEVELS}

    # задание 4: базовая модель, 30 признаков
    base, base_hist, base_time = train_model(
        train_x, test_x, latent=30, tag="30")
    base_mse = mse_loss(base, test_x, test_x)
    print(f"\nБазовая модель: MSE={base_mse:.4f}, "
          f"PSNR={psnr(base_mse):.2f} дБ, время {base_time:.1f} с")
    plot_base(base, base_hist, test_x)

    # задание 5: 30, 60, 120 признаков
    results = {30: {"model": base, "hist": base_hist, "time": base_time}}
    for latent in [60, 120]:
        model, hist, spent = train_model(
            train_x, test_x, latent=latent, tag=str(latent))
        results[latent] = {"model": model, "hist": hist, "time": spent}

    for latent, res in results.items():
        mse = mse_loss(res["model"], test_x, test_x)
        res["mse"] = mse
        res["psnr"] = psnr(mse)
        res["params"] = sum(p.numel() for p in res["model"].parameters())
    plot_latent(results)

    # задание 6: шум
    noise_results = {}
    noise_histories = {"без шума": base_hist}
    for sigma in NOISE_LEVELS:
        model, hist, spent = train_model(
            train_x, test_x, latent=30, noise=sigma, tag=f"σ={sigma}")
        noise_results[sigma] = {
            "model": model, "hist": hist, "time": spent,
            "mse": evaluate(model, test_x, noisy_tests),
        }
        noise_histories[f"σ={sigma}"] = hist
    plot_noise(test_x, noise_histories)
    base_noisy = evaluate(base, test_x, noisy_tests)

    # задание 7: интерполяция
    show_interpolation(results[120]["model"], test_x, test_y, keep)

    # сводные таблицы
    print("\nЗадание 5, число признаков")
    print(f"{'признаков':>9}{'параметров':>12}{'время, с':>10}"
          f"{'MSE':>8}{'PSNR':>8}{'эпох до 0.02':>14}")
    for latent, res in results.items():
        ep = next((i + 1 for i, v in enumerate(res["hist"]["test"])
                   if v < 0.02), "-")
        print(f"{latent:>9}{res['params']:>12}{res['time']:>10.1f}"
              f"{res['mse']:>8.4f}{res['psnr']:>8.2f}{str(ep):>14}")

    print("\nЗадание 6, шум")
    print(f"{'модель':>10}{'время, с':>10}{'чистый':>9}"
          + "".join(f"{'σ=' + str(s):>9}" for s in NOISE_LEVELS))
    row = f"{'без шума':>10}{base_time:>10.1f}{base_noisy['clean']:>9.4f}"
    row += "".join(f"{base_noisy[s]:>9.4f}" for s in NOISE_LEVELS)
    print(row)
    for sigma, res in noise_results.items():
        row = f"{'σ=' + str(sigma):>10}{res['time']:>10.1f}"
        row += f"{res['mse']['clean']:>9.4f}"
        row += "".join(f"{res['mse'][s]:>9.4f}" for s in NOISE_LEVELS)
        print(row)

    print("\nГотово, графики в", FIG)


if __name__ == "__main__":
    main()
