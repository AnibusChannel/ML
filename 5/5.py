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

from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score

# чтобы русский текст нормально печатался в консоли Windows
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# ----------------------------- настройки -----------------------------
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE = Path(__file__).resolve().parent
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)

# Food101 занимает около 5 ГБ, поэтому держим её отдельно от папки проекта
DATA_ROOT = Path.home() / "datasets"

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 15
LR = 2e-3
CLASS_NAMES = ["pizza", "sushi"]
CLASS_NAMES_RU = ["пицца", "суши"]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


# ----------------------------- данные -----------------------------
class TwoClasses(Dataset):
    """Оставляет в Food101 два класса и перенумеровывает метки в 0 и 1."""

    def __init__(self, base_dataset, indices, label_map):
        self.base = base_dataset
        self.indices = indices
        self.label_map = label_map

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        image, label = self.base[self.indices[i]]
        return image, self.label_map[label]


def make_dataset(split):
    food = datasets.Food101(root=str(DATA_ROOT), split=split,
                            download=True, transform=transform)
    labels = np.array(food._labels)
    keep = [food.class_to_idx[name] for name in CLASS_NAMES]
    label_map = {keep[0]: 0, keep[1]: 1}
    mask = np.isin(labels, keep)
    indices = np.where(mask)[0]
    return TwoClasses(food, indices, label_map)


def to_tensors(dataset):
    """Один раз читает все картинки в память: так эпохи идут заметно быстрее."""
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    xs, ys = [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
    return TensorDataset(torch.cat(xs), torch.cat(ys))


def make_loaders():
    train_set = make_dataset("train")
    test_set = make_dataset("test")
    print(f"Классы: {CLASS_NAMES}")
    print(f"Обучающих изображений: {len(train_set)}, тестовых: {len(test_set)}")
    print("Читаю изображения в память...")
    train_data = to_tensors(train_set)
    test_data = to_tensors(test_set)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=64, shuffle=False)
    return train_loader, test_loader


# ----------------------------- сети -----------------------------
class FoodCNN(nn.Module):
    """4 свёрточных слоя по k ядер, пулинг 3x3, затем персептрон."""

    def __init__(self, kernels=16, n_classes=2):
        super().__init__()
        k = kernels

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.ReLU(),
            )

        # 64 -> 21 -> 7 после двух пулингов 3x3
        self.features = nn.Sequential(
            block(3, k), block(k, k), nn.MaxPool2d(3),
            block(k, k), block(k, k), nn.MaxPool2d(3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(k * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResBlock(nn.Module):
    """Два свёрточных слоя, выход которых суммируется со входом блока."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c_out, c_out, kernel_size=3, padding=1)
        # если число каналов меняется, вход приводим свёрткой 1x1
        self.skip = (nn.Conv2d(c_in, c_out, kernel_size=1)
                     if c_in != c_out else nn.Identity())

    def forward(self, x):
        y = F.relu(self.conv1(x))
        y = self.conv2(y)
        return F.relu(y + self.skip(x))


class FoodResNet(nn.Module):
    """Та же сеть, но остаточная: сложение через каждые два слоя."""

    def __init__(self, kernels=16, n_classes=2):
        super().__init__()
        k = kernels
        self.features = nn.Sequential(
            ResBlock(3, k), nn.MaxPool2d(3),
            ResBlock(k, k), nn.MaxPool2d(3),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(k * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------- обучение -----------------------------
def accuracy(model, loader):
    model.eval()
    y_true, y_pred = [], []
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for x, y in loader:
            out = model(x)
            loss_sum += criterion(out, y).item() * len(y)
            y_true += y.tolist()
            y_pred += out.argmax(1).tolist()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    return loss_sum / len(y_true), acc, prec, rec


def train_model(model, train_loader, test_loader, epochs=EPOCHS,
                noise_std=0.0, title=""):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    history = {"train_loss": [], "test_loss": [], "test_acc": [],
               "epoch_time": []}

    total_start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        ep_start = time.time()
        loss_sum = 0.0
        n_seen = 0
        for x, y in train_loader:
            if noise_std > 0:
                x = x + noise_std * torch.randn_like(x)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            n_seen += len(y)

        train_loss = loss_sum / n_seen
        test_loss, test_acc, _, _ = accuracy(model, test_loader)
        ep_time = time.time() - ep_start

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        history["epoch_time"].append(ep_time)

        print(f"{title:>14s} | эпоха {epoch:2d}/{epochs} | "
              f"train loss {train_loss:.4f} | test loss {test_loss:.4f} | "
              f"test acc {test_acc:.4f} | {ep_time:5.1f} с")

    history["total_time"] = time.time() - total_start
    return history


def epochs_to(history, threshold):
    for i, acc in enumerate(history["test_acc"], start=1):
        if acc >= threshold:
            return i
    return None


def summarize(name, model, history, test_loader):
    test_loss, acc, prec, rec = accuracy(model, test_loader)
    row = {
        "name": name,
        "params": count_parameters(model),
        "time": history["total_time"],
        "epoch_time": np.mean(history["epoch_time"]),
        "loss": test_loss,
        "acc": acc,
        "prec": prec,
        "rec": rec,
        "best_acc": max(history["test_acc"]),
        "ep80": epochs_to(history, 0.80),
    }
    print(f"ИТОГ {name}: параметров {row['params']}, время {row['time']:.1f} с, "
          f"test loss {row['loss']:.4f}, acc {row['acc']:.4f}, "
          f"prec {row['prec']:.4f}, rec {row['rec']:.4f}, "
          f"лучшая acc {row['best_acc']:.4f}")
    return row


# ----------------------------- рисунки -----------------------------
def denormalize(image):
    return (image * 0.5 + 0.5).clamp(0, 1)


def example_batch(dataset, size=64):
    """Случайный батч, в котором заведомо есть оба класса."""
    loader = DataLoader(dataset, batch_size=size, shuffle=True)
    return next(iter(loader))


def show_examples(test_set):
    x, y = example_batch(test_set)
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
    for row in range(2):
        idx = (y == row).nonzero(as_tuple=True)[0][:4]
        for col, i in enumerate(idx):
            ax = axes[row][col]
            ax.imshow(denormalize(x[i]).permute(1, 2, 0))
            ax.set_title(CLASS_NAMES_RU[row])
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "fig1_examples.png", dpi=150)
    plt.close(fig)


def plot_curves(history, path, title, extra=None):
    epochs = np.arange(1, len(history["test_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history["train_loss"], "o-", label="обучение")
    axes[0].plot(epochs, history["test_loss"], "s-", label="тест")
    if extra is not None:
        axes[0].plot(epochs, extra["train_loss"], "--", label="обучение, базовая")
        axes[0].plot(epochs, extra["test_loss"], "--", label="тест, базовая")
    axes[0].set_xlabel("эпоха")
    axes[0].set_ylabel("ошибка (cross-entropy)")
    axes[0].set_title("Ошибка")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["test_acc"], "o-", label="остаточная")
    if extra is not None:
        axes[1].plot(epochs, extra["test_acc"], "--", label="базовая")
        axes[1].legend(fontsize=8)
    axes[1].set_xlabel("эпоха")
    axes[1].set_ylabel("accuracy на тесте")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Точность")
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_kernels(histories, rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for k in [8, 16, 32, 64]:
        h = histories[k]
        ep = np.arange(1, len(h["test_acc"]) + 1)
        axes[0].plot(ep, h["test_loss"], label=f"{k} ядер")
        axes[1].plot(ep, h["test_acc"], label=f"{k} ядер")
    axes[0].set_xlabel("эпоха")
    axes[0].set_ylabel("ошибка на тесте")
    axes[0].set_title("Тестовая ошибка")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_xlabel("эпоха")
    axes[1].set_ylabel("accuracy на тесте")
    axes[1].set_title("Тестовая точность")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    ks = [8, 16, 32, 64]
    axes[2].bar([str(k) for k in ks], [rows[k]["time"] for k in ks],
                color="tab:gray")
    for i, k in enumerate(ks):
        axes[2].text(i, rows[k]["time"], f"{rows[k]['time']:.0f}",
                     ha="center", va="bottom", fontsize=8)
    axes[2].set_xlabel("число ядер на слое")
    axes[2].set_ylabel("время обучения, с")
    axes[2].set_title("Полное время обучения")
    axes[2].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_noise(x, noise_std, histories, path):
    noisy = x + noise_std * torch.randn_like(x)
    fig = plt.figure(figsize=(11, 8))
    grid = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.7])

    for i in range(4):
        for row, (img, name) in enumerate([(x, "без шума"),
                                          (noisy, f"шум, σ = {noise_std}")]):
            ax = fig.add_subplot(grid[row, i])
            ax.imshow(denormalize(img[i]).permute(1, 2, 0).clamp(0, 1))
            ax.set_title(name, fontsize=9)
            ax.axis("off")

    for j, key in enumerate(["test_loss", "test_acc"]):
        ax = fig.add_subplot(grid[2, 2 * j:2 * j + 2])
        for name, h in histories.items():
            ep = np.arange(1, len(h[key]) + 1)
            ax.plot(ep, h[key], "o-" if name == "с шумом" else "s--",
                    label=name)
        ax.set_xlabel("эпоха")
        ax.set_ylabel("ошибка" if key == "test_loss" else "accuracy")
        if key == "test_acc":
            ax.set_ylim(0.5, 1.0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


class NoisyWrapper(Dataset):
    """Тестовая выборка, к изображениям которой добавлен шум."""

    def __init__(self, base, noise_std):
        self.base = base
        self.noise_std = noise_std

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x + self.noise_std * torch.randn_like(x), y


# ----------------------------- основной сценарий -----------------------------
def main():
    print("Загрузка Food101 (при первом запуске скачивается ~5 ГБ)...")
    train_loader, test_loader = make_loaders()
    show_examples(test_loader.dataset)

    # ---------- задание 3-4: базовая сеть ----------
    print("\nБазовая сеть, 16 ядер на слой")
    base_model = FoodCNN(kernels=16)
    print(f"Всего параметров: {count_parameters(base_model)}")
    base_hist = train_model(base_model, train_loader, test_loader,
                            title="16 ядер")
    base_row = summarize("16 ядер", base_model, base_hist, test_loader)
    plot_curves(base_hist, FIG / "fig2_base_curves.png",
                "Базовая сеть (4 свёрточных слоя, 16 ядер)")

    # ---------- задание 5: число ядер ----------
    print("\nЗадание 5. Число ядер: 8, 32, 64")
    histories = {16: base_hist}
    rows = {16: base_row}
    for k in [8, 32, 64]:
        model = FoodCNN(kernels=k)
        hist = train_model(model, train_loader, test_loader,
                           title=f"{k} ядер")
        rows[k] = summarize(f"{k} ядер", model, hist, test_loader)
        histories[k] = hist
    plot_kernels(histories, rows, FIG / "fig3_kernels.png")

    # ---------- задание 6: остаточная сеть ----------
    print("\nЗадание 6. Остаточная сеть")
    res_model = FoodResNet(kernels=16)
    print(f"Всего параметров: {count_parameters(res_model)}")
    res_hist = train_model(res_model, train_loader, test_loader,
                           title="остаточная")
    res_row = summarize("остаточная", res_model, res_hist, test_loader)
    plot_curves(res_hist, FIG / "fig4_residual.png",
                "Остаточная сеть (16 ядер)",
                extra=base_hist)

    # ---------- задание 7: шум ----------
    print("\nЗадание 7. Шум во входных данных")
    NOISE = 0.2
    noise_model = FoodCNN(kernels=16)
    noise_hist = train_model(noise_model, train_loader, test_loader,
                             noise_std=NOISE, title="с шумом")
    noise_row = summarize("шум", noise_model, noise_hist, test_loader)
    noisy_test = DataLoader(NoisyWrapper(test_loader.dataset, NOISE),
                            batch_size=64, shuffle=False)
    _, acc_noisy, _, _ = accuracy(noise_model, noisy_test)
    print(f"Точность модели с шумом на зашумлённом тесте: {acc_noisy:.4f}")
    plot_noise(example_batch(test_loader.dataset)[0], NOISE,
               {"без шума": base_hist, "с шумом": noise_hist},
               FIG / "fig5_noise.png")

    # ---------- сводная таблица ----------
    print("\nСводная таблица")
    print(f"{'модель':<14}{'пар.':>8}{'время, с':>10}{'эпоха, с':>10}"
          f"{'loss':>8}{'acc':>8}{'prec':>8}{'rec':>8}{'эпох до 0.8':>13}")
    all_rows = [base_row, rows[8], rows[32], rows[64], res_row, noise_row]
    for r in all_rows:
        ep80 = r["ep80"] if r["ep80"] is not None else "-"
        print(f"{r['name']:<14}{r['params']:>8}{r['time']:>10.1f}"
              f"{r['epoch_time']:>10.2f}{r['loss']:>8.4f}{r['acc']:>8.4f}"
              f"{r['prec']:>8.4f}{r['rec']:>8.4f}{str(ep80):>13}")

    print("\nГотово. Графики в", FIG)


if __name__ == "__main__":
    main()
