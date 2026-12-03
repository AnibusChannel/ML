import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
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

R = 2.0          # большой радиус тора
r = 0.6          # малый радиус
STEPS = 4000     # шагов обучения на каждую половину
BATCH = 256
LR = 2e-4


# ----------------------------- данные -----------------------------
def torus_half(n, upper=True):
    """Точки на верхней или нижней половине тора."""
    theta = torch.rand(n) * 2 * math.pi
    if upper:
        phi = torch.rand(n) * math.pi
    else:
        phi = math.pi + torch.rand(n) * math.pi
    x = (R + r * torch.cos(phi)) * torch.cos(theta)
    y = (R + r * torch.cos(phi)) * torch.sin(theta)
    z = r * torch.sin(phi)
    return torch.stack([x, y, z], dim=1)


def surface_error(points):
    """Расстояние от точки до поверхности тора (без модуля)."""
    points = points * 3.0
    rho = torch.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
    dist = torch.sqrt((rho - R) ** 2 + points[:, 2] ** 2)
    return (dist - r).abs()


# ----------------------------- сети -----------------------------
class Generator(nn.Module):
    def __init__(self, z_dim=4, hidden=128, layers=2, dropout=0.0):
        super().__init__()
        modules = [nn.Linear(z_dim, hidden), nn.ReLU()]
        for _ in range(layers - 1):
            modules += [nn.Linear(hidden, hidden), nn.ReLU()]
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
        modules.append(nn.Linear(hidden, 3))
        self.net = nn.Sequential(*modules)

    def forward(self, z):
        return torch.tanh(self.net(z))


class Discriminator(nn.Module):
    def __init__(self, hidden=128, layers=2, dropout=0.0):
        super().__init__()
        modules = [nn.Linear(3, hidden), nn.LeakyReLU(0.2)]
        for _ in range(layers - 1):
            modules += [nn.Linear(hidden, hidden), nn.LeakyReLU(0.2)]
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
        modules.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x)


# ----------------------------- обучение -----------------------------
def train_half(upper, z_dim, hidden, layers, dropout, steps=STEPS, seed=SEED):
    torch.manual_seed(seed)
    G = Generator(z_dim, hidden, layers, dropout)
    D = Discriminator(hidden, layers, dropout)
    opt_g = torch.optim.Adam(G.parameters(), lr=LR, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=LR, betas=(0.5, 0.999))
    loss_fn = nn.MSELoss()
    history = {"step": [], "error": [], "d_loss": [], "g_loss": []}
    start = time.time()

    for step in range(1, steps + 1):
        real = torus_half(BATCH, upper) / 3.0
        z = torch.randn(BATCH, z_dim)
        fake = G(z)

        opt_d.zero_grad()
        loss_d = (loss_fn(D(real), torch.ones(BATCH, 1))
                  + loss_fn(D(fake.detach()), torch.zeros(BATCH, 1)))
        loss_d.backward()
        opt_d.step()

        opt_g.zero_grad()
        loss_g = loss_fn(D(fake), torch.ones(BATCH, 1))
        loss_g.backward()
        opt_g.step()

        if step % 250 == 0:
            G.eval()
            with torch.no_grad():
                points = G(torch.randn(1000, z_dim))
                error = surface_error(points).mean().item()
            G.train()
            history["step"].append(step)
            history["error"].append(error)
            history["d_loss"].append(loss_d.item())
            history["g_loss"].append(loss_g.item())

    return G, history, time.time() - start


def train_pair(z_dim, hidden, layers, dropout, steps=STEPS, seed=SEED):
    up, hist_up, t_up = train_half(True, z_dim, hidden, layers,
                                   dropout, steps, seed)
    low, hist_low, t_low = train_half(False, z_dim, hidden, layers,
                                      dropout, steps, seed + 1)
    return {"up": up, "low": low}, hist_up, hist_low, t_up + t_low


def evaluate(models, n=2000):
    models["up"].eval()
    models["low"].eval()
    with torch.no_grad():
        up = models["up"](torch.randn(n, models["up"].net[0].in_features)) * 3
        low = models["low"](torch.randn(n, models["low"].net[0].in_features)) * 3
    err_up = surface_error(up / 3)
    err_low = surface_error(low / 3)
    err_all = torch.cat([err_up, err_low])
    return {
        "mean": err_all.mean().item(),
        "median": err_all.median().item(),
        "p95": torch.quantile(err_all, 0.95).item(),
        "mean_up": err_up.mean().item(),
        "mean_low": err_low.mean().item(),
        "sign_plus": (torch.cat([up[:, 2], low[:, 2]]) > 0).float().mean().item(),
    }


def run_config(name, z_dim, hidden, layers, dropout):
    models, hist_up, hist_low, spent = train_pair(
        z_dim, hidden, layers, dropout)
    metrics = evaluate(models)
    print(f"{name:>22s} | err {metrics['mean']:.4f} "
          f"({metrics['mean'] / r:.2%} r) | median {metrics['median']:.4f} "
          f"| p95 {metrics['p95']:.4f} | z+ {metrics['sign_plus']:.2f} "
          f"| {spent:.1f} c")
    return models, hist_up, hist_low, metrics, spent


# ----------------------------- рисунки -----------------------------
def plot_real_and_generated(models, path):
    real = torus_half(2000, True)
    real_low = torus_half(2000, False)
    real = torch.cat([real, real_low])
    with torch.no_grad():
        z_dim = models["up"].net[0].in_features
        up = models["up"](torch.randn(2000, z_dim)) * 3
        low = models["low"](torch.randn(2000, z_dim)) * 3
    fake = torch.cat([up, low])

    fig = plt.figure(figsize=(11, 5))
    for i, (points, title) in enumerate([(real, "Настоящий тор"),
                                        (fake, "Сгенерированные точки")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2],
                   c=points[:, 2], cmap="coolwarm", s=2, alpha=0.5)
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
        ax.set_zlim(-3, 3)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_title(title)
        ax.view_init(elev=20, azim=35)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_learning(hist_up, hist_low, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(hist_up["step"], hist_up["error"], label="верхняя половина")
    axes[0].plot(hist_low["step"], hist_low["error"], label="нижняя половина")
    axes[0].set_xlabel("шаг обучения")
    axes[0].set_ylabel("среднее отклонение от тора")
    axes[0].set_title("Ошибка генератора")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(hist_up["step"], hist_up["d_loss"], label="D, верх")
    axes[1].plot(hist_up["step"], hist_up["g_loss"], label="G, верх")
    axes[1].set_xlabel("шаг обучения")
    axes[1].set_ylabel("MSE")
    axes[1].set_title("Функции потерь")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_experiments(latent, arch, dropout, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    for ax, data, xlabel, title in [
            (axes[0], latent, "число скрытых параметров", "Латентное пространство"),
            (axes[1], arch, "архитектура", "Архитектура"),
            (axes[2], dropout, "dropout", "Dropout")]:
        keys = list(data.keys())
        values = [data[k] / r * 100 for k in keys]
        ax.bar([str(k) for k in keys], values, color="tab:gray")
        for i, value in enumerate(values):
            ax.text(i, value, f"{value:.1f}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("средняя ошибка, % от r")
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------- основной сценарий -----------------------------
def main():
    results = {}
    histories = {}

    # базовая модель
    base, hist_up, hist_low, base_metrics, base_time = run_config(
        "базовая", 4, 128, 2, 0.0)
    results["базовая"] = base_metrics
    histories["base"] = (hist_up, hist_low)
    plot_real_and_generated(base, FIG / "fig1_torus.png")
    plot_learning(hist_up, hist_low, FIG / "fig2_learning.png")

    # число скрытых параметров
    latent = {}
    for z_dim in [2, 4, 8, 16]:
        if z_dim == 4:
            latent[z_dim] = base_metrics["mean"]
            continue
        _, _, _, metrics, _ = run_config(
            f"latent={z_dim}", z_dim, 128, 2, 0.0)
        latent[z_dim] = metrics["mean"]

    # структура сетей
    arch = {}
    for hidden, layers, name in [(32, 1, "32/1"), (128, 2, "128/2"),
                                 (128, 3, "128/3"), (256, 2, "256/2")]:
        if hidden == 128 and layers == 2:
            arch[name] = base_metrics["mean"]
            continue
        _, _, _, metrics, _ = run_config(
            f"arch={name}", 4, hidden, layers, 0.0)
        arch[name] = metrics["mean"]

    # dropout
    _, _, _, metrics, _ = run_config("dropout=0.3", 4, 128, 2, 0.3)
    dropout = {0.0: base_metrics["mean"], 0.3: metrics["mean"]}

    plot_experiments(latent, arch, dropout, FIG / "fig3_experiments.png")

    print("\nСводка (средняя ошибка, % от r):")
    print("латент:", {k: round(v / r * 100, 1) for k, v in latent.items()})
    print("архитектура:", {k: round(v / r * 100, 1) for k, v in arch.items()})
    print("dropout:", {k: round(v / r * 100, 1) for k, v in dropout.items()})
    print("базовая:", round(base_metrics["mean"] / r * 100, 1), "%")


if __name__ == "__main__":
    main()
