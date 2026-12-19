import json
from pathlib import Path
import pickle
import random
import tarfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

MAX_PARAMS = 10_000
ARCH_NAME = "micro_thrifty_net"


class SharedRecurrentStage(nn.Module):
    """
    Повторно использует один общий слой Conv2d(c, c, 3x3) на нескольких шагах итерации
    с остаточными связями (shortcut), BatchNorm и ReLU.
    """

    def __init__(self, channels: int, repeats: int = 2):
        super().__init__()
        self.repeats = repeats
        self.shared_conv = nn.Conv2d(
            channels, channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.norms = nn.ModuleList([nn.BatchNorm2d(channels) for _ in range(repeats)])
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for i in range(self.repeats):
            residual = out
            h = self.shared_conv(out)
            h = self.norms[i](h)
            out = self.act(h + residual)
        return out


class MicroThriftyNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        channels: int = 18,
        repeats_per_stage: tuple[int, int] = (2, 1),
        dropout: float = 0.1,
    ):
        super().__init__()
        r1, r2 = repeats_per_stage

        # Начальный слой 32x32 -> 32x32
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        # Этап 1 (32x32): повторное применение общих весов свертки + shortcut
        self.stage1 = SharedRecurrentStage(channels=channels, repeats=r1)

        # Downsampling 32x32 -> 16x16
        self.down1 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Этап 2 (16x16): повторное применение общих весов свертки + shortcut
        self.stage2 = SharedRecurrentStage(channels=channels, repeats=r2)

        # Downsampling 16x16 -> 8x8
        self.down2 = nn.AvgPool2d(kernel_size=2, stride=2)

        # Global Average Pooling + классификатор
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(channels, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.stem(x)
        x1 = self.stage1(x0) + x0
        x2 = self.down1(x1)
        x3 = self.stage2(x2) + x2
        x4 = self.down2(x3)
        feat = self.gap(x4).flatten(1)
        feat = self.drop(feat)
        return self.fc(feat)


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def locate_cifar100_files(data_dir: Path) -> tuple[Path, Path]:
    for train_cand in data_dir.rglob("train"):
        if train_cand.is_file():
            test_cand = train_cand.parent / "test"
            if test_cand.is_file():
                return train_cand, test_cand

    for archive in data_dir.rglob("cifar-100-python.tar.gz"):
        if archive.is_file():
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(path=data_dir)
            for train_cand in data_dir.rglob("train"):
                if train_cand.is_file():
                    test_cand = train_cand.parent / "test"
                    if test_cand.is_file():
                        return train_cand, test_cand

    raise FileNotFoundError(f"Не найдены файлы 'train' и 'test' CIFAR-100 в '{data_dir}'.")


def load_normalized_tensors(pickle_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    with open(pickle_path, "rb") as f:
        entry = pickle.load(f, encoding="latin1")

    raw_data = np.asarray(entry["data"], dtype=np.float32) / 255.0
    images = torch.from_numpy(raw_data.reshape(-1, 3, 32, 32))

    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    images = (images - mean) / std

    targets = torch.tensor(entry["fine_labels"], dtype=torch.long)
    return images, targets


def fast_batch_augment(
    x: torch.Tensor,
    pad: int = 4,
    cutout_prob: float = 0.5,
    cutout_len: int = 8,
) -> torch.Tensor:
    """RandomCrop + RandomHorizontalFlip + Cutout на тензорном батче."""
    _, _, h, w = x.shape

    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])

    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = random.randint(0, 2 * pad)
    left = random.randint(0, 2 * pad)
    x = padded[:, :, top : top + h, left : left + w].clone()

    if random.random() < cutout_prob:
        cy = random.randint(0, h - 1)
        cx = random.randint(0, w - 1)
        y1 = max(0, cy - cutout_len // 2)
        y2 = min(h, cy + cutout_len // 2)
        x1 = max(0, cx - cutout_len // 2)
        x2 = min(w, cx + cutout_len // 2)
        x[:, :, y1:y2, x1:x2] = 0.0

    return x


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_cifar100(
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    seed: int = 42,
    data_dir: str = r"C:\Project_CIFAR100\data",
    base_save_dir: str = r"C:\Project_CIFAR100\experiments\lim_10k",
    arch_name: str = ARCH_NAME,
    channels: int = 18,
    repeats_per_stage: tuple[int, int] = (2, 1),
):
    set_seed(seed)
    data_path = Path(data_dir)
    out_path = Path(base_save_dir) / arch_name
    out_path.mkdir(parents=True, exist_ok=True)

    train_file, test_file = locate_cifar100_files(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    model = MicroThriftyNet(
        num_classes=100,
        channels=channels,
        repeats_per_stage=repeats_per_stage,
    ).to(device)

    total_p, trainable_p = count_params(model)
    assert trainable_p <= MAX_PARAMS, f"Лимит превышен: {trainable_p} > {MAX_PARAMS}"
    print(f"Device: {device} | Params: {trainable_p:,} / {MAX_PARAMS:,} (OK)")
    print(f"Save directory: {out_path}")

    train_x, train_y = load_normalized_tensors(train_file)
    test_x, test_y = load_normalized_tensors(test_file)

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        TensorDataset(test_x, test_y),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        nesterov=True,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    config_file = out_path / "config.json"
    history_file = out_path / "history.json"
    weights_file = out_path / "best_model.pt"

    config = {
        "model": "MicroThriftyNet",
        "arch_folder": arch_name,
        "dataset": "CIFAR-100",
        "param_limit": MAX_PARAMS,
        "optimizer": "SGD + Nesterov Momentum",
        "augmentation": ["RandomCrop", "RandomHorizontalFlip", "Cutout"],
        "conv_type": "Shared Conv3x3 (weight tying) + Shortcut + GAP",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "channels": channels,
        "repeats_per_stage": list(repeats_per_stage),
        "total_params": total_p,
        "trainable_params": trainable_p,
        "seed": seed,
        "device": str(device),
    }
    with open(config_file, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    history = []
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)
            x = fast_batch_augment(x, pad=4, cutout_prob=0.5, cutout_len=8)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        cur_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        model.eval()
        test_correct, test_total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device, non_blocking=use_cuda)
                y = y.to(device, non_blocking=use_cuda)
                logits = model(x)
                test_correct += (logits.argmax(dim=1) == y).sum().item()
                test_total += y.size(0)

        test_acc = 100.0 * test_correct / test_total
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_acc": best_acc,
                    "config": config,
                },
                weights_file,
            )

        history.append({
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 2),
            "test_acc": round(test_acc, 2),
            "best_acc": round(best_acc, 2),
        })

        if epoch % 5 == 0:
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)

            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lr={cur_lr:.6f} | "
                f"loss={train_loss:.4f} | train_acc={train_acc:.2f}% | "
                f"test_acc={test_acc:.2f}% | best={best_acc:.2f}% | {elapsed:.1f}s"
            )

    print(f"Done. Best Test Accuracy: {best_acc:.2f}% | Saved to: {out_path}")
    return model, best_acc


if __name__ == "__main__":
    train_cifar100(
        epochs=100,
        batch_size=128,
        lr=0.1,
        momentum=0.9,
        weight_decay=5e-4,
        seed=42,
        data_dir=r"C:\Project_CIFAR100\data",
        base_save_dir=r"C:\Project_CIFAR100\experiments\lim_10k",
        arch_name="micro_thrifty_net",
        channels=18,
        repeats_per_stage=(2, 1),
    )
