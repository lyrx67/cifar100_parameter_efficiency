import json
import pickle
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DepthwiseSeparableBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch) if use_bn else nn.Identity()
        self.pointwise = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=not use_bn,
        )
        self.bn2 = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.depthwise(x)))
        x = self.act(self.bn2(self.pointwise(x)))
        return x


class TinyDSCNN(nn.Module):
    def __init__(self, num_classes: int = 100) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
        )
        self.block1 = DepthwiseSeparableBlock(6, 6, stride=1, use_bn=True)
        self.block2 = DepthwiseSeparableBlock(6, 5, stride=2, use_bn=True)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(5, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.gap(x).flatten(1)
        return self.fc(x)


def load_cifar100_split(
    file_path: Path,
    is_train: bool,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> TensorDataset:
    if not file_path.exists():
        raise FileNotFoundError(f"Не найден файл датасета: {file_path}")

    with open(file_path, "rb") as f:
        entry = pickle.load(f, encoding="latin1")

    imgs = entry["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = entry["fine_labels"]

    aug = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    base = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tfm = aug if is_train else base

    tensor_imgs = [tfm(img) for img in imgs]
    x = torch.stack(tensor_imgs)
    y = torch.tensor(labels, dtype=torch.long)
    return TensorDataset(x, y)


def get_dataloaders(
    data_dir: Path,
    batch_size: int = 128,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    train_ds = load_cifar100_split(data_dir / "train", is_train=True, mean=mean, std=std)
    test_ds = load_cifar100_split(data_dir / "test", is_train=False, mean=mean, std=std)

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )
    return train_loader, test_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(x)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += batch_size

    avg_loss = total_loss / total
    acc_pct = 100.0 * correct / total
    return avg_loss, acc_pct


def format_limit_folder(param_limit: int) -> str:
    if param_limit >= 1_000_000 and param_limit % 1_000_000 == 0:
        return f"lim_{param_limit // 1_000_000}m"
    if param_limit >= 1_000 and param_limit % 1_000 == 0:
        return f"lim_{param_limit // 1_000}k"
    return f"lim_{param_limit}"


def train_and_evaluate(
    arch_name: str = "tiny_dscnn",
    run_folder: str | None = "tiny_dscnn_100ep_cosine",
    param_limit: int = 1000,
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 0.01,
    min_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    num_workers: int = 0,
) -> None:
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    project_root = Path(r"C:\Project_CIFAR100")
    limit_name = format_limit_folder(param_limit)
    run_name = run_folder or arch_name
    data_dir = project_root / "data"
    out_dir = project_root / "experiments" / limit_name / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model = TinyDSCNN(num_classes=100).to(device)
    trainable_params = count_trainable_params(model)
    print(f"Обучаемых параметров: {trainable_params} / лимит: {param_limit}")

    if trainable_params > param_limit:
        raise ValueError(
            f"Превышен лимит параметров: {trainable_params} > {param_limit}"
        )

    train_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=min_lr
    )

    config: Dict = {
        "architecture": arch_name,
        "dataset": "CIFAR-100",
        "limit_folder": limit_name,
        "run_folder": run_name,
        "output_dir": str(out_dir),
        "param_limit": param_limit,
        "trainable_params": trainable_params,
        "distillation": False,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "min_lr": min_lr,
        "scheduler": "CosineAnnealingLR",
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "seed": seed,
        "device": str(device),
    }

    history_rows: List[Dict] = []
    best_acc = -1.0
    best_epoch = 0
    best_weights_path = out_dir / f"{arch_name}_best.pt"

    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer=optimizer
        )
        test_loss, test_acc = run_epoch(
            model, test_loader, criterion, device, optimizer=None
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 2),
            "test_loss": round(test_loss, 5),
            "test_acc": round(test_acc, 2),
            "lr": round(current_lr, 6),
        }
        history_rows.append(row)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            torch.save(model.state_dict(), best_weights_path)

        print(
            f"Эпоха {epoch:03d}/{epochs:03d} | LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%"
        )

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    history = {
        "best_epoch": best_epoch,
        "best_acc": round(best_acc, 2),
        "elapsed_sec": elapsed_sec,
        "epochs": history_rows,
    }

    with open(out_dir / f"{arch_name}_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(out_dir / f"{arch_name}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(
        f"Готово! Лучшая точность: {best_acc:.2f}% (эпоха {best_epoch}), "
        f"время: {elapsed_sec} с. Файлы сохранены в: {out_dir}"
    )


if __name__ == "__main__":
    train_and_evaluate()
