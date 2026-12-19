import json
import pickle
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


MAX_PARAMS = 250_000


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def gpu_batch_augment(x: torch.Tensor, cutout_size: int = 8) -> torch.Tensor:
    """Быстрые тензорные аугментации на батче: RandomCrop + HFlip + Cutout."""
    b, _, h, w = x.shape

    flip_mask = torch.rand(b, 1, 1, 1, device=x.device) < 0.5
    x = torch.where(flip_mask, torch.flip(x, dims=[3]), x)

    pad = 4
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    tops = torch.randint(0, 2 * pad + 1, (b,), device=x.device)
    lefts = torch.randint(0, 2 * pad + 1, (b,), device=x.device)

    cropped = torch.stack(
        [
            x_pad[i, :, tops[i] : tops[i] + h, lefts[i] : lefts[i] + w]
            for i in range(b)
        ],
        dim=0,
    )

    if cutout_size > 0 and random.random() < 0.5:
        cx = torch.randint(0, w, (b,), device=x.device)
        cy = torch.randint(0, h, (b,), device=x.device)
        x1 = torch.clamp(cx - cutout_size // 2, 0, w)
        x2 = torch.clamp(cx + cutout_size // 2, 0, w)
        y1 = torch.clamp(cy - cutout_size // 2, 0, h)
        y2 = torch.clamp(cy + cutout_size // 2, 0, h)
        for i in range(b):
            cropped[i, :, y1[i] : y2[i], x1[i] : x2[i]] = 0.0

    return cropped


class DSResidualBlock(nn.Module):
    """Residual-блок с Depthwise 3x3 + Pointwise 1x1 свёртками, BatchNorm2d и ReLU6."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_ch = max(out_ch, int(round(in_ch * expand_ratio)))

        layers: List[nn.Module] = []
        if hidden_ch != in_ch:
            layers.extend(
                [
                    nn.Conv2d(in_ch, hidden_ch, kernel_size=1, stride=1, padding=0, bias=False),
                    nn.BatchNorm2d(hidden_ch),
                    nn.ReLU6(inplace=True),
                ]
            )

        layers.extend(
            [
                nn.Conv2d(
                    hidden_ch,
                    hidden_ch,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=hidden_ch,
                    bias=False,
                ),
                nn.BatchNorm2d(hidden_ch),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.conv = nn.Sequential(*layers)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.shortcut(x))


class EfficientDSCNN250k(nn.Module):
    """Efficient DS-CNN (~237.0k параметров) под лимит <= 250k для CIFAR-100."""

    def __init__(
        self,
        num_classes: int = 100,
        channels: Tuple[int, int, int, int] = (32, 64, 128, 192),
        depths: Tuple[int, int, int, int] = (2, 2, 3, 2),
        expand_ratio: float = 1.0,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        d1, d2, d3, d4 = depths

        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
        )

        self.stage1 = self._make_stage(c1, c1, blocks=d1, stride=1, expand_ratio=expand_ratio)
        self.stage2 = self._make_stage(c1, c2, blocks=d2, stride=2, expand_ratio=expand_ratio)
        self.stage3 = self._make_stage(c2, c3, blocks=d3, stride=2, expand_ratio=expand_ratio)
        self.stage4 = self._make_stage(c3, c4, blocks=d4, stride=2, expand_ratio=expand_ratio)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(c4, num_classes)

        self._init_weights()

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        blocks: int,
        stride: int,
        expand_ratio: float,
    ) -> nn.Sequential:
        stage_blocks: List[nn.Module] = [
            DSResidualBlock(in_ch, out_ch, stride=stride, expand_ratio=expand_ratio)
        ]
        for _ in range(1, blocks):
            stage_blocks.append(
                DSResidualBlock(out_ch, out_ch, stride=1, expand_ratio=expand_ratio)
            )
        return nn.Sequential(*stage_blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def load_cifar100_split(
    file_path: Path,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> TensorDataset:
    if not file_path.exists():
        raise FileNotFoundError(f"Не найден файл датасета: {file_path}")

    with open(file_path, "rb") as f:
        entry = pickle.load(f, encoding="latin1")

    imgs = torch.from_numpy(entry["data"]).reshape(-1, 3, 32, 32).float() / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    imgs = (imgs - mean_t) / std_t

    labels = torch.tensor(entry["fine_labels"], dtype=torch.long)
    return TensorDataset(imgs, labels)


def get_dataloaders(
    data_dir: Path,
    batch_size: int = 128,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    train_ds = load_cifar100_split(data_dir / "train", mean=mean, std=std)
    test_ds = load_cifar100_split(data_dir / "test", mean=mean, std=std)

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
    use_amp: bool,
    cutout_size: int = 8,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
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
            optimizer.zero_grad(set_to_none=True)
            x = gpu_batch_augment(x, cutout_size=cutout_size)

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs

    return total_loss / total, 100.0 * correct / total


def train_efficient_dscnn(
    arch_name: str = "efficient_dscnn",
    epochs: int = 100,
    save_every: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    expand_ratio: float = 1.0,
    cutout_size: int = 8,
    seed: int = 42,
    num_workers: int = 0,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    project_root = Path(r"C:\Project_CIFAR100")
    data_dir = project_root / "data"
    out_dir = project_root / "experiments" / "lim_250k" / arch_name
    out_dir.mkdir(parents=True, exist_ok=True)

    channels = (32, 64, 128, 192)
    depths = (2, 2, 3, 2)
    model = EfficientDSCNN250k(
        num_classes=100,
        channels=channels,
        depths=depths,
        expand_ratio=expand_ratio,
    ).to(device)
    trainable_params = count_trainable_params(model)
    assert trainable_params <= MAX_PARAMS, (
        f"Лимит превышен: {trainable_params} > {MAX_PARAMS}"
    )

    print(
        f"Архитектура: {arch_name} | Параметров: {trainable_params}/{MAX_PARAMS} "
        f"| Устройство: {device} | AMP: {use_amp}"
    )

    train_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config: Dict = {
        "arch_name": arch_name,
        "limit_tag": "lim_250k",
        "max_params": MAX_PARAMS,
        "trainable_params": trainable_params,
        "channels": list(channels),
        "depths": list(depths),
        "expand_ratio": expand_ratio,
        "activation": "ReLU6",
        "cutout_size": cutout_size,
        "epochs": epochs,
        "save_every_epochs": save_every,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "lr": lr,
        "weight_decay": weight_decay,
        "scheduler": "CosineAnnealingLR",
        "seed": seed,
        "device": str(device),
        "amp_enabled": use_amp,
        "output_dir": str(out_dir),
    }

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    best_model_path = out_dir / "best_model.pt"
    history_path = out_dir / "history.json"
    history: List[Dict] = []
    best_acc = -1.0
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            use_amp=use_amp,
            cutout_size=cutout_size,
            optimizer=optimizer,
            scaler=scaler,
        )
        _, test_acc = run_epoch(
            model,
            test_loader,
            criterion,
            device,
            use_amp=False,
            cutout_size=0,
            optimizer=None,
            scaler=None,
        )
        scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_acc": best_acc,
                    "config": config,
                },
                best_model_path,
            )

        history.append(
            {
                "epoch": epoch,
                "lr": round(current_lr, 6),
                "train_loss": round(train_loss, 5),
                "train_acc": round(train_acc, 2),
                "test_acc": round(test_acc, 2),
                "best_acc": round(best_acc, 2),
            }
        )

        if epoch % save_every == 0 or epoch == epochs:
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
            print(
                f"Эпоха {epoch:03d}/{epochs:03d} | lr={current_lr:.5f} | "
                f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | "
                f"Best: {best_acc:.2f}%"
            )

    elapsed = round(time.perf_counter() - start_time, 2)
    print(
        f"Готово: {arch_name} | Best Test Acc: {best_acc:.2f}% | "
        f"Время: {elapsed} с | Папка: {out_dir}"
    )


if __name__ == "__main__":
    train_efficient_dscnn(epochs=100, save_every=5)
