import argparse
import json
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(r"C:\Project_CIFAR100")
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


class WideBasicBlock(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        stride: int,
        drop_rate: float = 0.0,
        act_layer: type[nn.Module] = nn.SiLU,
    ) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.act1 = act_layer(inplace=True)
        self.conv1 = nn.Conv2d(
            in_planes,
            out_planes,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )

        self.bn2 = nn.BatchNorm2d(out_planes)
        self.act2 = act_layer(inplace=True)
        self.dropout = nn.Dropout(p=drop_rate) if drop_rate > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_planes,
            out_planes,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        if stride != 1 or in_planes != out_planes:
            self.shortcut: nn.Module = nn.Conv2d(
                in_planes,
                out_planes,
                kernel_size=1,
                stride=stride,
                bias=False,
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.act1(self.bn1(x)))
        out = self.dropout(out)
        out = self.conv2(self.act2(self.bn2(out)))
        return out + self.shortcut(x)


class WideResNet(nn.Module):
    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 10,
        num_classes: int = 100,
        drop_rate: float = 0.3,
        act_layer: type[nn.Module] = nn.SiLU,
    ) -> None:
        super().__init__()
        if (depth - 4) % 6 != 0:
            raise ValueError("Depth should follow 6n + 4 (for example, 28 when n = 4).")
        n = (depth - 4) // 6

        widths = [
            16,
            16 * widen_factor,
            32 * widen_factor,
            64 * widen_factor,
        ]

        self.conv1 = nn.Conv2d(
            3,
            widths[0],
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.layer1 = self._make_layer(
            WideBasicBlock,
            in_planes=widths[0],
            out_planes=widths[1],
            num_blocks=n,
            stride=1,
            drop_rate=drop_rate,
            act_layer=act_layer,
        )
        self.layer2 = self._make_layer(
            WideBasicBlock,
            in_planes=widths[1],
            out_planes=widths[2],
            num_blocks=n,
            stride=2,
            drop_rate=drop_rate,
            act_layer=act_layer,
        )
        self.layer3 = self._make_layer(
            WideBasicBlock,
            in_planes=widths[2],
            out_planes=widths[3],
            num_blocks=n,
            stride=2,
            drop_rate=drop_rate,
            act_layer=act_layer,
        )

        self.bn_last = nn.BatchNorm2d(widths[3])
        self.act_last = act_layer(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[3], num_classes)

        self._init_weights()

    @staticmethod
    def _make_layer(
        block: type[WideBasicBlock],
        in_planes: int,
        out_planes: int,
        num_blocks: int,
        stride: int,
        drop_rate: float,
        act_layer: type[nn.Module],
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []
        current_in = in_planes
        for s in strides:
            layers.append(
                block(
                    in_planes=current_in,
                    out_planes=out_planes,
                    stride=s,
                    drop_rate=drop_rate,
                    act_layer=act_layer,
                )
            )
            current_in = out_planes
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.act_last(self.bn_last(out))
        out = self.avg_pool(out).flatten(1)
        return self.fc(out)


def build_wrn_28_10(
    num_classes: int = 100,
    drop_rate: float = 0.3,
    act_layer: type[nn.Module] = nn.SiLU,
) -> WideResNet:
    return WideResNet(
        depth=28,
        widen_factor=10,
        num_classes=num_classes,
        drop_rate=drop_rate,
        act_layer=act_layer,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cifar100_arrays(data_dir: Path, train: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    Читает локальные файлы CIFAR-100 из data_dir без обращения к интернету.
    Поддерживает два формата:
    1) Python pickle-файлы: data/train, data/test или data/cifar-100-python/train, test
    2) Бинарные файлы C-формата: data/train.bin, data/test.bin (по 3074 байта на запись: coarse, fine, 3072 пикселя)
    """
    split_name = "train" if train else "test"

    pickle_candidates = [
        data_dir / split_name,
        data_dir / "cifar-100-python" / split_name,
    ]
    for path in pickle_candidates:
        if path.is_file():
            with path.open("rb") as f:
                entry = pickle.load(f, encoding="latin1")
            images = entry["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            labels = np.array(entry["fine_labels"], dtype=np.int64)
            return images, labels

    bin_candidates = [
        data_dir / f"{split_name}.bin",
        data_dir / "cifar-100-binary" / f"{split_name}.bin",
    ]
    for path in bin_candidates:
        if path.is_file():
            raw = np.fromfile(path, dtype=np.uint8)
            record_size = 3074  # 1 byte coarse_label + 1 byte fine_label + 3072 bytes image
            if raw.size % record_size != 0:
                raise ValueError(
                    f"Файл {path} имеет размер {raw.size} байт, не кратный {record_size}."
                )
            records = raw.reshape(-1, record_size)
            labels = records[:, 1].astype(np.int64)
            images = records[:, 2:].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            return images, labels

    existing = [p.name for p in data_dir.iterdir()] if data_dir.exists() else []
    raise FileNotFoundError(
        f"Локальные файлы CIFAR-100 ({split_name} или {split_name}.bin) не найдены в '{data_dir}'. "
        f"Сейчас в папке лежат: {existing}. "
        f"Положите туда файлы train и test (или train.bin и test.bin)."
    )


class LocalCIFAR100Dataset(Dataset):
    def __init__(self, data_dir: Path, train: bool, transform: transforms.Compose) -> None:
        self.images, self.labels = load_cifar100_arrays(data_dir=data_dir, train=train)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx])
        tensor_img = self.transform(img)
        return tensor_img, int(self.labels[idx])


def get_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )

    train_dataset = LocalCIFAR100Dataset(
        data_dir=data_dir,
        train=True,
        transform=train_transform,
    )
    test_dataset = LocalCIFAR100Dataset(
        data_dir=data_dir,
        train=False,
        transform=test_transform,
    )

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    return train_loader, test_loader


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    epochs: int,
    warmup_epochs: int,
    eta_min: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    if warmup_epochs <= 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=eta_min,
        )

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine_epochs = max(1, epochs - warmup_epochs)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=eta_min,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(
            device,
            memory_format=torch.channels_last,
            non_blocking=True,
        )
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    avg_loss = total_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    return avg_loss, acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-file WideResNet-28-10 teacher trainer on CIFAR-100."
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="wrn28_10_silu_ce",
        help="Unique prefix for saved experiment artifacts.",
    )
    parser.add_argument(
        "--limit-tag",
        type=str,
        default="40kk",
        help="Parameter limit tag used in experiments/lim_<limit-tag>/.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="Directory for CIFAR-100 dataset files.",
    )
    parser.add_argument(
        "--exp-dir",
        type=Path,
        default=None,
        help="Override output directory (defaults to C:\\Project_CIFAR100\\experiments\\lim_<limit-tag>).",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--eta-min", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--drop-rate", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=min(4, os.cpu_count() or 0),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    exp_dir = (
        args.exp_dir
        if args.exp_dir is not None
        else PROJECT_ROOT / "experiments" / f"lim_{args.limit_tag}"
    )
    exp_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    best_ckpt_path = exp_dir / f"{args.run_name}_best.pt"
    config_path = exp_dir / f"{args.run_name}_config.json"
    history_path = exp_dir / f"{args.run_name}_history.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = use_amp and (not use_bf16)

    if use_amp:
        torch.backends.cudnn.benchmark = True

    train_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = build_wrn_28_10(
        num_classes=100,
        drop_rate=args.drop_rate,
        act_layer=nn.SiLU,
    ).to(device, memory_format=torch.channels_last)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        eta_min=args.eta_min,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    config_payload: dict[str, Any] = {
        "run_name": args.run_name,
        "architecture": "WideResNet-28-10",
        "num_classes": 100,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "data_dir": str(args.data_dir),
        "exp_dir": str(exp_dir),
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "eta_min": args.eta_min,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "drop_rate": args.drop_rate,
        "label_smoothing": args.label_smoothing,
        "seed": args.seed,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config_payload, f, indent=2, ensure_ascii=False)

    print(
        f"[{args.run_name}] params={total_params / 1e6:.2f}M | "
        f"device={device} | amp={config_payload['amp_dtype']} | out={exp_dir}"
    )

    history: list[dict[str, float | int]] = []
    best_acc = 0.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()

        running_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, targets in train_loader:
            images = images.to(
                device,
                memory_format=torch.channels_last,
                non_blocking=True,
            )
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits = model(images)
                loss = criterion(logits, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            train_correct += (logits.argmax(dim=1) == targets).sum().item()
            train_total += batch_size

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = running_loss / max(1, train_total)
        train_acc = 100.0 * train_correct / max(1, train_total)
        val_loss, val_acc = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            amp_dtype=amp_dtype,
            use_amp=use_amp,
        )
        elapsed = time.perf_counter() - epoch_start

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            checkpoint = {
                "epoch": epoch,
                "run_name": args.run_name,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_acc": best_acc,
                "config": config_payload,
            }
            torch.save(checkpoint, best_ckpt_path)

        record: dict[str, float | int] = {
            "epoch": epoch,
            "lr": float(current_lr),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "best_val_acc": float(best_acc),
            "epoch_sec": float(elapsed),
        }
        history.append(record)

        with history_path.open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"lr={current_lr:.5f} | "
                f"train_loss={train_loss:.4f} | train_acc={train_acc:.2f}% | "
                f"val_loss={val_loss:.4f} | val_acc={val_acc:.2f}% | "
                f"best={best_acc:.2f}% (ep {best_epoch}) | {elapsed:.1f}s"
            )


if __name__ == "__main__":
    main()
