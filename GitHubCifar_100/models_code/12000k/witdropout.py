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


def apply_mixup_or_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    b, _, h, w = x.shape
    idx = torch.randperm(b, device=x.device)

    if random.random() < 0.5 and mixup_alpha > 0.0:
        lam = random.betavariate(mixup_alpha, mixup_alpha)
        lam = max(lam, 1.0 - lam)
        mixed_x = lam * x + (1.0 - lam) * x[idx]
        return mixed_x, y, y[idx], lam

    if cutmix_alpha > 0.0:
        lam = random.betavariate(cutmix_alpha, cutmix_alpha)
        cut_rat = (1.0 - lam) ** 0.5
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)

        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)

        x1 = max(cx - cut_w // 2, 0)
        y1 = max(cy - cut_h // 2, 0)
        x2 = min(cx + cut_w // 2, w)
        y2 = min(cy + cut_h // 2, h)

        mixed_x = x.clone()
        mixed_x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
        return mixed_x, y, y[idx], lam

    return x, y, y, 1.0


def gpu_batch_augment(x: torch.Tensor) -> torch.Tensor:
    """Быстрый случайный горизонтальный флип и сдвиг на GPU без нагрузки на CPU."""
    b, _, h, w = x.shape
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    pad = 4
    x_pad = torch.nn.functional.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = random.randint(0, 2 * pad)
    left = random.randint(0, 2 * pad)
    return x_pad[:, :, top : top + h, left : left + w]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self, in_ch: int, out_ch: int, stride: int = 1, drop_rate: float = 0.2
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.drop_rate = max(0.0, float(drop_rate))
        self.dropout = (
            nn.Dropout2d(p=self.drop_rate) if self.drop_rate > 0.0 else nn.Identity()
        )
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        if self.drop_rate > 0.0:
            out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = self.relu(out + identity)
        return out


class ResNet18CIFAR100Teacher(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        drop_rate: float = 0.2,
        fc_drop_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_ch = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1, drop_rate=drop_rate)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2, drop_rate=drop_rate)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2, drop_rate=drop_rate)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2, drop_rate=drop_rate)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_drop = nn.Dropout(p=fc_drop_rate) if fc_drop_rate > 0.0 else nn.Identity()
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        self._init_weights()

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

    def _make_layer(
        self, out_ch: int, num_blocks: int, stride: int, drop_rate: float
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: List[nn.Module] = []
        for s in strides:
            layers.append(BasicBlock(self.in_ch, out_ch, stride=s, drop_rate=drop_rate))
            self.in_ch = out_ch * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        x = self.fc_drop(x)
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

    imgs = entry["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    labels = entry["fine_labels"]

    base_tfm = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    tensor_imgs = [base_tfm(img) for img in imgs]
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
    use_mix: bool = False,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0.0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)
            x = gpu_batch_augment(x)
            if use_mix:
                x_in, y_a, y_b, lam = apply_mixup_or_cutmix(
                    x, y, mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha
                )
            else:
                x_in, y_a, y_b, lam = x, y, y, 1.0
        else:
            x_in, y_a, y_b, lam = x, y, y, 1.0

        with torch.set_grad_enabled(is_train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_in)
                if is_train and use_mix:
                    loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(
                        logits, y_b
                    )
                else:
                    loss = criterion(logits, y)

            if is_train:
                if use_amp and scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        batch_size = y.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        if is_train and use_mix:
            correct += (
                lam * (preds == y_a).sum().item()
                + (1.0 - lam) * (preds == y_b).sum().item()
            )
        else:
            correct += (preds == y).sum().item()
        total += batch_size

    avg_loss = total_loss / total
    acc_pct = 100.0 * correct / total
    return avg_loss, acc_pct


def train_teacher(
    arch_name: str = "teacher_12m",
    limit_folder: str = "lim_12m",
    run_folder: str = "with_dropout",
    epochs: int = 120,
    epoch_step: int = 5,
    batch_size: int = 128,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.1,
    drop_rate: float = 0.2,
    fc_drop_rate: float = 0.3,
    mixup_alpha: float = 0.4,
    cutmix_alpha: float = 1.0,
    seed: int = 42,
    num_workers: int = 0,
) -> None:
    assert epoch_step >= 1, "epoch_step должен быть >= 1"
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(
        f"Устройство: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} "
        f"| AMP: {use_amp} | Запуск: {limit_folder}/runs/{run_folder} | Шаг: {epoch_step} эпох"
    )

    project_root = Path(r"C:\Project_CIFAR100")
    data_dir = project_root / "data"
    out_dir = project_root / "experiments" / limit_folder / "runs" / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    model = ResNet18CIFAR100Teacher(
        num_classes=100, drop_rate=drop_rate, fc_drop_rate=fc_drop_rate
    ).to(device)
    trainable_params = count_trainable_params(model)
    print(
        f"Обучаемых параметров: {trainable_params} | Каталог: {out_dir} "
        f"| Reg: GPU-Crop/Flip + Mixup/CutMix + WD={weight_decay} + Drop={drop_rate}/{fc_drop_rate}"
    )

    train_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        nesterov=True,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config: Dict = {
        "architecture": arch_name,
        "backbone": "resnet18_cifar100_dropout",
        "dataset": "CIFAR-100",
        "limit_folder": limit_folder,
        "run_folder": run_folder,
        "output_dir": str(out_dir),
        "trainable_params": trainable_params,
        "epochs": epochs,
        "epoch_step": epoch_step,
        "batch_size": batch_size,
        "lr": lr,
        "momentum": momentum,
        "nesterov": True,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "drop_rate": drop_rate,
        "fc_drop_rate": fc_drop_rate,
        "mixup_alpha": mixup_alpha,
        "cutmix_alpha": cutmix_alpha,
        "augmentations": "GPU-RandomCrop(4)+HFlip+Mixup(0.4)/CutMix(1.0)",
        "scheduler": "CosineAnnealingLR",
        "optimizer": "SGD",
        "amp": use_amp,
        "seed": seed,
        "device": str(device),
    }

    history_rows: List[Dict] = []
    best_acc = -1.0
    best_epoch = 0
    best_weights_path = out_dir / f"{arch_name}_best.pt"

    start_time = time.perf_counter()

    for block_start in range(1, epochs + 1, epoch_step):
        block_end = min(block_start + epoch_step - 1, epochs)
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss = 0.0
        train_acc = 0.0
        test_loss = 0.0
        test_acc = 0.0

        for _ in range(block_start, block_end + 1):
            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                use_amp=use_amp,
                use_mix=True,
                mixup_alpha=mixup_alpha,
                cutmix_alpha=cutmix_alpha,
                optimizer=optimizer,
                scaler=scaler,
            )
            test_loss, test_acc = run_epoch(
                model,
                test_loader,
                criterion,
                device,
                use_amp=False,
                use_mix=False,
                optimizer=None,
                scaler=None,
            )
            scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = block_end
            torch.save(model.state_dict(), best_weights_path)

        row = {
            "epoch_start": block_start,
            "epoch_end": block_end,
            "epochs_done": block_end,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 2),
            "test_loss": round(test_loss, 5),
            "test_acc": round(test_acc, 2),
            "lr": round(current_lr, 6),
        }
        history_rows.append(row)

        print(
            f"Блок {block_start:03d}-{block_end:03d}/{epochs:03d} | lr={current_lr:.5f} | "
            f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | "
            f"Best: {best_acc:.2f}% (ep {best_epoch})"
        )

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    history = {
        "best_epoch": best_epoch,
        "best_acc": round(best_acc, 2),
        "elapsed_sec": elapsed_sec,
        "epoch_step": epoch_step,
        "blocks": history_rows,
    }

    with open(out_dir / f"{arch_name}_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(out_dir / f"{arch_name}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(
        f"Готово! Лучшая точность учителя: {best_acc:.2f}% (эпоха {best_epoch}), "
        f"время: {elapsed_sec} с. Файлы в: {out_dir}"
    )


if __name__ == "__main__":
    train_teacher(epochs=120, epoch_step=5)