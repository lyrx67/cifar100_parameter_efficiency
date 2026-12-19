import copy
import json
import os
import pickle
import random
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# Конфигурация эксперимента и путей
# ==============================================================================
PROJECT_ROOT = Path(r"C:\Project_CIFAR100")
DATA_DIR = PROJECT_ROOT / "data"
COMMON_DIR = PROJECT_ROOT / "common"
MODELS_CODE_DIR = PROJECT_ROOT / "models_code" / "5kk"

LIMIT_TAG = "lim_5kk"
ARCH_NAME = "wrn_28_4"
EXP_DIR = PROJECT_ROOT / "experiments" / LIMIT_TAG / ARCH_NAME

MAX_PARAMS = 6_000_000
DEPTH = 28
WIDEN_FACTOR = 4
DROPOUT_P = 0.2
NUM_CLASSES = 100

EPOCHS = 100
BATCH_SIZE = 128
SEED = 42
SAVE_EVERY_EPOCHS = 5

LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-3
USE_AMP = True

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================================================================
# Загрузка CIFAR-100 из pickle / архива в тензоры
# ==============================================================================
def _load_pickle_file(file_path: Path) -> Dict[Any, Any]:
    with open(file_path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def _extract_if_archive(data_dir: Path) -> None:
    train_path = data_dir / "train"
    test_path = data_dir / "test"
    if train_path.exists() and test_path.exists():
        return

    archive_candidates = [
        data_dir / "cifar-100-python.tar.gz",
        data_dir.parent / "cifar-100-python.tar.gz",
    ]
    for archive_path in archive_candidates:
        if archive_path.exists():
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=data_dir)
            nested_dir = data_dir / "cifar-100-python"
            if nested_dir.exists():
                for fname in ("train", "test", "meta"):
                    src = nested_dir / fname
                    dst = data_dir / fname
                    if src.exists() and not dst.exists():
                        src.replace(dst)
            break


def _locate_split_file(data_dir: Path, split_name: str) -> Path:
    direct = data_dir / split_name
    if direct.exists():
        return direct

    nested = data_dir / "cifar-100-python" / split_name
    if nested.exists():
        return nested

    for root, _, files in os.walk(data_dir):
        if split_name in files:
            return Path(root) / split_name

    raise FileNotFoundError(
        f"Не найден файл '{split_name}' (и архив cifar-100-python.tar.gz) в {data_dir}"
    )


def load_cifar100_tensors(
    data_dir: Path,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    _extract_if_archive(data_dir)
    train_file = _locate_split_file(data_dir, "train")
    test_file = _locate_split_file(data_dir, "test")

    train_dict = _load_pickle_file(train_file)
    test_dict = _load_pickle_file(test_file)

    x_train_raw = np.asarray(train_dict["data"], dtype=np.float32).reshape(-1, 3, 32, 32) / 255.0
    y_train_raw = np.asarray(train_dict["fine_labels"], dtype=np.int64)

    x_test_raw = np.asarray(test_dict["data"], dtype=np.float32).reshape(-1, 3, 32, 32) / 255.0
    y_test_raw = np.asarray(test_dict["fine_labels"], dtype=np.int64)

    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

    x_train = (torch.from_numpy(x_train_raw) - mean_t) / std_t
    y_train = torch.from_numpy(y_train_raw)

    x_test = (torch.from_numpy(x_test_raw) - mean_t) / std_t
    y_test = torch.from_numpy(y_test_raw)

    return x_train, y_train, x_test, y_test


# ==============================================================================
# Быстрые батчевые тензорные аугментации (векторизованный crop + flip)
# ==============================================================================
def augment_batch(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    # x: [B, C, H, W]
    batch_size, channels, height, width = x.shape
    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    pad_h, pad_w = padded.shape[2], padded.shape[3]

    max_top = pad_h - height
    max_left = pad_w - width

    top_offsets = torch.randint(0, max_top + 1, (batch_size,), device=x.device)
    left_offsets = torch.randint(0, max_left + 1, (batch_size,), device=x.device)

    row_idx = top_offsets[:, None] + torch.arange(height, device=x.device)[None, :]  # [B, H]
    col_idx = left_offsets[:, None] + torch.arange(width, device=x.device)[None, :]   # [B, W]

    batch_idx = torch.arange(batch_size, device=x.device)[:, None, None, None]
    chan_idx = torch.arange(channels, device=x.device)[None, :, None, None]
    r_idx = row_idx[:, None, :, None].expand(batch_size, channels, height, width)
    c_idx = col_idx[:, None, None, :].expand(batch_size, channels, height, width)

    cropped = padded[batch_idx, chan_idx, r_idx, c_idx]

    flip_mask = torch.rand(batch_size, device=x.device) < 0.5
    if flip_mask.any():
        cropped[flip_mask] = torch.flip(cropped[flip_mask], dims=[3])

    return cropped


# ==============================================================================
# Архитектура WideResNet-28-4 с Dropout
# ==============================================================================
class WideBasicBlock(nn.Module):
    def __init__(
        self,
        in_planes: int,
        out_planes: int,
        stride: int,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(
            in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False
        )

        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Conv2d(
                in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(F.relu(self.bn1(x), inplace=True))
        out = F.relu(self.bn2(out), inplace=True)
        out = self.dropout(out)
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return out


class WideResNet(nn.Module):
    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 4,
        num_classes: int = 100,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        assert (depth - 4) % 6 == 0, "Глубина WideResNet должна удовлетворять (depth - 4) % 6 == 0"
        n_blocks = (depth - 4) // 6

        base_channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.in_planes = base_channels[0]
        self.dropout_p = dropout_p
        self.conv1 = nn.Conv2d(
            3, base_channels[0], kernel_size=3, stride=1, padding=1, bias=False
        )
        self.layer1 = self._make_layer(
            WideBasicBlock, base_channels[1], n_blocks, stride=1, dropout_p=dropout_p
        )
        self.layer2 = self._make_layer(
            WideBasicBlock, base_channels[2], n_blocks, stride=2, dropout_p=dropout_p
        )
        self.layer3 = self._make_layer(
            WideBasicBlock, base_channels[3], n_blocks, stride=2, dropout_p=dropout_p
        )
        self.bn_last = nn.BatchNorm2d(base_channels[3])
        self.fc = nn.Linear(base_channels[3], num_classes)

        self.depth = depth
        self.widen_factor = widen_factor
        self.num_classes = num_classes
        self.channels_plan = base_channels

        self._init_weights()

    def _make_layer(
        self,
        block: type[WideBasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
        dropout_p: float,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: List[nn.Module] = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, dropout_p=dropout_p))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.bn_last(out), inplace=True)
        out = F.adaptive_avg_pool2d(out, output_size=1).flatten(1)
        logits = self.fc(out)
        return logits


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def build_fitting_wrn(
    depth: int,
    widen_factor: int,
    num_classes: int,
    max_params: int,
    dropout_p: float,
) -> Tuple[nn.Module, int, int, int]:
    current_k = widen_factor
    model = WideResNet(
        depth=depth, widen_factor=current_k, num_classes=num_classes, dropout_p=dropout_p
    )
    total_p, trainable_p = count_parameters(model)

    while trainable_p > max_params and current_k > 1:
        current_k -= 1
        model = WideResNet(
            depth=depth, widen_factor=current_k, num_classes=num_classes, dropout_p=dropout_p
        )
        total_p, trainable_p = count_parameters(model)

    return model, current_k, total_p, trainable_p


# ==============================================================================
# Оценка и сохранение артефактов
# ==============================================================================
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x_batch)
            loss = criterion(logits, y_batch)

        bs = y_batch.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        correct += (preds == y_batch).sum().item()
        total += bs

    avg_loss = total_loss / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


def save_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


# ==============================================================================
# Основной цикл обучения
# ==============================================================================
def main() -> None:
    set_seed(SEED)

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    COMMON_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_CODE_DIR.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    amp_enabled = bool(USE_AMP and use_cuda)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    x_train, y_train, x_test, y_test = load_cifar100_tensors(
        data_dir=DATA_DIR,
        mean=CIFAR100_MEAN,
        std=CIFAR100_STD,
    )

    train_dataset = TensorDataset(x_train, y_train)
    test_dataset = TensorDataset(x_test, y_test)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    model, effective_k, total_params, trainable_params = build_fitting_wrn(
        depth=DEPTH,
        widen_factor=WIDEN_FACTOR,
        num_classes=NUM_CLASSES,
        max_params=MAX_PARAMS,
        dropout_p=DROPOUT_P,
    )

    assert trainable_params <= MAX_PARAMS, (
        f"Лимит превышен: {trainable_params} > {MAX_PARAMS}"
    )

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=1e-5,
    )

    config: Dict[str, Any] = {
        "arch_name": ARCH_NAME,
        "architecture_description": (
            f"WideResNet-{DEPTH}-{effective_k} with 3x3 basic residual blocks, "
            f"Dropout2d(p={DROPOUT_P}), BatchNorm2d, ReLU, adaptive average pooling, "
            f"and {NUM_CLASSES}-class linear head"
        ),
        "limit_tag": LIMIT_TAG,
        "max_params": MAX_PARAMS,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "depth": DEPTH,
        "requested_widen_factor": WIDEN_FACTOR,
        "effective_widen_factor": effective_k,
        "dropout_p": DROPOUT_P,
        "channels_plan": model.channels_plan,
        "num_classes": NUM_CLASSES,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "device": str(device),
        "amp_enabled": amp_enabled,
        "optimizer": "SGD(nesterov=True)",
        "lr": LEARNING_RATE,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "normalization": {
            "mean": list(CIFAR100_MEAN),
            "std": list(CIFAR100_STD),
        },
        "save_every_epochs": SAVE_EVERY_EPOCHS,
        "output_dir": str(EXP_DIR),
    }
    save_json(EXP_DIR / "config.json", config)

    print(
        f"[{ARCH_NAME}] Device: {device} | AMP: {amp_enabled} | Dropout: {DROPOUT_P} | "
        f"Trainable params: {trainable_params:,} / {MAX_PARAMS:,} (k={effective_k})"
    )

    history: List[Dict[str, Any]] = []
    best_acc = -1.0
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        current_lr = optimizer.param_groups[0]["lr"]

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            x_aug = augment_batch(x_batch, pad=4)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x_aug)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = y_batch.size(0)
            running_loss += loss.item() * bs
            preds = logits.argmax(dim=1)
            train_correct += (preds == y_batch).sum().item()
            train_total += bs

        scheduler.step()

        train_loss = running_loss / max(train_total, 1)
        train_acc = 100.0 * train_correct / max(train_total, 1)
        _, test_acc = evaluate(model, test_loader, criterion, device, use_amp=amp_enabled)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": best_state_dict,
                    "best_acc": best_acc,
                    "config": config,
                },
                EXP_DIR / "best_model.pt",
            )

        epoch_record = {
            "epoch": epoch,
            "lr": float(current_lr),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "test_acc": float(test_acc),
            "best_acc": float(best_acc),
        }
        history.append(epoch_record)

        if epoch % SAVE_EVERY_EPOCHS == 0 or epoch == 1 or epoch == EPOCHS:
            save_json(EXP_DIR / "history.json", history)
            print(
                f"Epoch [{epoch:03d}/{EPOCHS:03d}] | LR: {current_lr:.6f} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Test Acc: {test_acc:.2f}% | Best Acc: {best_acc:.2f}% (ep {best_epoch})"
            )

    save_json(EXP_DIR / "history.json", history)
    print(f"Обучение завершено. Лучшая точность: {best_acc:.2f}% на эпохе {best_epoch}.")


if __name__ == "__main__":
    main()
