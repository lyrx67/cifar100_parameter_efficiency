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
from torchvision import transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def gpu_batch_augment(x: torch.Tensor) -> torch.Tensor:
    """Быстрый случайный горизонтальный флип и сдвиг на GPU без нагрузки на CPU."""
    _, _, h, w = x.shape
    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])
    pad = 4
    x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = random.randint(0, 2 * pad)
    left = random.randint(0, 2 * pad)
    return x_pad[:, :, top : top + h, left : left + w]


# =====================================================================
# 1. Архитектура учителя (12M, ResNet-18 с Dropout — для загрузки весов)
# =====================================================================
class TeacherBasicBlock(nn.Module):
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
        return self.relu(out + identity)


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
        self.fc = nn.Linear(512 * TeacherBasicBlock.expansion, num_classes)

    def _make_layer(
        self, out_ch: int, num_blocks: int, stride: int, drop_rate: float
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: List[nn.Module] = []
        for s in strides:
            layers.append(
                TeacherBasicBlock(self.in_ch, out_ch, stride=s, drop_rate=drop_rate)
            )
            self.in_ch = out_ch * TeacherBasicBlock.expansion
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


# =====================================================================
# 2. Архитектура ученика (<= 1k параметров, TinyDSCNN)
# =====================================================================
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


# =====================================================================
# 3. Загрузка данных (предзагрузка в RAM для максимальной скорости)
# =====================================================================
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


# =====================================================================
# 4. Лосс дистилляции и эпохи обучения / оценки
# =====================================================================
def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> torch.Tensor:
    hard_loss = F.cross_entropy(student_logits, targets)
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / temperature, dim=1),
        F.softmax(teacher_logits / temperature, dim=1),
        reduction="batchmean",
    ) * (temperature * temperature)
    return alpha * soft_loss + (1.0 - alpha) * hard_loss


def train_one_epoch_kd(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    temperature: float = 4.0,
    alpha: float = 0.7,
) -> Tuple[float, float]:
    student.train()
    teacher.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x_aug = gpu_batch_augment(x)

        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                teacher_logits = teacher(x_aug)

        student_logits = student(x_aug)
        loss = distillation_loss(
            student_logits,
            teacher_logits.float(),
            y,
            temperature=temperature,
            alpha=alpha,
        )
        loss.backward()
        optimizer.step()

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (student_logits.argmax(dim=1) == y).sum().item()
        total += bs

    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)

        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += bs

    return total_loss / total, 100.0 * correct / total


def train_student_with_teacher(
    arch_name: str = "tiny_dscnn_kd",
    limit_folder: str = "lim_1k",
    run_folder: str = "tiny_dscnn_kd",
    param_limit: int = 1000,
    teacher_rel_path: str = r"experiments\lim_12m\runs\with_dropout\teacher_12m_best.pt",
    epochs: int = 60,
    epoch_step: int = 5,
    batch_size: int = 128,
    lr: float = 0.015,
    weight_decay: float = 1e-4,
    temperature: float = 4.0,
    alpha: float = 0.7,
    seed: int = 42,
    num_workers: int = 0,
) -> None:
    assert epoch_step >= 1, "epoch_step должен быть >= 1"
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Устройство: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'} "
        f"| Запуск: {limit_folder}/runs/{run_folder} | Шаг: {epoch_step} эпох"
    )

    project_root = Path(r"C:\Project_CIFAR100")
    data_dir = project_root / "data"
    teacher_weights_path = project_root / teacher_rel_path
    if not teacher_weights_path.exists():
        raise FileNotFoundError(f"Не найдены веса учителя: {teacher_weights_path}")

    out_dir = project_root / "experiments" / limit_folder / "runs" / run_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    # Инициализация ученика и строгая проверка лимита 1k
    student = TinyDSCNN(num_classes=100).to(device)
    trainable_params = count_trainable_params(student)
    print(f"Ученик ({arch_name}): {trainable_params} / лимит: {param_limit} параметров")
    if trainable_params > param_limit:
        raise ValueError(f"Превышен лимит параметров: {trainable_params} > {param_limit}")

    # Инициализация и загрузка учителя (12M)
    teacher = ResNet18CIFAR100Teacher(
        num_classes=100, drop_rate=0.2, fc_drop_rate=0.3
    ).to(device)
    state_dict = torch.load(teacher_weights_path, map_location=device, weights_only=True)
    teacher.load_state_dict(state_dict)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    train_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    _, teacher_test_acc = evaluate_model(teacher, test_loader, device)
    print(
        f"Учитель загружен из: {teacher_weights_path.name} "
        f"| Проверка Test Acc учителя: {teacher_test_acc:.2f}%"
    )
    print(f"Каталог сохранения ученика: {out_dir}")

    optimizer = torch.optim.AdamW(
        student.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-4
    )

    config: Dict = {
        "architecture": arch_name,
        "student_backbone": "TinyDSCNN",
        "dataset": "CIFAR-100",
        "limit_folder": limit_folder,
        "run_folder": run_folder,
        "output_dir": str(out_dir),
        "param_limit": param_limit,
        "trainable_params": trainable_params,
        "distillation": True,
        "teacher_weights": str(teacher_weights_path),
        "teacher_test_acc": round(teacher_test_acc, 2),
        "kd_temperature": temperature,
        "kd_alpha": alpha,
        "epochs": epochs,
        "epoch_step": epoch_step,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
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
            train_loss, train_acc = train_one_epoch_kd(
                student=student,
                teacher=teacher,
                loader=train_loader,
                optimizer=optimizer,
                device=device,
                temperature=temperature,
                alpha=alpha,
            )
            test_loss, test_acc = evaluate_model(
                model=student,
                loader=test_loader,
                device=device,
            )
            scheduler.step()

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = block_end
            torch.save(student.state_dict(), best_weights_path)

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
            f"Блок {block_start:02d}-{block_end:02d}/{epochs:02d} | lr={current_lr:.5f} | "
            f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | "
            f"Best: {best_acc:.2f}% (ep {best_epoch})"
        )

    elapsed_sec = round(time.perf_counter() - start_time, 2)

    history = {
        "best_epoch": best_epoch,
        "best_acc": round(best_acc, 2),
        "teacher_test_acc": round(teacher_test_acc, 2),
        "elapsed_sec": elapsed_sec,
        "epoch_step": epoch_step,
        "blocks": history_rows,
    }

    with open(out_dir / f"{arch_name}_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    with open(out_dir / f"{arch_name}_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(
        f"Готово! Лучшая точность ученика (KD): {best_acc:.2f}% (эпоха {best_epoch}), "
        f"время: {elapsed_sec} с. Файлы в: {out_dir}"
    )


if __name__ == "__main__":
    train_student_with_teacher(epochs=60, epoch_step=5)