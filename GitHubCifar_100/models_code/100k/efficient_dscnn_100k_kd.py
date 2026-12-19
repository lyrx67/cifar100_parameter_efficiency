import json
from pathlib import Path
import pickle
import tarfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

MAX_PARAMS = 100_000
ARCH_NAME = "efficient_dscnn_kd"
DEFAULT_TEACHER_CKPT = Path(
    r"C:\Project_CIFAR100\experiments\lim_5kk\wrn_28_4\best_model.pt"
)


# ==============================================================================
# Замороженный учитель: WideResNet-28-4 (wrn_28_4)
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
        return out + self.shortcut(x)


class WideResNet(nn.Module):
    def __init__(
        self,
        depth: int = 28,
        widen_factor: int = 4,
        num_classes: int = 100,
        dropout_p: float = 0.2,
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

    def _make_layer(
        self,
        block: type[WideBasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
        dropout_p: float,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers: list[nn.Module] = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, dropout_p=dropout_p))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.relu(self.bn_last(out), inplace=True)
        out = F.adaptive_avg_pool2d(out, output_size=1).flatten(1)
        return self.fc(out)


def load_frozen_teacher(teacher_ckpt_path: Path, device: torch.device) -> WideResNet:
    if not teacher_ckpt_path.exists():
        raise FileNotFoundError(f"Не найден чекпоинт учителя: {teacher_ckpt_path}")

    try:
        ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(teacher_ckpt_path, map_location=device)

    cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}

    teacher = WideResNet(
        depth=int(cfg.get("depth", 28)),
        widen_factor=int(
            cfg.get("effective_widen_factor", cfg.get("requested_widen_factor", 4))
        ),
        num_classes=int(cfg.get("num_classes", 100)),
        dropout_p=float(cfg.get("dropout_p", 0.2)),
    ).to(device)

    state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    teacher.load_state_dict(state_dict, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher


def kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 3.0,
) -> torch.Tensor:
    log_p_student = F.log_softmax(student_logits / temperature, dim=1)
    p_teacher = F.softmax(teacher_logits.detach() / temperature, dim=1)
    return F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (temperature ** 2)


# ==============================================================================
# Ученик: EfficientDSCNN (архитектура без изменений)
# ==============================================================================
class DSConvBlock(nn.Module):
    """Depthwise 3x3 + Pointwise 1x1 с BatchNorm, активацией и опциональным residual shortcut."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.bn_dw = nn.BatchNorm2d(in_channels)

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn_pw = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

        self.use_residual = (stride == 1) and (in_channels == out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn_dw(self.depthwise(x)))
        out = self.bn_pw(self.pointwise(out))
        if self.use_residual:
            out = out + x
        return self.act(out)


class EfficientDSCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        stem_channels: int = 32,
        stage_channels: tuple[int, int, int] = (64, 96, 128),
        stage_blocks: tuple[int, int, int] = (3, 3, 2),
    ):
        super().__init__()
        c1, c2, c3 = stage_channels
        b1, b2, b3 = stage_blocks

        # Компактный стартовый слой 3x3 (stride=1), сохраняет разрешение 32x32
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_channels),
            nn.SiLU(inplace=True),
        )

        # Stage 1: 32x32 -> 32x32
        s1 = [DSConvBlock(stem_channels, c1, stride=1)]
        for _ in range(1, b1):
            s1.append(DSConvBlock(c1, c1, stride=1))
        self.stage1 = nn.Sequential(*s1)

        # Stage 2: 32x32 -> 16x16
        s2 = [DSConvBlock(c1, c2, stride=2)]
        for _ in range(1, b2):
            s2.append(DSConvBlock(c2, c2, stride=1))
        self.stage2 = nn.Sequential(*s2)

        # Stage 3: 16x16 -> 8x8
        s3 = [DSConvBlock(c2, c3, stride=2)]
        for _ in range(1, b3):
            s3.append(DSConvBlock(c3, c3, stride=1))
        self.stage3 = nn.Sequential(*s3)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(c3, num_classes)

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
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).flatten(1)
        return self.fc(x)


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


class RawCIFAR100Dataset(Dataset):
    def __init__(self, pickle_path: Path, transform=None):
        with open(pickle_path, "rb") as f:
            entry = pickle.load(f, encoding="latin1")

        raw_data = np.asarray(entry["data"], dtype=np.uint8)
        self.images = raw_data.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        self.targets = [int(x) for x in entry["fine_labels"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        target = self.targets[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2):
    if alpha <= 0.0:
        index = torch.arange(x.size(0), device=x.device)
        return x, y, y, index, 1.0
    lam = float(np.random.beta(alpha, alpha))
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    return mixed_x, y, y[index], index, lam


def mixup_criterion(criterion, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float):
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


def train_cifar100_kd(
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.8,
    temperature: float = 3.0,
    kd_weight: float = 0.5,
    use_amp: bool = True,
    teacher_ckpt: str = str(DEFAULT_TEACHER_CKPT),
    num_workers: int = 0,
    data_dir: str = r"C:\Project_CIFAR100\data",
    save_dir: str = r"C:\Project_CIFAR100\experiments\lim_100k",
    arch_name: str = ARCH_NAME,
    stem_channels: int = 32,
    stage_channels: tuple[int, int, int] = (64, 96, 128),
    stage_blocks: tuple[int, int, int] = (3, 3, 2),
):
    data_path = Path(data_dir)
    out_path = Path(save_dir) / arch_name
    out_path.mkdir(parents=True, exist_ok=True)

    train_file, test_file = locate_cifar100_files(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True

    amp_enabled = bool(use_amp and use_cuda)
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    model = EfficientDSCNN(
        num_classes=100,
        stem_channels=stem_channels,
        stage_channels=stage_channels,
        stage_blocks=stage_blocks,
    ).to(device)
    total_p, trainable_p = count_params(model)
    assert trainable_p <= MAX_PARAMS, f"Лимит превышен: {trainable_p} > {MAX_PARAMS}"

    teacher = load_frozen_teacher(Path(teacher_ckpt), device=device)

    print(
        f"Device: {device} | AMP: {amp_enabled} | "
        f"Student Params: {trainable_p:,} / {MAX_PARAMS:,} (OK) | "
        f"Teacher: wrn_28_4 (from epoch 1, T={temperature}, kd_weight={kd_weight})"
    )
    print(f"Save directory: {out_path}")

    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)

    train_transform = T.Compose([
        T.ToPILImage(),
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    test_transform = T.Compose([
        T.ToPILImage(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_set = RawCIFAR100Dataset(train_file, transform=train_transform)
    test_set = RawCIFAR100Dataset(test_file, transform=test_transform)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    config = {
        "model": "EfficientDSCNN",
        "arch_folder": arch_name,
        "teacher_model": "wrn_28_4",
        "teacher_frozen": True,
        "teacher_ckpt": str(teacher_ckpt),
        "kd_start_epoch": 1,
        "temperature": temperature,
        "kd_weight": kd_weight,
        "amp_enabled": amp_enabled,
        "dataset": "CIFAR-100",
        "param_limit": MAX_PARAMS,
        "optimizer": "AdamW",
        "augmentation": ["RandomCrop", "RandomHorizontalFlip", "MixUp"],
        "conv_type": "Depthwise3x3 + Pointwise1x1",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "mixup_alpha": mixup_alpha,
        "mixup_prob": mixup_prob,
        "stem_channels": stem_channels,
        "stage_channels": list(stage_channels),
        "stage_blocks": list(stage_blocks),
        "total_params": total_p,
        "trainable_params": trainable_p,
        "device": str(device),
    }
    with open(out_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    history = []
    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        teacher.eval()
        running_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)

            optimizer.zero_grad(set_to_none=True)

            use_mixup = (mixup_alpha > 0.0) and (np.random.rand() < mixup_prob)
            if use_mixup:
                x_in, y_a, y_b, perm_idx, lam = mixup_batch(x, y, alpha=mixup_alpha)
            else:
                x_in, y_a, y_b, perm_idx, lam = x, y, y, None, 1.0

            with torch.no_grad():
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    teacher_logits_clean = teacher(x)
                    if use_mixup:
                        teacher_logits_mix = lam * teacher_logits_clean + (1.0 - lam) * teacher_logits_clean[perm_idx]
                    else:
                        teacher_logits_mix = teacher_logits_clean

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(x_in)
                if use_mixup:
                    hard_loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                    preds = logits.argmax(dim=1)
                    batch_correct = lam * (preds == y_a).sum().item() + (1.0 - lam) * (preds == y_b).sum().item()
                else:
                    hard_loss = criterion(logits, y)
                    preds = logits.argmax(dim=1)
                    batch_correct = (preds == y).sum().item()

                soft_loss = kd_kl_loss(logits, teacher_logits_mix, temperature=temperature)
                loss = (1.0 - kd_weight) * hard_loss + kd_weight * soft_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * y.size(0)
            correct += batch_correct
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
                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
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
                out_path / "best_model.pt",
            )

        history.append({
            "epoch": epoch,
            "lr": cur_lr,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 2),
            "test_acc": round(test_acc, 2),
            "best_acc": round(best_acc, 2),
        })

        with open(out_path / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            elapsed = time.time() - start_time
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lr={cur_lr:.6f} | "
                f"loss={train_loss:.4f} | train_acc={train_acc:.2f}% | "
                f"test_acc={test_acc:.2f}% | best={best_acc:.2f}% | {elapsed:.1f}s"
            )

    print(f"Done (KD). Best Test Accuracy: {best_acc:.2f}% | Saved to: {out_path}")
    return model, best_acc


if __name__ == "__main__":
    train_cifar100_kd(
        epochs=100,
        batch_size=128,
        lr=1e-3,
        weight_decay=1e-2,
        mixup_alpha=0.2,
        mixup_prob=0.8,
        temperature=3.0,
        kd_weight=0.5,
        use_amp=True,
        teacher_ckpt=str(DEFAULT_TEACHER_CKPT),
        num_workers=0,
        data_dir=r"C:\Project_CIFAR100\data",
        save_dir=r"C:\Project_CIFAR100\experiments\lim_100k",
        arch_name="efficient_dscnn_kd",
        stem_channels=32,
        stage_channels=(64, 96, 128),
        stage_blocks=(3, 3, 2),
    )
