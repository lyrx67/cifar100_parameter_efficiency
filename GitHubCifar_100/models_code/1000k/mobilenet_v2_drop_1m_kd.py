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


MAX_PARAMS = 1_000_000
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
        layers: List[nn.Module] = []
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


def compute_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    targets: torch.Tensor,
    hard_criterion: nn.Module,
    temperature: float = 3.0,
    kd_weight: float = 0.5,
) -> torch.Tensor:
    hard_loss = hard_criterion(student_logits, targets)
    log_p_student = F.log_softmax(student_logits / temperature, dim=1)
    p_teacher = F.softmax(teacher_logits.detach() / temperature, dim=1)
    soft_loss = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * (
        temperature ** 2
    )
    return (1.0 - kd_weight) * hard_loss + kd_weight * soft_loss


# ==============================================================================
# Ученик: MobileNetV2DropMax1M (архитектура без изменений)
# ==============================================================================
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


class InvertedResidualDrop(nn.Module):
    """Инвертированный блок MobileNetV2 с ReLU6, Dropout2d и residual-связью."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: float = 5.0,
        drop_rate: float = 0.05,
    ) -> None:
        super().__init__()
        self.stride = stride
        hidden_ch = int(round(in_ch * expand_ratio))
        self.use_res_connect = stride == 1 and in_ch == out_ch

        layers: List[nn.Module] = []
        if expand_ratio != 1.0:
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
        if drop_rate > 0.0:
            layers.append(nn.Dropout2d(p=drop_rate))

        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return x + out if self.use_res_connect else out


class MobileNetV2DropMax1M(nn.Module):
    """MobileNetV2 с дропаутом под максимальное заполнение лимита <= 1 000 000."""

    def __init__(
        self,
        num_classes: int = 100,
        stage_channels: Tuple[int, int, int, int, int] = (24, 36, 68, 100, 152),
        stage_depths: Tuple[int, int, int, int, int] = (1, 2, 3, 4, 2),
        stage_strides: Tuple[int, int, int, int, int] = (1, 2, 2, 1, 2),
        expand_ratio: float = 5.0,
        block_drop_rate: float = 0.05,
        head_drop_rate: float = 0.25,
    ) -> None:
        super().__init__()
        stem_ch = stage_channels[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU6(inplace=True),
        )

        features: List[nn.Module] = []
        in_ch = stem_ch
        for out_ch, depth, stride in zip(stage_channels, stage_depths, stage_strides):
            for idx in range(depth):
                s = stride if idx == 0 else 1
                exp = 1.0 if (out_ch == stem_ch and idx == 0) else expand_ratio
                features.append(
                    InvertedResidualDrop(
                        in_ch=in_ch,
                        out_ch=out_ch,
                        stride=s,
                        expand_ratio=exp,
                        drop_rate=block_drop_rate,
                    )
                )
                in_ch = out_ch

        self.features = nn.Sequential(*features)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_drop = nn.Dropout(p=head_drop_rate) if head_drop_rate > 0.0 else nn.Identity()
        self.fc = nn.Linear(in_ch, num_classes)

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.features(x)
        x = self.avgpool(x).flatten(1)
        x = self.head_drop(x)
        return self.fc(x)


def find_best_config_under_limit(
    max_params: int = MAX_PARAMS,
    num_classes: int = 100,
    block_drop_rate: float = 0.05,
    head_drop_rate: float = 0.25,
) -> Tuple[Tuple[int, int, int, int, int], Tuple[int, int, int, int, int], float, int]:
    """Подбирает самую ёмкую конфигурацию MobileNetV2 строго <= max_params."""
    stage_strides = (1, 2, 2, 1, 2)
    candidate_depths = [
        (1, 2, 3, 3, 2),
        (1, 2, 3, 4, 2),
        (1, 2, 4, 4, 2),
    ]
    candidate_expands = [4.0, 4.5, 5.0, 5.5, 6.0]

    best_cfg = None
    best_params = -1

    for depths in candidate_depths:
        for exp in candidate_expands:
            for c5 in range(136, 177, 4):
                c1 = 24
                c2 = max(32, int(round(c5 * 0.23 / 4)) * 4)
                c3 = max(56, int(round(c5 * 0.44 / 4)) * 4)
                c4 = max(88, int(round(c5 * 0.65 / 4)) * 4)
                channels = (c1, c2, c3, c4, c5)

                model = MobileNetV2DropMax1M(
                    num_classes=num_classes,
                    stage_channels=channels,
                    stage_depths=depths,
                    stage_strides=stage_strides,
                    expand_ratio=exp,
                    block_drop_rate=block_drop_rate,
                    head_drop_rate=head_drop_rate,
                )
                params = count_trainable_params(model)
                if best_params < params <= max_params:
                    best_params = params
                    best_cfg = (channels, depths, exp, params)

    assert best_cfg is not None, "Не удалось подобрать конфигурацию под лимит"
    return best_cfg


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
    hard_criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    cutout_size: int = 8,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    teacher: nn.Module | None = None,
    temperature: float = 3.0,
    kd_weight: float = 0.5,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    if teacher is not None:
        teacher.eval()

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
                if is_train and teacher is not None:
                    with torch.no_grad():
                        teacher_logits = teacher(x)
                    loss = compute_kd_loss(
                        student_logits=logits,
                        teacher_logits=teacher_logits,
                        targets=y,
                        hard_criterion=hard_criterion,
                        temperature=temperature,
                        kd_weight=kd_weight,
                    )
                else:
                    loss = hard_criterion(logits, y)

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


def train_mobilenet_v2_drop_max_kd(
    arch_name: str = "mobilenet_v2_drop_max_kd",
    epochs: int = 100,
    save_every: int = 5,
    batch_size: int = 128,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    label_smoothing: float = 0.1,
    block_drop_rate: float = 0.05,
    head_drop_rate: float = 0.25,
    cutout_size: int = 8,
    temperature: float = 3.0,
    kd_weight: float = 0.5,
    teacher_ckpt: Path = DEFAULT_TEACHER_CKPT,
    seed: int = 42,
    num_workers: int = 0,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    project_root = Path(r"C:\Project_CIFAR100")
    data_dir = project_root / "data"
    out_dir = project_root / "experiments" / "lim_1m" / arch_name
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_channels, stage_depths, expand_ratio, _ = find_best_config_under_limit(
        max_params=MAX_PARAMS,
        num_classes=100,
        block_drop_rate=block_drop_rate,
        head_drop_rate=head_drop_rate,
    )
    stage_strides = (1, 2, 2, 1, 2)

    model = MobileNetV2DropMax1M(
        num_classes=100,
        stage_channels=stage_channels,
        stage_depths=stage_depths,
        stage_strides=stage_strides,
        expand_ratio=expand_ratio,
        block_drop_rate=block_drop_rate,
        head_drop_rate=head_drop_rate,
    ).to(device)
    trainable_params = count_trainable_params(model)
    assert trainable_params <= MAX_PARAMS, (
        f"Лимит превышен: {trainable_params} > {MAX_PARAMS}"
    )

    teacher = load_frozen_teacher(teacher_ckpt, device=device)

    print(
        f"Архитектура: {arch_name} | Параметров: {trainable_params}/{MAX_PARAMS} "
        f"({100.0 * trainable_params / MAX_PARAMS:.2f}%) | "
        f"Учитель: wrn_28_4 (T={temperature}, kd_weight={kd_weight}) | "
        f"channels={stage_channels} | depths={stage_depths} | expand={expand_ratio} | "
        f"block_drop={block_drop_rate} | head_drop={head_drop_rate} | "
        f"Устройство: {device} | AMP: {use_amp}"
    )

    train_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    hard_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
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
        "arch_name": arch_name,
        "teacher_model": "wrn_28_4",
        "teacher_frozen": True,
        "teacher_ckpt": str(teacher_ckpt),
        "kd_start_epoch": 1,
        "temperature": temperature,
        "kd_weight": kd_weight,
        "limit_tag": "lim_1m",
        "max_params": MAX_PARAMS,
        "trainable_params": trainable_params,
        "stage_channels": list(stage_channels),
        "stage_depths": list(stage_depths),
        "stage_strides": list(stage_strides),
        "expand_ratio": expand_ratio,
        "block_drop_rate": block_drop_rate,
        "head_drop_rate": head_drop_rate,
        "label_smoothing": label_smoothing,
        "activation": "ReLU6",
        "cutout_size": cutout_size,
        "epochs": epochs,
        "save_every_epochs": save_every,
        "batch_size": batch_size,
        "optimizer": "SGD(nesterov=True)",
        "lr": lr,
        "momentum": momentum,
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
            hard_criterion,
            device,
            use_amp=use_amp,
            cutout_size=cutout_size,
            optimizer=optimizer,
            scaler=scaler,
            teacher=teacher,
            temperature=temperature,
            kd_weight=kd_weight,
        )
        _, test_acc = run_epoch(
            model,
            test_loader,
            hard_criterion,
            device,
            use_amp=use_amp,
            cutout_size=0,
            optimizer=None,
            scaler=None,
            teacher=None,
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
    train_mobilenet_v2_drop_max_kd(epochs=100, save_every=5)
