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
        return x, y, y, 1.0
    lam = float(np.random.beta(alpha, alpha))
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    return mixed_x, y, y[index], lam


def mixup_criterion(criterion, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float):
    return lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)


def train_cifar100(
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.8,
    num_workers: int = 0,
    data_dir: str = r"C:\Project_CIFAR100\data",
    save_dir: str = r"C:\Project_CIFAR100\experiments\lim_100k",
    stem_channels: int = 32,
    stage_channels: tuple[int, int, int] = (64, 96, 128),
    stage_blocks: tuple[int, int, int] = (3, 3, 2),
):
    data_path = Path(data_dir)
    out_path = Path(save_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_file, test_file = locate_cifar100_files(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    model = EfficientDSCNN(
        num_classes=100,
        stem_channels=stem_channels,
        stage_channels=stage_channels,
        stage_blocks=stage_blocks,
    ).to(device)
    total_p, trainable_p = count_params(model)
    assert trainable_p <= MAX_PARAMS, f"Лимит превышен: {trainable_p} > {MAX_PARAMS}"
    print(f"Device: {device} | Params: {trainable_p:,} / {MAX_PARAMS:,} (OK)")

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
        running_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=use_cuda)
            y = y.to(device, non_blocking=use_cuda)

            optimizer.zero_grad(set_to_none=True)

            use_mixup = (mixup_alpha > 0.0) and (np.random.rand() < mixup_prob)
            if use_mixup:
                x_in, y_a, y_b, lam = mixup_batch(x, y, alpha=mixup_alpha)
                logits = model(x_in)
                loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
                preds = logits.argmax(dim=1)
                batch_correct = lam * (preds == y_a).sum().item() + (1.0 - lam) * (preds == y_b).sum().item()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                preds = logits.argmax(dim=1)
                batch_correct = (preds == y).sum().item()

            loss.backward()
            optimizer.step()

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

    print(f"Done. Best Test Accuracy: {best_acc:.2f}% | Saved to: {out_path}")
    return model, best_acc


if __name__ == "__main__":
    train_cifar100(
        epochs=100,
        batch_size=128,
        lr=1e-3,
        weight_decay=1e-2,
        mixup_alpha=0.2,
        mixup_prob=0.8,
        num_workers=0,
        data_dir=r"C:\Project_CIFAR100\data",
        save_dir=r"C:\Project_CIFAR100\experiments\lim_100k",
        stem_channels=32,
        stage_channels=(64, 96, 128),
        stage_blocks=(3, 3, 2),
    )
