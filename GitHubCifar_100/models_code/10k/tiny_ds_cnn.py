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
ARCH_NAME = "tiny_ds_cnn"


class DSConvBlock(nn.Module):
    """
    Depthwise Separable Convolution блок:
    Depthwise Conv 3x3 -> BN -> ReLU6 -> Pointwise Conv 1x1 -> BN -> ReLU6
    с остаточной связью (residual), когда совпадают размерности.
    """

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
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act1 = nn.ReLU6(inplace=True)

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.ReLU6(inplace=True)

        if stride == 1 and in_channels == out_channels:
            self.shortcut = nn.Identity()
        elif stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.depthwise(x)))
        out = self.bn2(self.pointwise(out))
        if self.shortcut is not None:
            out = out + self.shortcut(x)
        return self.act2(out)


class TinyDSCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 100,
        stage_channels: tuple[int, int, int] = (16, 24, 32),
        use_res_proj: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        c1, c2, c3 = stage_channels

        # Начальный слой 32x32 -> 32x32
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU6(inplace=True),
        )

        # Stage 1: 32x32
        b1 = [DSConvBlock(c1, c1, stride=1), DSConvBlock(c1, c1, stride=1)]
        self.stage1 = nn.Sequential(*b1)

        # Stage 2: 32x32 -> 16x16
        b2 = [
            DSConvBlock(c1, c2, stride=2)
            if use_res_proj
            else self._make_ds_no_shortcut(c1, c2, stride=2),
            DSConvBlock(c2, c2, stride=1),
        ]
        self.stage2 = nn.Sequential(*b2)

        # Stage 3: 16x16 -> 8x8
        b3 = [
            DSConvBlock(c2, c3, stride=2)
            if use_res_proj
            else self._make_ds_no_shortcut(c2, c3, stride=2),
            DSConvBlock(c3, c3, stride=1),
        ]
        self.stage3 = nn.Sequential(*b3)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(c3, num_classes)

        self._init_weights()

    @staticmethod
    def _make_ds_no_shortcut(in_c: int, out_c: int, stride: int) -> nn.Module:
        blk = DSConvBlock(in_c, out_c, stride=stride)
        blk.shortcut = None
        return blk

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
        feat = self.gap(x).flatten(1)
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


def fast_batch_augment(x: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """RandomCrop + RandomHorizontalFlip на тензорном батче."""
    _, _, h, w = x.shape

    if random.random() < 0.5:
        x = torch.flip(x, dims=[3])

    padded = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    top = random.randint(0, 2 * pad)
    left = random.randint(0, 2 * pad)
    return padded[:, :, top : top + h, left : left + w]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_cifar100(
    epochs: int = 100,
    batch_size: int = 128,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.1,
    seed: int = 42,
    data_dir: str = r"C:\Project_CIFAR100\data",
    base_save_dir: str = r"C:\Project_CIFAR100\experiments\lim_10k",
    arch_name: str = ARCH_NAME,
    stage_channels: tuple[int, int, int] = (16, 24, 32),
    use_res_proj: bool = False,
):
    set_seed(seed)
    data_path = Path(data_dir)
    out_path = Path(base_save_dir) / arch_name
    out_path.mkdir(parents=True, exist_ok=True)

    train_file, test_file = locate_cifar100_files(data_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"

    model = TinyDSCNN(
        num_classes=100,
        stage_channels=stage_channels,
        use_res_proj=use_res_proj,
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    config_file = out_path / "config.json"
    history_file = out_path / "history.json"
    weights_file = out_path / "best_model.pt"

    config = {
        "model": "TinyDSCNN",
        "arch_folder": arch_name,
        "dataset": "CIFAR-100",
        "param_limit": MAX_PARAMS,
        "optimizer": "AdamW",
        "augmentation": ["RandomCrop", "RandomHorizontalFlip"],
        "regularization": f"LabelSmoothing({label_smoothing}) + Dropout(0.1)",
        "conv_type": "DepthwiseConv3x3 + BN + ReLU6 + PointwiseConv1x1 + Residual + GAP",
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "stage_channels": list(stage_channels),
        "use_res_proj": use_res_proj,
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
            x = fast_batch_augment(x, pad=4)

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
        lr=2e-3,
        weight_decay=1e-2,
        label_smoothing=0.1,
        seed=42,
        data_dir=r"C:\Project_CIFAR100\data",
        base_save_dir=r"C:\Project_CIFAR100\experiments\lim_10k",
        arch_name="tiny_ds_cnn",
        stage_channels=(16, 24, 32),
        use_res_proj=False,
    )
