import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from mobilenet_v2_drop_1m import (
    MAX_PARAMS,
    MobileNetV2DropMax1M,
    count_trainable_params,
    get_dataloaders,
    run_epoch,
)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def continue_training_to_150(
    exp_dir: Path = Path(r"C:\Project_CIFAR100\experiments\lim_1m\mobilenet_v2_drop_max"),
    data_dir: Path = Path(r"C:\Project_CIFAR100\data"),
    extra_epochs: int = 50,
    save_every: int = 5,
    lr: float = 0.015,
    eta_min: float = 1e-5,
    seed: int = 42,
    num_workers: int = 0,
) -> None:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    ckpt_path = exp_dir / "best_model.pt"
    history_path = exp_dir / "history.json"
    config_path = exp_dir / "config.json"

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Не найден чекпоинт: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    cfg: Dict = ckpt.get("config", {})
    if not cfg and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))

    model = MobileNetV2DropMax1M(
        num_classes=100,
        stage_channels=tuple(cfg["stage_channels"]),
        stage_depths=tuple(cfg["stage_depths"]),
        stage_strides=tuple(cfg["stage_strides"]),
        expand_ratio=cfg["expand_ratio"],
        block_drop_rate=cfg.get("block_drop_rate", 0.05),
        head_drop_rate=cfg.get("head_drop_rate", 0.25),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    trainable_params = count_trainable_params(model)
    assert trainable_params <= MAX_PARAMS, (
        f"Лимит превышен: {trainable_params} > {MAX_PARAMS}"
    )

    history: List[Dict] = []
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))

    start_epoch = len(history) + 1
    target_total_epochs = start_epoch + extra_epochs - 1
    best_acc = float(
        ckpt.get("best_acc", max((h.get("best_acc", h["test_acc"]) for h in history), default=-1.0))
    )

    print(
        f"Дообучение: эпохи {start_epoch}..{target_total_epochs} (+{extra_epochs}) | "
        f"Параметров: {trainable_params}/{MAX_PARAMS} | Стартовый Best: {best_acc:.2f}% | "
        f"lr={lr} -> {eta_min}"
    )

    train_loader, test_loader = get_dataloaders(
        data_dir=data_dir,
        batch_size=int(cfg.get("batch_size", 128)),
        num_workers=num_workers,
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=float(cfg.get("momentum", 0.9)),
        nesterov=True,
        weight_decay=float(cfg.get("weight_decay", 5e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=extra_epochs, eta_min=eta_min
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cutout_size = int(cfg.get("cutout_size", 8))
    start_time = time.perf_counter()

    for step in range(1, extra_epochs + 1):
        epoch = start_epoch + step - 1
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
                    "config": cfg,
                },
                ckpt_path,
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

        if step % save_every == 0 or step == extra_epochs:
            history_path.write_text(
                json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(
                f"Эпоха {epoch:03d}/{target_total_epochs:03d} | lr={current_lr:.5f} | "
                f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}% | "
                f"Best: {best_acc:.2f}%"
            )

    cfg["total_epochs_trained"] = len(history)
    cfg["continued_extra_epochs"] = extra_epochs
    cfg["continue_lr"] = lr
    config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.perf_counter() - start_time, 2)
    print(
        f"Готово до {target_total_epochs} эпох | Best Test Acc: {best_acc:.2f}% | "
        f"Время дообучения: {elapsed} с"
    )


if __name__ == "__main__":
    continue_training_to_150(extra_epochs=50, save_every=5, lr=0.015)
