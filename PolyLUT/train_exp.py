import argparse
import random
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polylut.conv_exp import ConvPolyLUTExpNet


CONFIGS: Dict[str, Dict[str, float]] = {
    "default": {
        "base_channels": 52,
        "input_percent": 0.2,
        "branch_count": 6,
        "conv_depth": 1,
        "max_selected_features": 8,
        "batch_size": 64,
        "epochs": 100,
        "learning_rate": 5e-3,
        "weight_decay": 0.0,
        "seed": 984237,
    }
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_cifar10_loaders(batch_size: int, train_limit: Optional[int], test_limit: Optional[int]):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_ds = datasets.CIFAR10(root="cifar10_data", train=True, download=True, transform=transform)
    test_ds = datasets.CIFAR10(root="cifar10_data", train=False, download=True, transform=transform)

    if train_limit is not None:
        train_ds = Subset(train_ds, list(range(train_limit)))
    if test_limit is not None:
        test_ds = Subset(test_ds, list(range(test_limit)))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader


def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in data_loader:
            data = data.to(device)
            target = target.to(device)
            logits = model(data)
            pred = logits.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.numel()
    return 100.0 * correct / max(1, total)


def train(model: nn.Module, train_cfg: Dict[str, float], options: Dict[str, object]) -> None:
    device = options["device"]
    train_loader, test_loader = make_cifar10_loaders(
        batch_size=int(train_cfg["batch_size"]),
        train_limit=options["train_limit"],
        test_limit=options["test_limit"],
    )

    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        betas=(0.5, 0.999),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    steps = len(train_loader)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=max(1, steps) * 100,
        T_mult=1,
    )
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    max_acc = 0.0

    for epoch in range(int(train_cfg["epochs"])):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_count = 0

        for data, target in train_loader:
            data = data.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            logits = model(data)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item() * data.shape[0]
            total_correct += (logits.argmax(dim=1) == target).sum().item()
            total_count += data.shape[0]

        avg_loss = total_loss / max(1, total_count)
        train_acc = 100.0 * total_correct / max(1, total_count)
        test_acc = evaluate(model, test_loader, device)

        if test_acc > max_acc:
            max_acc = test_acc
            torch.save(
                {
                    "model_dict": model.state_dict(),
                    "optim_dict": optimizer.state_dict(),
                    "test_accuracy": test_acc,
                    "epoch": epoch,
                },
                options["checkpoint_path"],
            )

        print(
            f"epoch={epoch + 1:03d} "
            f"train_loss={avg_loss:.4f} "
            f"train_acc={train_acc:.2f}% "
            f"test_acc={test_acc:.2f}% "
            f"best={max_acc:.2f}%"
        )


def build_model(cfg: Dict[str, float]) -> nn.Module:
    return ConvPolyLUTExpNet(
        num_classes=10,
        base_channels=int(cfg["base_channels"]),
        input_percent=float(cfg["input_percent"]),
        branch_count=int(cfg["branch_count"]),
        conv_depth=int(cfg["conv_depth"]),
        max_selected_features=int(cfg["max_selected_features"]),
        activation="hardtanh",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train exponential convolutional PolyLUT on CIFAR-10")
    parser.add_argument("--arch", type=str, choices=CONFIGS.keys(), default="default")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--base-channels", type=int, default=None)
    parser.add_argument("--input-percent", type=float, default=None)
    parser.add_argument("--branch-count", type=int, default=None)
    parser.add_argument("--conv-depth", type=int, default=None)
    parser.add_argument("--max-selected-features", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--checkpoint-path", type=str, default="exp_cifar10_best.pth")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = dict(CONFIGS[args.arch])

    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "base_channels": args.base_channels,
        "input_percent": args.input_percent,
        "branch_count": args.branch_count,
        "conv_depth": args.conv_depth,
        "max_selected_features": args.max_selected_features,
        "seed": args.seed,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value

    set_seed(int(cfg["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = build_model(cfg)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params}")

    options = {
        "device": device,
        "train_limit": args.train_limit,
        "test_limit": args.test_limit,
        "checkpoint_path": args.checkpoint_path,
    }

    train(model, cfg, options)


if __name__ == "__main__":
    main()
