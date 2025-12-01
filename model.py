
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.models import resnet18
from dataloader import create_dataloader
import os
import logging
from datetime import datetime

def build_model(num_classes, device):
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    return model

def validate(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item() * inputs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)
    return running_loss / total, correct / total
def train_one_epoch(model, loader, optimizer, device, criterion, scaler):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.cuda.amp.autocast(enabled=(device.type=="cuda")):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        if device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    return running_loss / total, correct / total
def setup_logger(args):
    # Create results folder if not exists
    os.makedirs("results", exist_ok=True)

    # Unique log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"results/train_{args.dataset}_{args.augmentation}_{timestamp}.log"

    # Create logger
    logger = logging.getLogger("train_logger")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # File handler
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger, log_filename
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data", help="dataset root")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--augmentation", default="weak", choices=["weak", "trivial"])
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--select-ratio", type=float, default=None, help="Ratio of data to select for training")
    args = parser.parse_args()

    # ✅ SETUP LOGGER
    logger, logfile = setup_logger(args)

    logger.info("========== TRAINING STARTED ==========")
    logger.info("Arguments:")
    for k, v in vars(args).items():
        logger.info(f"{k}: {v}")
    logger.info(f"Log file saved to: {logfile}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ✅ Model
    num_classes = 10 if args.dataset == "cifar10" else 100
    model = build_model(num_classes, device)
    logger.info(f"Model: ResNet18 | Num classes: {num_classes}")

    # ✅ Optimizer & loss
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

    # ✅ DataLoader
    train_loader, val_loader = create_dataloader(
        dataset_name=args.dataset,
        root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        augmentation_type=args.augmentation,
        download=False,
        select_ratio=args.select_ratio
    )

    logger.info(f"Train size: {len(train_loader.dataset)}")
    logger.info(f"Val size: {len(val_loader.dataset)}")

    scaler = torch.amp.GradScaler() if device.type == "cuda" else None

    # ✅ Training Loop
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, device, criterion, scaler=scaler
        )

        val_loss, val_acc = validate(
            model, val_loader, device, criterion
        )

        scheduler.step()
        elapsed = time.time() - t0

        msg = (
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"time: {elapsed:.1f}s | "
            f"train_loss: {train_loss:.4f} | train_acc: {train_acc:.4f} | "
            f"val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}"
        )

        print(msg)
        logger.info(msg)

    logger.info("========== TRAINING FINISHED ==========")
if __name__ == "__main__":
    main()