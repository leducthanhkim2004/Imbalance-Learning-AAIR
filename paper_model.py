import argparse
import logging
import time
import os
from datetime import datetime
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models

from dataloader import create_dataloader 
from _density import compute_density_probability, extract_features
from _consistency import ConsistencyCalculator
from selection import select_samples
from _imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from _augmentation import get_Trival_Augmentation, get_week_augmentation
from config import get_args
from net.network import build_model


# Modified Resnet 18
class ResNet18_CIFAR(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = models.resnet18(weights=None)
        # kernel size to 3x3
        self.net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False) 
        # remove maxpool
        self.net.maxpool = nn.Identity()
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, x, return_features=False):
        # ResNet18 forward
        x = self.net.conv1(x) 
        x = self.net.bn1(x)
        x = self.net.relu(x)
        x = self.net.maxpool(x) 

        x = self.net.layer1(x)
        x = self.net.layer2(x)
        x = self.net.layer3(x)
        x = self.net.layer4(x)

        x = self.net.avgpool(x)
        features = torch.flatten(x, 1)  # 512-dim
        logits = self.net.fc(features)

        if return_features:
            return features, logits
        return logits


def validate(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets, *rest in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[1]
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
    
    for inputs, targets, *rest in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
            outputs = model(inputs)
            if isinstance(outputs, tuple):
                outputs = outputs[1]
            loss = criterion(outputs, targets)

        if scaler:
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
def setup_logger(log_path):
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # File handler
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.INFO)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s | %(message)s")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def main():
    args = get_args()
    os.makedirs("results", exist_ok=True)

    datasets = ["cifar10", "cifar100", "imbalance_cifar10", "imbalance_cifar100"]
    augmentations = ["trivial", "weak"]
    select_ratios = [None, 0.7, 0.8, 0.9]

    if args.dataset:
        datasets = [args.dataset]
    if args.augmentation:
        augmentations = [args.augmentation]
    if args.ratio is not None:
        select_ratios = [args.ratio]

    # ---- GPU fix ----
    if args.gpu is not None and torch.cuda.is_available():
        gpu_id = int(args.gpu)
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(gpu_id)
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")   # this one remains visible intentionally

    exp_id = 0

    for dataset_name in datasets:
        for augmentation in augmentations:
            for select_ratio in select_ratios:

                exp_id += 1
                args.dataset = dataset_name
                args.augmentation = augmentation
                args.ratio = select_ratio

                ratio_str = f"r{select_ratio}" if select_ratio is not None else "Baseline"
                exp_name = f"train_{dataset_name}_{augmentation}_{ratio_str}"
                log_filename = f"results/{exp_name}.log"

                # Skip completed experiments
                if os.path.exists(log_filename):
                    with open(log_filename, "r") as f:
                        if "Experiment Finished" in f.read():
                            print(f"[SKIP] {exp_name}")
                            continue

                # Create logger for this experiment
                logger = setup_logger(log_filename)

                logger.info(f"========== STARTING EXP {exp_id}: {exp_name} ==========")
                logger.info(f"Using device: {device}")
                logger.info(f"Arguments: {args}")
                # --- dataset & transforms ---
                mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                clean_transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std)
                ])

                train_transform, _ = (
                    get_Trival_Augmentation() if augmentation == "trivial" 
                    else get_week_augmentation()
                )

                # Dataset selection
                if dataset_name == "cifar10":
                    from _cifar10 import cifar10_dataset
                    dataset = cifar10_dataset(
                        root=args.data_dir,
                        train=True,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    val_dataset = cifar10_dataset(
                        root=args.data_dir,
                        train=False,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    num_classes = 10

                elif dataset_name == "cifar100":
                    from _cifar100 import cifar100_dataset
                    dataset = cifar100_dataset(
                        root=args.data_dir,
                        train=True,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    val_dataset = cifar100_dataset(
                        root=args.data_dir,
                        train=False,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    num_classes = 100

                elif dataset_name == "imbalance_cifar10":
                    dataset = IMBALANCECIFAR10(
                        root=args.data_dir,
                        train=True,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    val_dataset = IMBALANCECIFAR10(
                        root=args.data_dir,
                        train=False,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    num_classes = 10

                elif dataset_name == "imbalance_cifar100":
                    dataset = IMBALANCECIFAR100(
                        root=args.data_dir,
                        train=True,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    val_dataset = IMBALANCECIFAR100(
                        root=args.data_dir,
                        train=False,
                        transform=clean_transform,
                        target_transform=None,
                        download=True
                    )
                    num_classes = 100

                # ---- CLIP consistency ----
                p_con = np.ones(len(dataset))
                if select_ratio is not None:
                    logger.info("Calculating CLIP consistency...")
                    dataset.transform = clean_transform
                    cc = ConsistencyCalculator(device=device)
                    p_con = cc.calculate(dataset)
                    del cc
                    torch.cuda.empty_cache()

                # ---- model ----
                model = build_model(args)
                model.to(device)
                logger.info("=> Initializing backbone : resnet18")
                logger.info("=> Initializing classifier: dot_product_classifier")
                logger.info(f"=> Use GPU {args.gpu} for training")

                optimizer = optim.Adam(model.parameters(), lr=1e-3)
                criterion = nn.CrossEntropyLoss()
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)
                scaler = torch.amp.GradScaler('cuda')

                val_loader = torch.utils.data.DataLoader(
                    val_dataset,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.workers
                )

                # Initial train loader
                dataset.transform = train_transform
                current_indices = None

                train_loader, _ = create_dataloader(
                    train_dataset=dataset,
                    val_dataset=val_dataset,
                    batch_size=args.batch_size,
                    num_workers=args.workers,
                    select_indices=current_indices
                )

                # ---- Training Loop ----
                for epoch in range(1, args.epochs + 1):
                    t0 = time.time()

                    # ---- Dynamic selection ----
                    if select_ratio is not None and (epoch == 1 or epoch % 5 == 0):
                        logger.info(f"Dynamic sample selection at epoch {epoch}...")
                        if args.method == "dynamic_method":
                            logger.info(f"[Epoch {epoch}] Updating selection...")
                            dataset.transform = clean_transform

                            feats = extract_features(model, dataset, device, layer_name="avgpool")
                            p_rho = compute_density_probability(feats)
                            current_indices = select_samples(dataset, p_rho, p_con, select_ratio)

                            logger.info(f"Selected samples: {len(current_indices)}")

                            dataset.transform = train_transform
                            train_loader, _ = create_dataloader(
                                train_dataset=dataset,
                                val_dataset=val_dataset,
                                batch_size=args.batch_size,
                                num_workers=args.workers,
                                select_indices=current_indices
                            )

                        elif args.method == "random_method":
                            logger.info(f"[Epoch {epoch}] Random selection...")
                            current_indices = np.random.choice(len(dataset), int(len(dataset)*select_ratio), replace=False)
                            logger.info(f"Selected samples: {len(current_indices)}")

                            train_loader, _ = create_dataloader(
                                train_dataset=dataset,
                                val_dataset=val_dataset,
                                batch_size=args.batch_size,
                                num_workers=args.workers,
                                select_indices=current_indices
                            )

                    # ---- Train ----
                    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, criterion, scaler)

                    # ---- Validate ----
                    val_loss, val_acc = validate(model, val_loader, device, criterion)

                    scheduler.step()
                    elapsed = time.time() - t0

                    logger.info(
                        f"[EXP {exp_id}] Ep {epoch:03d} | "
                        f"TrLoss {train_loss:.4f} Acc {train_acc*100:.2f}% | "
                        f"ValLoss {val_loss:.4f} Acc {val_acc*100:.2f}% | "
                        f"Time {elapsed:.1f}s"
                    )
                logger.info(f"========== EXP {exp_id} Finished ==========")
                logger.info("Experiment Finished")

if __name__ == "__main__":
    main()
