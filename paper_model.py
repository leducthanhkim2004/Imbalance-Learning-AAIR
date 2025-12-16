import argparse
import logging
import time
import os
import numpy as np
import wandb

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms

from dataloader import create_dataloader
from _density import compute_density_probability, extract_features
from _consistency import ConsistencyCalculator
from selection import select_samples
from _imbalance_cifar import IMBALANCECIFAR10, IMBALANCECIFAR100
from _augmentation import get_Trival_Augmentation, get_week_augmentation
from config import get_args
from net.network import build_model
from _training import train_one_epoch, validate, setup_logger
from _sampling import SamplerFactory


def filter_class_idxs(dataset, selected_indices):
    targets = dataset.targets
    num_classes = int(np.max(targets)) + 1
    class_idxs = [[] for _ in range(num_classes)]
    for idx in selected_indices:
        class_idxs[targets[idx]].append(idx)
    return class_idxs


def main():
    args = get_args()
    os.makedirs("results", exist_ok=True)
    k =[20,50]
    augmentations= ['trivial','week']
    sampling_methods=["dynamic_method"]
    selection_ratios =[0.7,0.8,0.9]
    for ki in k:
        for aug in augmentations:
            for sampling_method in sampling_methods:
                for ratio in selection_ratios:
                    args.k=ki
                    args.augmentation=aug
                    args.sampling = sampling_method
                    args.ratio=ratio
                    # ---- GPU fix ----
                    if args.gpu is not None and torch.cuda.is_available():
                        gpu_id = int(args.gpu)
                        device = torch.device(f"cuda:{gpu_id}")
                        torch.cuda.set_device(gpu_id)
                    else:
                        device = torch.device("cpu")

                    print(f"Using device: {device}")

                    # ---- wandb init ----
                    wandb.init(
                        project="imbalanced-learning",
                        name=f"{args.dataset}_{args.sampling}_r{args.ratio}",
                        config=vars(args),
                    )

                    # ---- Logger ----
                    log_filename = f"results/train_{args.dataset}.log"
                    logger = setup_logger(log_filename)

                    # ---- Transforms ----
                    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
                    clean_transform = transforms.Compose(
                        [transforms.ToTensor(), transforms.Normalize(mean, std)]
                    )

                    train_transform, _ = (
                        get_Trival_Augmentation()
                        if args.augmentation == "trivial"
                        else get_week_augmentation()
                    )

                    # ---- Dataset ----
                    if args.dataset == "cifar10":
                        from _cifar10 import cifar10_dataset
                        dataset = cifar10_dataset(args.data_dir, train=True, transform=clean_transform)
                        val_dataset = cifar10_dataset(args.data_dir, train=False, transform=clean_transform)

                    elif args.dataset == "cifar100":
                        from _cifar100 import cifar100_dataset
                        dataset = cifar100_dataset(args.data_dir, train=True, transform=clean_transform)
                        val_dataset = cifar100_dataset(args.data_dir, train=False, transform=clean_transform)

                    elif args.dataset == "imbalance_cifar10":
                        dataset = IMBALANCECIFAR10(args.data_dir, train=True, transform=clean_transform)
                        val_dataset = IMBALANCECIFAR10(args.data_dir, train=False, transform=clean_transform)

                    elif args.dataset == "imbalance_cifar100":
                        dataset = IMBALANCECIFAR100(args.data_dir, train=True, transform=clean_transform)
                        val_dataset = IMBALANCECIFAR100(args.data_dir, train=False, transform=clean_transform)

                    else:
                        raise ValueError(f"Unknown dataset {args.dataset}")

                    wandb.log({
                        "dataset/size": len(dataset),
                        "dataset/num_classes": int(np.max(dataset.targets)) + 1,
                    })

                    val_loader = torch.utils.data.DataLoader(
                        val_dataset,
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=args.workers
                    )

                    p_con = np.ones(len(dataset))
                    if args.ratio is not None:
                        cc = ConsistencyCalculator(device=device)
                        p_con = cc.calculate(dataset)
                        del cc
                        torch.cuda.empty_cache()

                    model = build_model(args).to(device)
                    optimizer = optim.Adam(model.parameters(), lr=1e-3)
                    criterion = nn.CrossEntropyLoss()
                    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.1)
                    scaler = torch.amp.GradScaler("cuda")

                    sampler_factory = SamplerFactory()

                    dataset.transform = train_transform
                    train_loader = torch.utils.data.DataLoader(
                        dataset,
                        batch_size=args.batch_size,
                        shuffle=True,
                        num_workers=args.workers,
                        pin_memory=True
                    )

                    current_indices = None

                    for epoch in range(1, args.epochs + 1):
                        t0 = time.time()

                        if args.ratio is not None and (epoch == 1 or epoch % 5 == 0):
                            dataset.transform = clean_transform
                            feats = extract_features(model, dataset, device, layer_name="avgpool")
                            p_rho = compute_density_probability(feats, args.k)

                            current_indices = select_samples(dataset, p_rho, p_con, args.ratio)

                            class_idxs = filter_class_idxs(dataset, current_indices)
                            sampler = sampler_factory.get(
                                class_idxs=class_idxs,
                                batch_size=args.batch_size,
                                n_batches=args.n_batches,
                                alpha=args.alpha,
                                kind="random" if args.sampling == "WeightedRandomSampler" else "fixed",
                            )

                            dataset.transform = train_transform
                            train_loader = torch.utils.data.DataLoader(
                                dataset,
                                batch_sampler=sampler,
                                num_workers=args.workers,
                                pin_memory=True
                            )

                            wandb.log(
                                {
                                    "selection/num_selected": len(current_indices),
                                    "selection/ratio_actual": len(current_indices) / len(dataset),
                                },
                                step=epoch
                            )

                        train_loss, train_acc = train_one_epoch(
                            model, train_loader, optimizer, device, criterion, scaler
                        )

                        val_loss, val_acc = validate(model, val_loader, device, criterion)
                        scheduler.step()

                        elapsed = time.time() - t0

                        wandb.log(
                            {
                                "train/loss": train_loss,
                                "train/accuracy": train_acc * 100,
                                "val/loss": val_loss,
                                "val/accuracy": val_acc * 100,
                                "learning_rate": optimizer.param_groups[0]["lr"],
                                "epoch_time": elapsed,
                            },
                            step=epoch
                        )

                    wandb.finish()


if __name__ == "__main__":
    main()
