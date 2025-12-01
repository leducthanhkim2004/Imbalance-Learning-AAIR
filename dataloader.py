import torch 
import torchvision.transforms as transforms
from _cifar10 import cifar10_dataset
from _cifar100 import cifar100_dataset
from torch.utils.data import DataLoader
from _augmentation import get_week_augmentation, get_Trival_Augmentation
import torch
from torch.utils.data import DataLoader
import numpy as np
def create_dataloader(
    dataset_name,
    root="/data",
    batch_size=128,
    num_workers=2,
    augmentation_type="weak",
    download=True,
    select_ratio = None
):

    # -------------------------------
    # 1. Choose augmentation
    # -------------------------------
    if augmentation_type == "weak":
        train_transform, test_transform = get_week_augmentation()

    elif augmentation_type == "trivial":
        train_transform, test_transform = get_Trival_Augmentation()

    else:
        raise ValueError(f"Unknown augmentation type: {augmentation_type}")

    # -------------------------------
    # 2. Choose dataset
    # -------------------------------
    if dataset_name == "cifar10":
        train_dataset = cifar10_dataset(
            root=root,
            train=True,
            download=download,
            transform=train_transform
        )

        val_dataset = cifar10_dataset(
            root=root,
            train=False,
            download=download,
            transform=test_transform
        )

    elif dataset_name == "cifar100":
        train_dataset = cifar100_dataset(
            root=root,
            train=True,
            download=download,
            transform=train_transform
        )

        val_dataset = cifar100_dataset(
            root=root,
            train=False,
            download=download,
            transform=test_transform
        )

    else:
        raise NotImplementedError(f"Dataset {dataset_name} is not implemented.")

    if select_ratio is not None:
        sampler = generate_random_selector(train_dataset, select_ratio)
    else:
        sampler =None
    # -------------------------------
    # 3. Create DataLoaders (CORRECT)
    # -------------------------------
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        sampler = sampler
    )

    val_loader = DataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
def generate_random_selector(dataset, select_ratio):
    """ Generate a random subset sampler for the dataset based on select_ratio """
    total_size = len(dataset)
    indicies = torch.randperm(total_size)
    train_size  = int (select_ratio * total_size)   
    assert(train_size > 0)
    print(train_size)
    train_indices = indicies[:train_size].tolist()
    sampler = torch.utils.data.SubsetRandomSampler(train_indices)
    return sampler
if __name__ == "__main__":
    train_loader, val_loader = create_dataloader(
        dataset_name="cifar10",
        root="./data",
        batch_size=64,
        num_workers=2,
        augmentation_type="weak",
        download=True,
        select_ratio=0.7
    )

    print(f"Number of training batches: {len(train_loader)}")
    print(f"Number of validation batches: {len(val_loader)}")