import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomCrop,
    RandomHorizontalFlip,
    ToTensor,
)

def get_dataloaders(data_dir="data", batch_size=64, seed=42):
    normalize = Normalize(
        (0.4914, 0.4822, 0.4465),
        (0.2470, 0.2435, 0.2616),
    )
    train_transform = Compose([
        RandomCrop(32, padding=4),
        RandomHorizontalFlip(),
        ToTensor(),
        normalize,
    ])
    eval_transform = Compose([
        ToTensor(),
        normalize,
    ])

    train_dataset = CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    val_dataset = CIFAR10(
        root=data_dir, train=True, download=True, transform=eval_transform
    )
    test_data = CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_transform
    )

    indices = torch.randperm(
        len(train_dataset),
        generator=torch.Generator().manual_seed(seed),
    ).tolist()
    train_data = Subset(train_dataset, indices[:45_000])
    val_data = Subset(val_dataset, indices[45_000:])

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader