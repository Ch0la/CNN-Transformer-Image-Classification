import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, Normalize, ToTensor

def get_dataloaders(data_dir="data", batch_size=64, seed=42):
    transform = Compose([
        ToTensor(),
        Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    full_train = CIFAR10(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_data = CIFAR10(
        root=data_dir, train=False, download=True, transform=transform
    )

    train_data, val_data = random_split(
        full_train,
        [45_000, 5_000],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader