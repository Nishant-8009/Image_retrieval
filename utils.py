import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

def get_dataset(name='cifar10', split='test', limit=2000, batch_size=64, seed=42):

    transform_ = T.Compose([
        T.ToTensor()
    ])

    # Dataset selection
    if name == 'cifar10':
        ds = torchvision.datasets.CIFAR10(
            root='./data',
            train=(split == 'train'),
            download=True,
            transform=transform_
        )

    elif name == 'mnist':
        ds = torchvision.datasets.MNIST(
            root='./data',
            train=(split == 'train'),
            download=True,
            transform=transform_
        )

    elif name == 'stl10':
        ds = torchvision.datasets.STL10(
            root='./data',
            split=split,  # 'train' or 'test'
            download=True,
            transform=transform_
        )

    else:
        raise ValueError("Unsupported dataset")

    # Fix randomness for reproducibility
    torch.manual_seed(seed)
    indices = torch.randperm(len(ds))[:limit]

    subset = Subset(ds, indices)

    loader = DataLoader(subset, batch_size=batch_size, shuffle=False)

    return subset, loader