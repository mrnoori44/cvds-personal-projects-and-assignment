import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@pytest.fixture
def tiny_loader() -> DataLoader:
    """Create a small synthetic dataset for testing."""

    generator = torch.Generator().manual_seed(42)

    images = torch.randn(
        8, 1, 28, 28, generator=generator
    )
    labels = torch.randint(
        0, 10, (8,), generator=generator
    )

    dataset = TensorDataset(images, labels)

    return DataLoader(dataset, batch_size=4)


@pytest.fixture
def tiny_model() -> nn.Module:
    """Create a lightweight model for testing."""

    torch.manual_seed(42)

    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 10),
    )
