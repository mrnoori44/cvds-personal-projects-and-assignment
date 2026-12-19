import torch
from PIL import Image
from torch.utils.data import (
    Dataset,
    RandomSampler,
    SequentialSampler,
)

from src import data


class FakeFashionMNIST(Dataset):
    """A small replacement for Fashion-MNIST during testing."""

    def __init__(
        self,
        root: str,
        train: bool,
        download: bool,
        transform,
    ) -> None:
        self.train = train
        self.transform = transform

        self.images = [
            Image.new("L", (28, 28), color=128)
            for _ in range(4)
        ]
        self.labels = [0, 1, 2, 3]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = self.transform(self.images[index])

        return image, self.labels[index]


def test_get_data_loaders(monkeypatch, tmp_path) -> None:
    """Check that the data module creates valid DataLoaders."""

    monkeypatch.setattr(
        data.datasets,
        "FashionMNIST",
        FakeFashionMNIST,
    )

    train_loader, test_loader = data.get_data_loaders(
        data_dir=str(tmp_path),
        batch_size=2,
    )

    assert len(train_loader.dataset) == 4
    assert len(test_loader.dataset) == 4

    assert train_loader.dataset.train is True
    assert test_loader.dataset.train is False

    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)

    images, labels = next(iter(train_loader))

    assert images.shape == (2, 1, 28, 28)
    assert labels.shape == (2,)
    assert images.dtype == torch.float32
