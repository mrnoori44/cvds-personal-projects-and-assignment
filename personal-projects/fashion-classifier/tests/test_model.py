import torch

from src.model import FashionCNN


def test_model_output_shape() -> None:
    """Check that the model produces ten scores per image."""

    model = FashionCNN()

    images = torch.randn(4, 1, 28, 28)
    outputs = model(images)

    assert outputs.shape == (4, 10)


def test_model_outputs_are_finite() -> None:
    """Check that the model does not produce NaN or infinite values."""

    model = FashionCNN()

    images = torch.randn(4, 1, 28, 28)
    outputs = model(images)

    assert torch.isfinite(outputs).all()
