import pytest
import torch
from PIL import Image
from torch import nn

from src.model import FashionCNN
from src.predict import (
    CLASS_NAMES,
    load_model,
    predict_image,
)


class FixedLogitModel(nn.Module):
    """A model that always predicts the same class."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(
            images.size(0),
            len(CLASS_NAMES),
            device=images.device,
        )

        logits[:, 9] = 5.0

        return logits + self.anchor * 0


def test_predict_image(tmp_path) -> None:
    """Check that image prediction returns a valid result."""

    image_path = tmp_path / "sample.png"

    Image.new("RGB", (56, 56), color=(150, 80, 30)).save(
        image_path
    )

    model = FixedLogitModel()

    prediction = predict_image(image_path, model)

    assert prediction.class_name == "Ankle boot"
    assert 0 <= prediction.confidence <= 1


def test_predict_image_missing_file(tmp_path) -> None:
    """Check that a missing image raises FileNotFoundError."""

    image_path = tmp_path / "missing.png"
    model = FixedLogitModel()

    with pytest.raises(FileNotFoundError):
        predict_image(image_path, model)


def test_predict_image_invalid_file(tmp_path) -> None:
    """Check that an invalid image raises ValueError."""

    image_path = tmp_path / "invalid.png"
    image_path.write_text("This is not an image")

    model = FixedLogitModel()

    with pytest.raises(ValueError):
        predict_image(image_path, model)


def test_load_model(tmp_path) -> None:
    """Check that a saved CNN can be loaded correctly."""

    original_model = FashionCNN()

    checkpoint_path = tmp_path / "fashion_cnn.pth"

    torch.save(
        original_model.state_dict(),
        checkpoint_path,
    )

    loaded_model = load_model(
        checkpoint_path=str(checkpoint_path),
        device=torch.device("cpu"),
    )

    assert isinstance(loaded_model, FashionCNN)
    assert not loaded_model.training

    for name, parameter in original_model.state_dict().items():
        assert torch.equal(
            parameter,
            loaded_model.state_dict()[name],
        )
