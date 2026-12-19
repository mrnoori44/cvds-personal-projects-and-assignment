
import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from src.model import FashionCNN


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


@dataclass
class Prediction:
    """Store the prediction result."""

    class_name: str
    confidence: float


def load_model(
    checkpoint_path: str = "outputs/fashion_cnn.pth",
    device: torch.device | None = None,
) -> FashionCNN:
    """Load a trained CNN from a checkpoint."""

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    checkpoint = Path(checkpoint_path)

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint}"
        )

    model = FashionCNN()

    state_dict = torch.load(
        checkpoint,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


def predict_image(
    image_path: str | Path,
    model: nn.Module,
) -> Prediction:
    """Predict the clothing category of an input image."""

    image_file = Path(image_path)

    if not image_file.is_file():
        raise FileNotFoundError(
            f"Image not found: {image_file}"
        )

    try:
        with Image.open(image_file) as image:
            image = image.convert("L")
            image_tensor = IMAGE_TRANSFORM(image).unsqueeze(0)

    except OSError as error:
        raise ValueError(
            f"Could not read image: {image_file}"
        ) from error

    device = next(model.parameters()).device
    image_tensor = image_tensor.to(device)

    model.eval()

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_class = probabilities.max(dim=1)

    class_index = predicted_class.item()

    return Prediction(
        class_name=CLASS_NAMES[class_index],
        confidence=confidence.item(),
    )


def main() -> None:
    """Run image classification from the command line."""

    parser = argparse.ArgumentParser(
        description="Classify a clothing image using a trained CNN."
    )

    parser.add_argument(
        "image_path",
        type=Path,
        help="Path to the input image.",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/fashion_cnn.pth",
        help="Path to the trained model checkpoint.",
    )

    args = parser.parse_args()

    model = load_model(args.checkpoint)
    prediction = predict_image(args.image_path, model)

    print("\n--- Prediction Result ---")
    print(f"Predicted category: {prediction.class_name}")
    print(f"Confidence: {prediction.confidence:.2%}")


if __name__ == "__main__":
    main()
