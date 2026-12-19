
from pathlib import Path

import torch

from src.data import get_data_loaders
from src.evaluate import evaluate_model, plot_confusion_matrix
from src.model import FashionCNN


def main() -> None:
    # Load test data
    _, test_loader = get_data_loaders()

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Initialize model
    model = FashionCNN()

    # Load trained weights
    checkpoint_path = Path("outputs/fashion_cnn.pth")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    state_dict = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    # Evaluate model
    results = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
    )

    # Display evaluation results
    print("\n--- Model Evaluation ---")
    print(f"Test Loss: {results.loss:.4f}")
    print(f"Test Accuracy: {results.accuracy:.2%}")

    print("\n--- Classification Report ---")
    print(results.report)

    # Generate confusion matrix
    plot_confusion_matrix(
        matrix=results.confusion_matrix,
        class_names=results.class_names,
    )

    print("\nConfusion matrix saved successfully.")


if __name__ == "__main__":
    main()
