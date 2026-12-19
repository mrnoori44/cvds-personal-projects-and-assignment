from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)
from sklearn.metrics import ConfusionMatrixDisplay
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EvaluationResults:
    """Store the results of model evaluation."""

    loss: float
    accuracy: float
    report: str
    confusion_matrix: np.ndarray
    class_names: list[str]


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device | None = None,
) -> EvaluationResults:
    """Evaluate the model on the test dataset."""

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    all_labels: list[int] = []
    all_predictions: list[int] = []
    num_classes = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size

            correct_predictions += (
                (predictions == labels).sum().item()
            )
            total_samples += batch_size

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

            num_classes = outputs.shape[1]

    if total_samples == 0:
        raise ValueError("The test dataset is empty.")

    test_loss = running_loss / total_samples
    test_accuracy = correct_predictions / total_samples

    class_names = getattr(test_loader.dataset, "classes", None)

    if class_names is None:
        class_names = [
            f"Class {index}" for index in range(num_classes)
        ]
    else:
        class_names = list(class_names)

    class_indices = list(range(num_classes))

    report = classification_report(
        all_labels,
        all_predictions,
        labels=class_indices,
        target_names=class_names,
        zero_division=0,
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=class_indices,
    )

    return EvaluationResults(
        loss=test_loss,
        accuracy=test_accuracy,
        report=report,
        confusion_matrix=matrix,
        class_names=class_names,
    )


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    output_path: str = "outputs/confusion_matrix.png",
) -> None:
    """Generate and save a confusion matrix visualization."""

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=class_names,
    )

    display.plot(
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
    )

    figure = display.ax_.figure
    figure.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    figure.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(figure)

