from pathlib import Path

import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch and return loss and accuracy."""

    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass and optimization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Track training metrics
        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("The training dataset is empty.")

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    epochs: int = 5,
    learning_rate: float = 0.001,
    device: torch.device | None = None,
    checkpoint_path: str = "outputs/fashion_cnn.pth",
) -> dict[str, list[float]]:
    """Train the CNN, track metrics, and save the trained model."""

    if epochs <= 0:
        raise ValueError("Number of epochs must be positive.")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "loss": [],
        "accuracy": [],
    }

    print(f"Training on: {device}")

    for epoch in range(epochs):
        epoch_loss, epoch_accuracy = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_accuracy)

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"| Loss: {epoch_loss:.4f} "
            f"| Accuracy: {epoch_accuracy:.2%}"
        )

    # Save the trained model's parameters
    output_path = Path(checkpoint_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), output_path)

    print(f"\nModel saved to: {output_path}")

    return history
