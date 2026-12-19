import torch
from torch import nn
from torch.optim import Adam

from src.train import train_one_epoch, train_model


def test_train_one_epoch(tiny_model, tiny_loader) -> None:
    """Check that one training epoch returns valid metrics."""

    device = torch.device("cpu")

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(tiny_model.parameters(), lr=0.001)

    loss, accuracy = train_one_epoch(
        model=tiny_model,
        train_loader=tiny_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
    )

    assert loss > 0
    assert 0 <= accuracy <= 1


def test_train_model_saves_checkpoint(
    tiny_model,
    tiny_loader,
    tmp_path,
) -> None:
    """Check that training saves the model checkpoint."""

    checkpoint_path = tmp_path / "models" / "model.pth"

    history = train_model(
        model=tiny_model,
        train_loader=tiny_loader,
        epochs=1,
        learning_rate=0.001,
        device=torch.device("cpu"),
        checkpoint_path=str(checkpoint_path),
    )

    assert checkpoint_path.is_file()
    assert len(history["loss"]) == 1
    assert len(history["accuracy"]) == 1

    assert history["loss"][0] > 0
    assert 0 <= history["accuracy"][0] <= 1
