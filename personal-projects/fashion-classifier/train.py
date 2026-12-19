from src.data import get_data_loaders
from src.model import FashionCNN
from src.train import train_model


def main() -> None:
    """Load the data and train the Fashion-MNIST classifier."""

    train_loader, _ = get_data_loaders()

    model = FashionCNN()

    train_model(
        model=model,
        train_loader=train_loader,
        epochs=5,
        learning_rate=0.001,
    )


if __name__ == "__main__":
    main()
