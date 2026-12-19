# Fashion-MNIST Image Classifier

A Convolutional Neural Network (CNN) built with PyTorch to classify clothing images into 10 categories using the Fashion-MNIST dataset.

The project demonstrates a modular Python machine learning pipeline, including data preprocessing, model training, evaluation, image prediction, and automated testing.

## Features

- Fashion-MNIST dataset loading and preprocessing
- CNN architecture implemented using PyTorch
- Model training with Adam optimizer and Cross-Entropy Loss
- Model evaluation using accuracy, precision, recall, and F1-score
- Confusion matrix visualization
- Prediction on individual images
- Automated unit tests using pytest

## Model Architecture

The classifier consists of two convolutional blocks followed by a fully connected classification head.

| Layer                 | Configuration            |
| --------------------- | ------------------------ |
| Input                 | 1 × 28 × 28              |
| Convolutional Layer 1 | 32 filters, 3 × 3 kernel |
| Activation            | ReLU                     |
| Max Pooling           | 2 × 2                    |
| Convolutional Layer 2 | 64 filters, 3 × 3 kernel |
| Activation            | ReLU                     |
| Max Pooling           | 2 × 2                    |
| Flatten               | 64 × 7 × 7               |
| Fully Connected Layer | 128 neurons              |
| Dropout               | 0.3                      |
| Output Layer          | 10 classes               |

## Dataset

This project uses [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), a dataset of 70,000 grayscale clothing images.

The dataset contains 60,000 training images and 10,000 test images, each with a resolution of 28 × 28 pixels.

The ten categories are:

1. T-shirt/top
2. Trouser
3. Pullover
4. Dress
5. Coat
6. Sandal
7. Shirt
8. Sneaker
9. Bag
10. Ankle boot

The dataset is downloaded automatically through Torchvision when the data loaders are initialized.

## Project Structure

```text
fashion-classifier/
│
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── tests/
│   ├── conftest.py
│   ├── test_model.py
│   ├── test_data.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   └── test_predict.py
│
├── data/
├── outputs/
│
├── train.py
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

### Module Responsibilities

| Module                    | Description                                                    |
| ------------------------- | -------------------------------------------------------------- |
| `data.py`                 | Loads and preprocesses the dataset                             |
| `model.py`                | Defines the CNN architecture                                   |
| `train.py`                | Implements the training process                                |
| `evaluate.py`             | Calculates evaluation metrics and generates a confusion matrix |
| `predict.py`              | Loads the trained model and predicts individual images         |
| `train.py` (project root) | Entry point for model training                                 |
| `main.py`                 | Entry point for model evaluation                               |

## Requirements

- Python 3.10 or later
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- pytest

## Installation

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd fashion-classifier
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

For GPU-specific PyTorch installations, refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Usage

### 1. Train the model

Run the following command from the project root:

```bash
python train.py
```

The Fashion-MNIST dataset will be downloaded automatically if it is not already available.

The model is trained for five epochs using a learning rate of 0.001.

After training, the model weights are saved to:

```text
outputs/fashion_cnn.pth
```

### 2. Evaluate the model

After training, execute:

```bash
python main.py
```

The evaluation process calculates:

- Test loss
- Test accuracy
- Precision
- Recall
- F1-score

It also generates and saves a confusion matrix:

```text
outputs/confusion_matrix.png
```

### 3. Predict an image

To classify an individual clothing image, run:

```bash
python -m src.predict path/to/image.png
```

The prediction script loads the saved model, preprocesses the input image, and displays the predicted category and confidence score.

You can also specify a different model checkpoint:

```bash
python -m src.predict path/to/image.png --checkpoint outputs/fashion_cnn.pth
```

**Note:** The model is trained on small, centered, grayscale Fashion-MNIST images. External photographs may produce less reliable predictions because their appearance and backgrounds can differ significantly from the training data.

## Model Performance

The following results were obtained during one training run using five epochs:

| Metric            | Result |
| ----------------- | -----: |
| Training Accuracy | 92.10% |
| Test Accuracy     | 91.17% |
| Test Loss         | 0.2430 |
| Macro F1-score    |   0.91 |
| Weighted F1-score |   0.91 |

The model performs particularly well on trousers, bags, and footwear.

The Shirt category is more challenging, with an F1-score of 0.75, partly due to visual similarities between clothing categories.

These results are reported from one run and may vary with different training conditions.

## Testing

The project uses pytest for automated testing.

To run the complete test suite:

```bash
python -m pytest -v
```

The tests cover:

- CNN output shapes and numerical validity
- Dataset loading and preprocessing
- Training and model checkpoint saving
- Evaluation metrics and confusion matrix generation
- Image prediction and error handling
- Model checkpoint loading

The tests use synthetic data where appropriate, avoiding unnecessary dataset downloads and lengthy training operations.

## Future Improvements

- Experiment with different CNN architectures and hyperparameters.
- Improve classification performance for visually similar clothing categories.
- Add prediction visualizations.
- Introduce data augmentation to improve generalization.
- Explore model deployment through a simple web interface.
