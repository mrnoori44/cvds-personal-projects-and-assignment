import matplotlib

matplotlib.use("Agg")

from src.evaluate import (
    evaluate_model,
    plot_confusion_matrix,
)


def test_evaluate_model(tiny_model, tiny_loader) -> None:
    """Check that model evaluation returns valid results."""

    results = evaluate_model(
        model=tiny_model,
        test_loader=tiny_loader,
    )

    assert results.loss > 0
    assert 0 <= results.accuracy <= 1

    assert results.confusion_matrix.shape == (10, 10)
    assert results.confusion_matrix.sum() == 8

    assert len(results.class_names) == 10
    assert "macro avg" in results.report

    assert not tiny_model.training


def test_plot_confusion_matrix(
    tiny_model,
    tiny_loader,
    tmp_path,
) -> None:
    """Check that the confusion matrix is saved correctly."""

    results = evaluate_model(tiny_model, tiny_loader)

    output_path = tmp_path / "plots" / "confusion_matrix.png"

    plot_confusion_matrix(
        matrix=results.confusion_matrix,
        class_names=results.class_names,
        output_path=str(output_path),
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 0
