import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

from iris_classifier.data import load_data
from iris_classifier.model import create_model, train_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def train(
    test_size: float = 0.2,
    random_state: int = 42,
    output_dir: Path = OUTPUTS_DIR,
) -> float:
    """Train the Iris classifier and save evaluation results."""
    x_train, x_test, y_train, y_test = load_data(
        test_size=test_size,
        random_state=random_state,
    )

    model = create_model(random_state=random_state)
    model = train_model(model, x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, output_dir / "model.joblib")

    metrics = {
        "accuracy": float(accuracy),
        "test_size": test_size,
        "random_state": random_state,
    }

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    ConfusionMatrixDisplay.from_predictions(y_test, predictions)
    plt.savefig(output_dir / "confusion_matrix.png")
    plt.close()

    return accuracy


if __name__ == "__main__":
    accuracy = train()
    print(f"Accuracy: {accuracy:.3f}")
