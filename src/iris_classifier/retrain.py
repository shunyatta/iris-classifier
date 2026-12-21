
import csv
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score

from iris_classifier.data import load_data
from iris_classifier.model import create_model, train_model

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
VERSIONS_DIR = OUTPUTS_DIR / "versions"
NEW_DATA_PATH = PROJECT_ROOT / "data" / "new_iris.csv"

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

SPECIES = {
    "setosa": 0,
    "versicolor": 1,
    "virginica": 2,
}


def load_new_data():
    """Load and validate new labeled Iris data from CSV."""
    if not NEW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"New data file not found: {NEW_DATA_PATH}"
        )

    x_new = []
    y_new = []

    with open(NEW_DATA_PATH, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        required_columns = FEATURES + ["species"]

        if reader.fieldnames is None or not set(required_columns).issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"CSV must contain columns: {required_columns}"
            )

        for row in reader:
            try:
                features = [float(row[column]) for column in FEATURES]
                species = row["species"].strip().lower()

                if species not in SPECIES:
                    raise ValueError(f"Unknown species: {species}")

                if not all(np.isfinite(features)):
                    raise ValueError("Features must be finite numbers")

                x_new.append(features)
                y_new.append(SPECIES[species])

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid data in CSV row: {row}"
                ) from error

    if len(x_new) < 5:
        raise ValueError(
            "At least 5 valid new observations are required."
        )

    return np.asarray(x_new), np.asarray(y_new)


def retrain(random_state: int = 42) -> dict:
    """Train a candidate model and publish it only if quality is not worse."""
    current_model_path = OUTPUTS_DIR / "model.joblib"

    if not current_model_path.exists():
        raise FileNotFoundError(
            "Current model not found. Run the initial training first."
        )

    x_new, y_new = load_new_data()

    x_train, x_test, y_train, y_test = load_data(
        test_size=0.2,
        random_state=random_state,
    )

    current_model = joblib.load(current_model_path)
    current_accuracy = accuracy_score(
        y_test,
        current_model.predict(x_test),
    )

    x_combined = np.vstack([x_train, x_new])
    y_combined = np.concatenate([y_train, y_new])

    candidate_model = create_model(random_state=random_state)
    candidate_model = train_model(
        candidate_model,
        x_combined,
        y_combined,
    )

    candidate_accuracy = accuracy_score(
        y_test,
        candidate_model.predict(x_test),
    )

    accepted = candidate_accuracy >= current_accuracy

    result = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "new_observations": len(x_new),
        "current_accuracy": float(current_accuracy),
        "candidate_accuracy": float(candidate_accuracy),
        "accepted": accepted,
    }

    if accepted:
        VERSIONS_DIR.mkdir(parents=True, exist_ok=True)

        version = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_path = VERSIONS_DIR / f"model_{version}.joblib"

        joblib.dump(candidate_model, version_path)
        joblib.dump(candidate_model, current_model_path)

        result["version"] = version
        result["model_path"] = str(version_path)

        with open(
            VERSIONS_DIR / f"metrics_{version}.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(result, file, indent=4, ensure_ascii=False)

        print("New model accepted and published.")

    else:
        print("New model rejected. Previous model remains active.")

    print(f"Current accuracy: {current_accuracy:.3f}")
    print(f"Candidate accuracy: {candidate_accuracy:.3f}")

    return result


if __name__ == "__main__":
    retrain()
