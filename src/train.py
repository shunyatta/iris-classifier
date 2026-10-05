from iris_classifier.train import train

__all__ = ["train"]


if __name__ == "__main__":
    accuracy = train()
    print(f"Accuracy: {accuracy:.3f}")
