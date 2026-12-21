
from sklearn.tree import DecisionTreeClassifier


def create_model(random_state: int = 42) -> DecisionTreeClassifier:
    """Create a Decision Tree classifier."""
    return DecisionTreeClassifier(random_state=random_state)


def train_model(
    model: DecisionTreeClassifier,
    x_train,
    y_train,
) -> DecisionTreeClassifier:
    """Train the classifier on the training data."""
    model.fit(x_train, y_train)
    return model
