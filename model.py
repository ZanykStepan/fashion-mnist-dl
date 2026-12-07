"""Models and class labels for Fashion-MNIST."""
from torch import nn

LABELS = (
    "Футболка / топ", "Штани", "Пуловер", "Сукня", "Пальто",
    "Сандалі", "Сорочка", "Кросівки", "Сумка", "Черевики",
)


def build_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 7 * 7, 64),
        nn.ReLU(),
        nn.Dropout(0.25),
        nn.Linear(64, 10),
    )


def build_baseline():
    return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
