import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import train_test_split


_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ["KERAS_HOME"] = str(_REPO_ROOT / ".keras-cache")


CIFAR10_CLASSES: dict[int, str] = {
	0: "airplane",
	1: "automobile",
	2: "bird",
	3: "cat",
	4: "deer",
	5: "dog",
	6: "frog",
	7: "horse",
	8: "ship",
	9: "truck",
}


class Cifar10Data(NamedTuple):
	x_train: np.ndarray
	x_val: np.ndarray
	x_test: np.ndarray
	y_train: np.ndarray
	y_val: np.ndarray
	y_test: np.ndarray


def load_cifar10() -> Cifar10Data:
	"""Load CIFAR-10 arrays standardized with training-set channel statistics."""
	from tensorflow.keras.datasets import cifar10 # pyright: ignore[reportMissingImports]

	(x_train_full, y_train_full), (x_test, y_test) = cifar10.load_data()

	x_train, x_val, y_train, y_val = train_test_split(
		x_train_full,
		y_train_full,
		test_size=0.1,
		random_state=42,
		stratify=y_train_full.ravel(),
	)

	x_train, x_val, x_test = (
		x_train.astype("float32") / 255.0,
		x_val.astype("float32") / 255.0,
		x_test.astype("float32") / 255.0,
	)
	channel_mean = x_train.mean(axis=(0, 1, 2), keepdims=True)
	channel_std = x_train.std(axis=(0, 1, 2), keepdims=True)
	x_train, x_val, x_test = (
		(x_train - channel_mean) / channel_std,
		(x_val - channel_mean) / channel_std,
		(x_test - channel_mean) / channel_std,
	)
	y_train, y_val, y_test = y_train.ravel(), y_val.ravel(), y_test.ravel()

	return Cifar10Data(x_train, x_val, x_test, y_train, y_val, y_test)
