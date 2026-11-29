# %%
import os
from pathlib import Path

script_file = globals().get("__file__")
start_dir = Path(script_file).resolve().parent if script_file else Path.cwd().resolve()
repo_root = next(
	(candidate for candidate in (start_dir, *start_dir.parents) if (candidate / ".git").exists()),
	None,
)
if repo_root is None:
	raise RuntimeError(f"Could not locate the repository root from {start_dir}")

os.environ["KERAS_HOME"] = str(repo_root / ".keras-cache")

# %%
import numpy as np
from tensorflow.keras.datasets import cifar10 # pyright: ignore[reportMissingImports]
from sklearn.model_selection import train_test_split

# %%
(x_train_full, y_train_full), (x_test, y_test) = cifar10.load_data()

x_train, x_val, y_train, y_val = train_test_split(
	x_train_full,
	y_train_full,
	test_size=0.1,
	random_state=42,
	stratify=y_train_full.ravel(),
)

x_train, x_val, x_test = x_train.astype("float32") / 255.0, x_val.astype("float32") / 255.0, x_test.astype("float32") / 255.0 # normalize to [0, 1]
y_train, y_val, y_test = y_train.ravel(), y_val.ravel(), y_test.ravel() # (m,)

# %%

