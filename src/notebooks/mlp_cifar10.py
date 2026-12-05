# %%
import sys
from pathlib import Path

script_file = globals().get("__file__")
start_dir = Path(script_file).resolve().parent if script_file else Path.cwd().resolve()
repo_root = next(
	(candidate for candidate in (start_dir, *start_dir.parents) if (candidate / ".git").exists()),
	None,
)
if repo_root is None:
	raise RuntimeError(f"Could not locate the repository root from {start_dir}")

repo_root_path = str(repo_root)
if repo_root_path not in sys.path:
	sys.path.insert(0, repo_root_path)

# %%
from src.data import load_cifar10
import keras
import matplotlib.pyplot as plt
from keras import layers

# %%
# pré-processamento dos dados
x_train, x_val, x_test, y_train, y_val, y_test = load_cifar10()

# %%
# baseline para MLP
def build_mlp(hidden_layer_width=(512, 256), input_shape=(32, 32, 3), n_classes=10):
	inputs = keras.Input(shape=input_shape)
	x = layers.Flatten()(inputs) # (32,32,3) -> 3072
	for width in hidden_layer_width:
		x = layers.Dense(width, activation="relu")(x) # h = ReLU(Wx + b)
	outputs = layers.Dense(n_classes, activation="softmax")(x)
	return keras.Model(inputs, outputs, name="mlp")

# %%
# compilação treino (baseline)
model = build_mlp()
model.compile(
	optimizer="adam",
	loss="sparse_categorical_crossentropy", # rótulos inteiros (m,)
	metrics=["accuracy"],
)
history = model.fit(
	x_train, y_train,
	validation_data=(x_val, y_val),
	epochs=50, batch_size=128,
)

# %%
# gráficos do histórico de treino
epochs = range(1, len(history.history["loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(epochs, history.history["loss"], label="Treino")
axes[0].plot(epochs, history.history["val_loss"], label="Validação")
axes[0].set(title="Perda", xlabel="Época", ylabel="Loss")
axes[0].legend()

axes[1].plot(epochs, history.history["accuracy"], label="Treino")
axes[1].plot(epochs, history.history["val_accuracy"], label="Validação")
axes[1].set(title="Acurácia", xlabel="Época", ylabel="Accuracy")
axes[1].legend()

fig.tight_layout()
plt.show()
