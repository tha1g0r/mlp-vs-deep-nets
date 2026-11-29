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

# %%
# Pré-processamento dos dados
x_train, x_val, x_test, y_train, y_val, y_test = load_cifar10()

# %%

