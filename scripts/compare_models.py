"""Run the candidate-model comparison and register its CV winner in MLflow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churn.train import main  # noqa: E402


if __name__ == "__main__":
    main()
