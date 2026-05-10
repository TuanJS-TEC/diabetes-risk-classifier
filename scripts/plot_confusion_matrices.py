from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, MODEL_DIR, REPORT_DIR, TRAINING_SAMPLE_CAP
from src.io_utils import ensure_dir
from src.ml_pipeline import prepare_split_xy, read_and_validate_data, split_dataset


def prepare_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    df = read_and_validate_data(str(DATA_PATH))
    bundle = split_dataset(df)
    X_train_cap, X_val, X_test = prepare_split_xy(bundle.X_train, bundle.X_val, bundle.X_test)
    y_train_cap = bundle.y_train

    if len(X_train_cap) > TRAINING_SAMPLE_CAP:
        X_train_cap, _, y_train_cap, _ = train_test_split(
            X_train_cap,
            y_train_cap,
            train_size=TRAINING_SAMPLE_CAP,
            random_state=42,
            stratify=y_train_cap,
        )

    return X_train_cap, y_train_cap, X_val, bundle.y_val, X_test, bundle.y_test


def plot_single_cm(cm: list[list[int]], labels: list[int], title: str, output_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_combined_cm(
    train_cm: list[list[int]],
    val_cm: list[list[int]],
    test_cm: list[list[int]],
    labels: list[int],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    cms = [train_cm, val_cm, test_cm]
    titles = ["Train", "Validation", "Test"]
    for ax, cm, title in zip(axes, cms, titles):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar=False,
        )
        ax.set_title(f"Confusion Matrix - {title}")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ confusion matrix cho train/validation/test.")
    parser.add_argument("--model-path", type=Path, default=MODEL_DIR / "best_model.joblib", help="Path tới best_model.joblib")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR, help="Thư mục lưu confusion matrix")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    if not args.model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy model tại: {args.model_path}")

    model = joblib.load(args.model_path)
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_splits()

    labels = sorted(pd.Series(y_train).unique().tolist())
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)

    train_cm = confusion_matrix(y_train, y_train_pred, labels=labels).tolist()
    val_cm = confusion_matrix(y_val, y_val_pred, labels=labels).tolist()
    test_cm = confusion_matrix(y_test, y_test_pred, labels=labels).tolist()

    train_path = args.output_dir / "confusion_matrix_train.png"
    val_path = args.output_dir / "confusion_matrix_validation.png"
    test_path = args.output_dir / "confusion_matrix_test.png"
    combined_path = args.output_dir / "confusion_matrix_train_val_test.png"

    plot_single_cm(train_cm, labels, "Confusion Matrix - Train", train_path)
    plot_single_cm(val_cm, labels, "Confusion Matrix - Validation", val_path)
    plot_single_cm(test_cm, labels, "Confusion Matrix - Test", test_path)
    plot_combined_cm(train_cm, val_cm, test_cm, labels, combined_path)

    print(
        {
            "train_cm_path": str(train_path),
            "validation_cm_path": str(val_path),
            "test_cm_path": str(test_path),
            "combined_cm_path": str(combined_path),
            "labels": labels,
        }
    )


if __name__ == "__main__":
    main()
