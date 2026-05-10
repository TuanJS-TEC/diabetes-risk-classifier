from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, RANDOM_STATE, REPORT_DIR, TRAINING_SAMPLE_CAP
from src.io_utils import ensure_dir
from src.ml_pipeline import build_preprocessors, prepare_split_xy, read_and_validate_data, split_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ heatmap tương quan của các đặc trưng sau khi chuẩn hóa.")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR, help="Thư mục lưu biểu đồ")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train", help="Tập dữ liệu để vẽ heatmap")
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    df = read_and_validate_data(str(DATA_PATH))
    bundle = split_dataset(df)
    X_train_cap, X_val, X_test = prepare_split_xy(bundle.X_train, bundle.X_val, bundle.X_test)
    y_train_cap = bundle.y_train

    if len(X_train_cap) > TRAINING_SAMPLE_CAP:
        X_train_cap, _, y_train_cap, _ = train_test_split(
            X_train_cap,
            y_train_cap,
            train_size=TRAINING_SAMPLE_CAP,
            random_state=RANDOM_STATE,
            stratify=y_train_cap,
        )

    preprocessor = build_preprocessors(list(X_train_cap.columns))["scaler"]
    preprocessor.fit(X_train_cap)

    if args.split == "train":
        X_source = X_train_cap
    elif args.split == "validation":
        X_source = X_val
    else:
        X_source = X_test

    X_scaled = preprocessor.transform(X_source)
    feature_names = [name.replace("num__", "") for name in preprocessor.get_feature_names_out()]
    scaled_df = pd.DataFrame(X_scaled, columns=feature_names)

    corr = scaled_df.corr()

    heatmap_path = args.output_dir / f"feature_correlation_heatmap_standardized_{args.split}.png"
    corr_csv_path = args.output_dir / f"feature_correlation_standardized_{args.split}.csv"

    plt.figure(figsize=(14, 11))
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.2, cbar_kws={"shrink": 0.8})
    plt.title(f"Feature Correlation Heatmap (Standardized - {args.split})")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=220)
    plt.close()

    corr.to_csv(corr_csv_path)
    print({"heatmap": str(heatmap_path), "correlation_csv": str(corr_csv_path), "split": args.split})


if __name__ == "__main__":
    main()
