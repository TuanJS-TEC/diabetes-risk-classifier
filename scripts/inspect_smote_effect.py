from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA_PATH, RANDOM_STATE, REPORT_DIR, TRAINING_SAMPLE_CAP
from src.io_utils import ensure_dir
from src.ml_pipeline import build_smote_strategy, prepare_split_xy, read_and_validate_data, split_dataset


def summarize_labels(y: pd.Series, stage: str) -> pd.DataFrame:
    counts = y.value_counts().sort_index()
    ratios = y.value_counts(normalize=True).sort_index()
    return pd.DataFrame(
        {
            "stage": stage,
            "class_label": counts.index.astype(int),
            "count": counts.values.astype(int),
            "ratio": ratios.values.astype(float),
        }
    )


def plot_smote_before_after(compare_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(9, 5))
    sns.barplot(data=compare_df, x="class_label", y="count", hue="stage", palette=["#457B9D", "#2A9D8F"])
    plt.title("Class distribution before and after SMOTE")
    plt.xlabel("Class label")
    plt.ylabel("Sample count")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Xem phân bố dữ liệu trước/sau khi áp dụng SMOTE trên tập train.")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR, help="Thư mục lưu báo cáo")
    args = parser.parse_args()

    ensure_dir(args.output_dir)

    df = read_and_validate_data(str(DATA_PATH))
    bundle = split_dataset(df)
    X_train_cap, _, _ = prepare_split_xy(bundle.X_train, bundle.X_val, bundle.X_test)
    y_train_cap = bundle.y_train

    if len(X_train_cap) > TRAINING_SAMPLE_CAP:
        X_train_cap, _, y_train_cap, _ = train_test_split(
            X_train_cap,
            y_train_cap,
            train_size=TRAINING_SAMPLE_CAP,
            random_state=RANDOM_STATE,
            stratify=y_train_cap,
        )

    before_df = summarize_labels(y_train_cap, "before_smote")

    strategy = build_smote_strategy(y_train_cap)
    if strategy:
        smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=strategy)
        _, y_after = smote.fit_resample(X_train_cap, y_train_cap)
    else:
        y_after = y_train_cap.copy()

    after_df = summarize_labels(y_after, "after_smote")
    compare_df = pd.concat([before_df, after_df], ignore_index=True)

    pivot_count = compare_df.pivot(index="class_label", columns="stage", values="count").reset_index()
    pivot_ratio = compare_df.pivot(index="class_label", columns="stage", values="ratio").reset_index()

    csv_path = args.output_dir / "smote_before_after.csv"
    json_path = args.output_dir / "smote_before_after.json"
    chart_path = args.output_dir / "smote_before_after.png"

    compare_df.to_csv(csv_path, index=False)
    plot_smote_before_after(compare_df, chart_path)
    payload = {
        "sampling_strategy": {str(k): int(v) for k, v in strategy.items()},
        "before_total_samples": int(len(y_train_cap)),
        "after_total_samples": int(len(y_after)),
        "before_after_rows": compare_df.to_dict(orient="records"),
        "count_comparison": pivot_count.to_dict(orient="records"),
        "ratio_comparison": pivot_ratio.to_dict(orient="records"),
        "chart_path": str(chart_path),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "png": str(chart_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
