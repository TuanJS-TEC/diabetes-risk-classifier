from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "artifacts" / "reports" / "evaluation_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "reports"


def load_feature_importance(input_path: Path) -> pd.DataFrame:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows: list[dict[str, float | str]] = []
    for model_name, payload in data.get("models", {}).items():
        fi: dict[str, float] = payload.get("feature_importance", {})
        for feature, value in fi.items():
            rows.append(
                {
                    "model": model_name,
                    "feature": feature.replace("num__", ""),
                    "importance": float(value),
                    "abs_importance": abs(float(value)),
                }
            )

    if not rows:
        raise ValueError(f"Không tìm thấy feature_importance trong: {input_path}")
    return pd.DataFrame(rows)


def plot_global_top_features(df: pd.DataFrame, top_n: int, output_path: Path) -> pd.DataFrame:
    # Tổng hợp theo độ lớn ảnh hưởng tuyệt đối để so sánh công bằng giữa model có dấu +/-.
    global_df = (
        df.groupby("feature", as_index=False)["abs_importance"]
        .mean()
        .sort_values("abs_importance", ascending=False)
        .head(top_n)
        .sort_values("abs_importance", ascending=True)
    )

    ax = global_df.plot(
        x="feature",
        y="abs_importance",
        kind="barh",
        figsize=(11, 7),
        legend=False,
        color="#264653",
    )
    ax.set_title("Top yếu tố tác động mạnh nhất (tổng hợp các model)")
    ax.set_xlabel("Độ tác động trung bình (|importance|)")
    ax.set_ylabel("Yếu tố")

    for p in ax.patches:
        ax.annotate(f"{p.get_width():.4f}", (p.get_width() + 0.001, p.get_y() + p.get_height() / 2), va="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return global_df.sort_values("abs_importance", ascending=False).reset_index(drop=True)


def plot_top_features_each_model(df: pd.DataFrame, top_n: int, output_path: Path) -> None:
    models = sorted(df["model"].unique())
    fig, axes = plt.subplots(len(models), 1, figsize=(11, 4 * len(models)))
    if len(models) == 1:
        axes = [axes]

    for i, model in enumerate(models):
        mdf = (
            df[df["model"] == model]
            .sort_values("abs_importance", ascending=False)
            .head(top_n)
            .sort_values("abs_importance", ascending=True)
        )
        axes[i].barh(mdf["feature"], mdf["abs_importance"], color="#2A9D8F")
        axes[i].set_title(f"Top {top_n} yếu tố ảnh hưởng - {model}")
        axes[i].set_xlabel("|importance|")
        axes[i].set_ylabel("Yếu tố")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ phân tích mức ảnh hưởng của các yếu tố đầu vào.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path tới evaluation_results.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Thư mục lưu biểu đồ và kết quả")
    parser.add_argument("--top-n", type=int, default=12, help="Số lượng yếu tố top muốn hiển thị")
    args = parser.parse_args()

    if args.top_n <= 0:
        raise ValueError("--top-n phải lớn hơn 0")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_feature_importance(args.input)

    global_chart = args.output_dir / "feature_impact_global_top.png"
    model_chart = args.output_dir / "feature_impact_each_model_top.png"
    report_json = args.output_dir / "feature_impact_summary.json"

    global_top = plot_global_top_features(df, args.top_n, global_chart)
    plot_top_features_each_model(df, args.top_n, model_chart)

    report = {
        "top_n": args.top_n,
        "global_top_features": global_top.to_dict(orient="records"),
        "charts": {
            "global_top": str(global_chart),
            "per_model_top": str(model_chart),
        },
    }
    with report_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "global_chart": str(global_chart),
                "per_model_chart": str(model_chart),
                "summary": str(report_json),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
