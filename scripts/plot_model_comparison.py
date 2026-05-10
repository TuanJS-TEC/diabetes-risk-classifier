from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "artifacts" / "reports" / "evaluation_results.json"
DEFAULT_OUTPUT_DIR = ROOT / "artifacts" / "reports"


def parse_weights(raw: str) -> dict[str, float]:
    """
    Parse metric weights from CLI string.
    Format: "f1_macro=0.5,accuracy=0.3,f1_weighted=0.2"
    """
    weights: dict[str, float] = {}
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid weight token: '{token}'. Expected key=value.")
        key, val = token.split("=", 1)
        key = key.strip()
        try:
            weight = float(val.strip())
        except ValueError as exc:
            raise ValueError(f"Weight for '{key}' must be a number.") from exc
        if weight < 0:
            raise ValueError(f"Weight for '{key}' must be >= 0.")
        weights[key] = weight

    if not weights:
        raise ValueError("At least one metric weight is required.")
    total = sum(weights.values())
    if total == 0:
        raise ValueError("Sum of weights must be > 0.")
    return {k: v / total for k, v in weights.items()}


def load_model_metrics(input_path: Path) -> pd.DataFrame:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for model_name, payload in data.get("models", {}).items():
        test = payload.get("test", {})
        rows.append(
            {
                "model": model_name,
                "accuracy": float(test.get("accuracy", 0.0)),
                "f1_macro": float(test.get("f1_macro", 0.0)),
                "f1_weighted": float(test.get("f1_weighted", 0.0)),
                "cv_best_f1_macro": float(payload.get("cv_best_score_f1_macro", 0.0)),
            }
        )

    if not rows:
        raise ValueError(f"No model metrics found in {input_path}")
    return pd.DataFrame(rows)


def compute_weighted_score(df: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    missing = [metric for metric in weights if metric not in df.columns]
    if missing:
        raise ValueError(f"Missing metrics in data: {missing}")

    scaled = df.copy()
    for metric in weights:
        col = scaled[metric]
        min_v, max_v = col.min(), col.max()
        if max_v == min_v:
            scaled[f"{metric}_norm"] = 1.0
        else:
            scaled[f"{metric}_norm"] = (col - min_v) / (max_v - min_v)

    weighted_score = 0.0
    for metric, weight in weights.items():
        weighted_score += scaled[f"{metric}_norm"] * weight
    scaled["weighted_score"] = weighted_score
    return scaled.sort_values("weighted_score", ascending=False).reset_index(drop=True)


def plot_metric_bars(df: pd.DataFrame, metrics: list[str], output_path: Path) -> None:
    melted = df[["model"] + metrics].melt(id_vars="model", var_name="metric", value_name="score")
    pivot = melted.pivot(index="model", columns="metric", values="score")

    ax = pivot.plot(kind="bar", figsize=(11, 6))
    ax.set_title("So sánh model theo các chỉ số")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_weighted_ranking(df: pd.DataFrame, output_path: Path) -> None:
    ranked = df.sort_values("weighted_score", ascending=True)
    ax = ranked.plot(
        x="model",
        y="weighted_score",
        kind="barh",
        figsize=(10, 5),
        legend=False,
        color="#2A9D8F",
    )
    ax.set_title("Xếp hạng model theo điểm tổng hợp (weighted score)")
    ax.set_xlabel("Weighted score (0-1)")
    ax.set_ylabel("Model")

    for p in ax.patches:
        ax.annotate(f"{p.get_width():.3f}", (p.get_width() + 0.01, p.get_y() + p.get_height() / 2), va="center")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ biểu đồ so sánh model và chọn model tốt nhất.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Path đến evaluation_results.json")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Thư mục lưu biểu đồ")
    parser.add_argument(
        "--weights",
        type=str,
        default="f1_macro=0.5,accuracy=0.3,f1_weighted=0.2",
        help="Trọng số chỉ số, ví dụ: f1_macro=0.6,accuracy=0.3,f1_weighted=0.1",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    weights = parse_weights(args.weights)
    metrics_df = load_model_metrics(args.input)
    ranked_df = compute_weighted_score(metrics_df, weights)

    metrics_chart_path = args.output_dir / "model_metric_comparison.png"
    ranking_chart_path = args.output_dir / "model_weighted_ranking.png"
    result_json_path = args.output_dir / "model_selection_result.json"

    plot_metric_bars(metrics_df, list(weights.keys()), metrics_chart_path)
    plot_weighted_ranking(ranked_df, ranking_chart_path)

    best_row = ranked_df.iloc[0].to_dict()
    result = {
        "weights": weights,
        "best_model": best_row["model"],
        "best_weighted_score": float(best_row["weighted_score"]),
        "ranking": ranked_df[["model", "weighted_score"] + list(weights.keys())].to_dict(orient="records"),
        "charts": {
            "metrics_comparison": str(metrics_chart_path),
            "weighted_ranking": str(ranking_chart_path),
        },
    }

    with result_json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps({"best_model": result["best_model"], "result_file": str(result_json_path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
