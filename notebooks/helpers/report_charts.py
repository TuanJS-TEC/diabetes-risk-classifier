"""Report charts used after training (feature importance, pipeline diagram)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from io_utils import ensure_dir


def save_feature_importance_chart(importance_map: dict[str, float], output: Path, title: str) -> None:
    series = pd.Series(importance_map, dtype=float).sort_values(ascending=True)
    plot_df = pd.DataFrame({"feature": series.index, "importance": series.values})
    plot_df["is_low_target"] = plot_df["feature"].isin(["num__Stroke", "num__CholCheck"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1.0, 1.8]})

    sns.boxplot(y=plot_df["importance"], ax=axes[0], color="#CFE8F3")
    sns.stripplot(
        y=plot_df["importance"],
        x=["all_features"] * len(plot_df),
        ax=axes[0],
        hue=plot_df["is_low_target"],
        dodge=False,
        jitter=0.15,
        palette={True: "#E76F51", False: "#2A9D8F"},
        size=4,
    )
    if axes[0].legend_ is not None:
        axes[0].legend_.remove()
    axes[0].set_title("Boxplot distribution of feature importance")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Importance")

    sns.scatterplot(
        data=plot_df,
        x="importance",
        y="feature",
        hue="is_low_target",
        palette={True: "#E76F51", False: "#264653"},
        ax=axes[1],
        s=55,
        legend=False,
    )
    axes[1].axvline(0.0, color="#999999", linestyle="--", linewidth=1)
    axes[1].set_title("Feature importance by feature (showing low values)")
    axes[1].set_xlabel("Importance")
    axes[1].set_ylabel("Feature")

    for row in plot_df[plot_df["is_low_target"]].itertuples():
        axes[1].annotate(
            row.feature.replace("num__", ""),
            (row.importance, row.feature),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#E76F51",
        )

    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    ensure_dir(output.parent)
    plt.savefig(output)
    plt.close()


def save_pipeline_structure_diagram(
    output: Path,
    *,
    model_label: str = "Classifier (từ GridSearchCV)",
    n_features: int = 17,
    dropped_features: str = "Fruits, NoDocbcCost, Sex, AnyHealthcare",
) -> None:
    """
    Vẽ sơ đồ khối pipeline huấn luyện/suy luận: SMOTE → StandardScaler → model.

    Ghi chú: bước SMOTE chỉ tạo mẫu tổng hợp khi ``fit``; với ``predict`` trên bản ghi mới,
    bước này không làm thay đổi X (imblearn Pipeline).
    """
    fig, ax = plt.subplots(figsize=(11, 13))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")

    def rounded_box(cx: float, cy: float, w: float, h: float, face: str, title: str, lines: list[str]) -> None:
        x0, y0 = cx - w / 2, cy - h / 2
        patch = mpatches.FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.15",
            linewidth=1.4,
            edgecolor="#1a1a2e",
            facecolor=face,
        )
        ax.add_patch(patch)
        ax.text(cx, cy + h / 2 - 0.35, title, ha="center", va="top", fontsize=12, fontweight="bold", color="#1a1a2e")
        body = "\n".join(lines)
        ax.text(cx, cy - 0.1, body, ha="center", va="center", fontsize=9.5, color="#16213e", linespacing=1.35)

    def arrow(y_from: float, y_to: float) -> None:
        ax.annotate(
            "",
            xy=(5.0, y_to),
            xytext=(5.0, y_from),
            arrowprops=dict(arrowstyle="->", color="#333", lw=1.8, shrinkA=4, shrinkB=4),
        )

    y = 11.6
    rounded_box(
        5.0,
        y,
        8.6,
        1.55,
        "#e8f4fc",
        "1. Đầu vào",
        [
            f"DataFrame / vector {n_features} đặc trưng số (đã bỏ {dropped_features})",
            "Mục tiêu: Diabetes_012 ∈ {0, 1, 2}",
        ],
    )
    arrow(y - 0.9, y - 1.55)

    y = 9.35
    rounded_box(
        5.0,
        y,
        8.6,
        2.35,
        "#fff3cd",
        "2. SMOTE (imblearn)",
        [
            "Trong huấn luyện / mỗi fold CV: tăng mẫu lớp thiểu (callable sampling_strategy)",
            "k_neighbors=5, random_state=42 (theo ml_pipeline)",
            "Khi predict (web / một dòng mới): không thêm mẫu tổng hợp — X đi thẳng qua bước này",
        ],
    )
    arrow(y - 1.3, y - 2.15)

    y = 6.15
    rounded_box(
        5.0,
        y,
        8.6,
        2.0,
        "#d4edda",
        "3. Tiền xử lý (sklearn)",
        [
            "ColumnTransformer: cột số → StandardScaler (fit trên train)",
            "Tên bước trong Pipeline: preprocess",
        ],
    )
    arrow(y - 1.1, y - 1.85)

    y = 3.55
    rounded_box(
        5.0,
        y,
        8.6,
        2.15,
        "#e2d5f1",
        "4. Mô hình (bước model)",
        [
            model_label,
            "Đầu ra: predict / predict_proba → nhãn 0, 1, 2",
        ],
    )
    arrow(y - 1.2, y - 1.95)

    y = 1.35
    rounded_box(
        5.0,
        y,
        8.6,
        1.35,
        "#f8f9fa",
        "Artifact triển khai",
        [
            "artifacts/models/best_model.joblib — Pipeline đầy đủ (imblearn)",
            "FastAPI app.py: joblib.load → predict trên payload JSON",
        ],
    )

    fig.suptitle(
        "Cấu trúc pipeline mô hình (SMOTE → chuẩn hóa → classifier)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    ensure_dir(output.parent)
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
