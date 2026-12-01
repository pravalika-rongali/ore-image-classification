"""
Comparative Analysis of Attention Mechanisms:
- Aggregates metrics from Baseline, SE, ECA, and CBAM models
- Generates comparative markdown & CSV tables
- Plots comprehensive benchmark charts (Accuracy, F1, Latency, Complexity)
- Compares per-class performance across mineral categories
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import config


def load_all_metrics() -> List[Dict[str, Any]]:
    """Loads metrics JSON files for all trained attention configurations."""
    all_metrics = []
    for attn in config.ATTENTION_TYPES:
        metric_file = config.RESULTS_DIR / f"metrics_{attn}.json"
        if metric_file.exists():
            try:
                with open(metric_file, "r") as f:
                    data = json.load(f)
                    all_metrics.append(data)
            except Exception as e:
                print(f"[compare] Warning reading {metric_file}: {e}")
    return all_metrics


def generate_comparison_table(metrics_list: List[Dict[str, Any]]) -> pd.DataFrame:
    """Builds a formatted summary DataFrame comparing models."""
    records = []
    for m in metrics_list:
        records.append({
            "Mechanism": m["attention_type"].upper(),
            "Total Params": f"{m['total_params']:,}",
            "Accuracy (%)": round(m["test_accuracy"] * 100, 2),
            "Macro Precision (%)": round(m["test_macro_precision"] * 100, 2),
            "Macro Recall (%)": round(m["test_macro_recall"] * 100, 2),
            "Macro F1 (%)": round(m["test_macro_f1"] * 100, 2),
            "Weighted F1 (%)": round(m["test_weighted_f1"] * 100, 2),
            "Latency (ms)": m.get("inference_latency_ms", "N/A"),
        })

    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values(by="Macro F1 (%)", ascending=False).reset_index(drop=True)
    return df


def plot_comparative_figures(metrics_list: List[Dict[str, Any]], output_path: Path):
    """Generates multi-panel comparative figures for research publication."""
    if not metrics_list:
        print("[compare] No metrics found to plot.")
        return

    names = [m["attention_type"].upper() for m in metrics_list]
    accuracies = [m["test_accuracy"] * 100 for m in metrics_list]
    f1_scores = [m["test_macro_f1"] * 100 for m in metrics_list]
    params = [m["total_params"] / 1e6 for m in metrics_list]  # in Millions
    latencies = [m.get("inference_latency_ms", 10.0) for m in metrics_list]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    colors = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77"][:len(names)]

    # 1. Accuracy vs Macro F1
    ax1 = axes[0, 0]
    x = np.arange(len(names))
    width = 0.35
    ax1.bar(x - width/2, accuracies, width, label="Test Accuracy (%)", color="#1f77b4", alpha=0.85)
    ax1.bar(x + width/2, f1_scores, width, label="Macro F1-Score (%)", color="#2ca02c", alpha=0.85)
    ax1.set_title("Classification Performance by Attention Type", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=11)
    ax1.set_ylabel("Score (%)", fontsize=11)
    ax1.set_ylim(min(accuracies + f1_scores) - 5, 102)
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle=":", alpha=0.5)

    # 2. Total Parameter Count (Millions)
    ax2 = axes[0, 1]
    ax2.bar(names, params, color=colors, alpha=0.85, edgecolor="#333333", linewidth=1)
    ax2.set_title("Model Complexity (Total Parameters in Millions)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Parameters (M)", fontsize=11)
    for i, v in enumerate(params):
        ax2.text(i, v + 0.01, f"{v:.3f}M", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    # 3. Inference Latency
    ax3 = axes[1, 0]
    ax3.bar(names, latencies, color="#ff7f0e", alpha=0.85, edgecolor="#333333", linewidth=1)
    ax3.set_title("Inference Latency (Milliseconds per Image)", fontsize=12, fontweight="bold")
    ax3.set_ylabel("Latency (ms)", fontsize=11)
    for i, v in enumerate(latencies):
        ax3.text(i, v + 0.2, f"{v:.1f}ms", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.5)

    # 4. Per-Class F1-Scores across models
    ax4 = axes[1, 1]
    class_names = config.CLASS_NAMES
    x_cls = np.arange(len(class_names))
    bar_w = 0.8 / len(metrics_list)

    for i, m in enumerate(metrics_list):
        per_cls_f1 = [m["per_class_metrics"][cls]["f1_score"] * 100 for cls in class_names]
        ax4.bar(
            x_cls + (i - len(metrics_list) / 2) * bar_w + bar_w / 2,
            per_cls_f1,
            bar_w,
            label=m["attention_type"].upper(),
            color=colors[i % len(colors)],
            alpha=0.85
        )

    ax4.set_title("Per-Class F1-Score Comparison Across 7 Ores", fontsize=12, fontweight="bold")
    ax4.set_xticks(x_cls)
    ax4.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax4.set_ylabel("F1-Score (%)", fontsize=11)
    ax4.set_ylim(0, 105)
    ax4.legend(loc="lower right")
    ax4.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[compare] Benchmark figure saved to: {output_path}")


def main():
    print("[compare] Loading evaluation results for attention mechanisms...")
    metrics_list = load_all_metrics()

    if not metrics_list:
        print("[compare] No saved metrics found in results directory.")
        print("          Run `python train.py --attention all` to train and evaluate models first.")
        return

    df = generate_comparison_table(metrics_list)
    print("\n" + "=" * 80)
    print(" ATTENTION MECHANISM BENCHMARK COMPARISON ")
    print("=" * 80)
    print(df.to_string(index=False))

    # Save CSV
    csv_path = config.RESULTS_DIR / "model_comparison_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[compare] Summary table saved to: {csv_path}")

    # Save Markdown
    md_path = config.RESULTS_DIR / "model_comparison_summary.md"
    with open(md_path, "w") as f:
        f.write("# Attention Mechanisms Comparative Benchmark\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")
    print(f"[compare] Markdown table saved to: {md_path}")

    # Save Plot
    plot_path = config.RESULTS_DIR / "attention_mechanisms_comparison.png"
    plot_comparative_figures(metrics_list, plot_path)


if __name__ == "__main__":
    main()
