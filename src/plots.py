from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot_confusion(matrix, labels, output_path, title):
    matrix = np.asarray(matrix)

    fig_w = max(7, min(15, 0.7*len(labels)+5))
    fig_h = max(6, min(14, 0.65*len(labels)+4))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(matrix, interpolation="nearest", aspect="auto")
    fig.colorbar(im, ax=ax, label="Number of flows")
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels)
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right", rotation_mode="anchor")
    ax.set_xlabel("Predicted label"); ax.set_ylabel("True label"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(output_path, dpi=160); plt.close(fig)

def plot_comparison(results, output_path):
    df = pd.DataFrame(results).set_index("model")
    metrics = ["accuracy", "macro_f1", "weighted_f1", "attack_recall"]
    ax = df[metrics].plot(kind="bar", figsize=(11, 6), ylim=(0, 1))
    ax.set_ylabel("Score"); ax.set_title("Intrusion detection model comparison")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.figure.tight_layout(); ax.figure.savefig(output_path, dpi=160); plt.close(ax.figure)

def plot_feature_importance(frame, output_path, top_n=20):
    if frame.empty: return
    frame = frame.sort_values("importance", ascending=False).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, 0.3*len(frame))))
    ax.barh(frame["feature"], frame["importance"])
    ax.set_xlabel("Importance"); ax.set_title("Random Forest feature importance")
    fig.tight_layout(); fig.savefig(output_path, dpi=160); plt.close(fig)
