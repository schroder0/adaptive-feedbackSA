"""Figures: accuracy-vs-cost Pareto, reliability diagrams, confusion matrices."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"C0": "#9aa0a6", "C1": "#5f6368", "C2": "#e8710a", "C3": "#1a73e8", "C4": "#188038",
          "C5": "#a142f4", "C6": "#d93025"}


def pareto(curves: dict[str, list[dict]], points: dict[str, dict], title: str, out: str | Path) -> None:
    """curves: name -> [{mean_calls, f1}] tau sweeps; points: condition -> {mean_calls, f1}."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, pts in curves.items():
        pts = sorted(pts, key=lambda d: d["mean_calls"])
        ax.plot([p["mean_calls"] for p in pts], [p["f1"] for p in pts], lw=1.2, alpha=0.6, color=COLORS.get(name), label=f"{name} tau sweep (test, plot only)")
    for cond, p in points.items():
        ax.scatter(p["mean_calls"], p["f1"], s=46, color=COLORS.get(cond, "#202124"), zorder=3)
        ax.annotate(cond, (p["mean_calls"], p["f1"]), textcoords="offset points", xytext=(5, 4), fontsize=9)
    ax.set_xlabel("Mean LLM calls per review")
    ax.set_ylabel("F1")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def reliability(curves: dict[str, list[dict]], title: str, out: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.plot([0, 1], [0, 1], ls="--", color="#9aa0a6", lw=1)
    for name, pts in curves.items():
        ax.plot([p["conf"] for p in pts], [p["acc"] for p in pts], marker="o", ms=4, label=name)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def confusion_pair(mats: dict[str, list[list[int]]], labels: list[str], title: str, out: str | Path) -> None:
    fig, axes = plt.subplots(1, len(mats), figsize=(3.6 * len(mats), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (name, m) in zip(axes, mats.items()):
        m = np.array(m, float)
        norm = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set_xticks(range(len(labels)), labels, rotation=30, fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted")
    axes[0].set_ylabel("Gold")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
