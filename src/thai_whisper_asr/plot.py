"""Ablation plots and Before/After Thai transcript comparison cards."""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN_COLORS = {
    "base": "#6c757d",
    "whisper_th_lora": "#009E73",
    "whisper_th_full": "#0072B2",
}


def _load_evals(results_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for d in sorted(results_dir.iterdir()):
        if d.is_dir() and (d / "eval.json").exists():
            out[d.name] = json.loads((d / "eval.json").read_text(encoding="utf-8"))
    return out


def _load_metrics(results_dir: Path) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for d in sorted(results_dir.iterdir()):
        mf = d / "metrics.jsonl"
        if d.is_dir() and mf.exists():
            rows = [json.loads(line) for line in mf.read_text(encoding="utf-8").splitlines() if line.strip()]
            if rows:
                out[d.name] = rows
    return out


def _series(rows: list[dict[str, Any]], key: str) -> tuple[list[float], list[float]]:
    xs, ys = [], []
    for r in rows:
        s, v = r.get("step"), r.get(key)
        if isinstance(s, (int, float)) and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            xs.append(float(s))
            ys.append(float(v))
    return xs, ys


def _plot_training_curves(metrics: dict[str, list[dict[str, Any]]], out_path: Path) -> bool:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    try:
        plotted = False
        for run, rows in metrics.items():
            color = RUN_COLORS.get(run, "#0072B2")
            x1, y1 = _series(rows, "loss")
            if x1:
                ax1.plot(x1, y1, label=run, color=color, linewidth=2.0)
                plotted = True
            x2, y2 = _series(rows, "eval_cer")
            if x2:
                ax2.plot(x2, [v * 100 for v in y2], marker="o", label=run, color=color, linewidth=2.0)
                plotted = True
        if not plotted:
            return False
        ax1.set_title("Training Loss")
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.25)
        ax1.legend(frameon=False)

        ax2.set_title("Validation CER (%) — Lower is Better")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("CER (%)")
        ax2.grid(True, alpha=0.25)
        ax2.legend(frameon=False)

        fig.suptitle("Whisper-large-v3-turbo Thai Fine-Tuning", fontsize=13, fontweight="bold")
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def _plot_cer_wer_bars(evals: dict[str, dict[str, Any]], out_path: Path) -> bool:
    runs = list(evals.keys())
    if not runs:
        return False
    x = np.arange(2)
    width = 0.72 / max(len(runs), 1)
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    try:
        for i, run in enumerate(runs):
            vals = [float(evals[run].get("cer", 0.0)) * 100.0, float(evals[run].get("wer", 0.0)) * 100.0]
            offset = (i - (len(runs) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=run, color=RUN_COLORS.get(run, "#444444"))
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["CER (%) ↓", "WER (%) ↓"])
        ax.set_ylabel("Error Rate (%)")
        ax.set_title("Thai ASR Test Error Rate (Lower is Better)", fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def _pick_thai_font() -> str | None:
    """Return an installed Thai-capable font family name when available."""
    from matplotlib import font_manager

    candidates = ("Noto Sans Thai", "Tahoma", "Leelawadee UI", "Waree", "Loma", "Garuda")
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            return name
    return None


def _plot_transcript_diff_card(results_dir: Path, out_path: Path, ft_run: str = "whisper_th_lora") -> bool:
    base_file = results_dir / "base" / "eval_predictions.jsonl"
    ft_file = results_dir / ft_run / "eval_predictions.jsonl"
    if not base_file.exists() or not ft_file.exists():
        return False

    base_map = {
        json.loads(l)["id"]: json.loads(l)
        for l in base_file.read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    ft_rows = [json.loads(l) for l in ft_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Pick utterances with the largest CER reduction (Base - Fine-tuned)
    ranked = []
    for r in ft_rows:
        b = base_map.get(r["id"])
        if b is None:
            continue
        gain = float(b.get("cer", 0.0)) - float(r.get("cer", 0.0))
        ranked.append((gain, b, r))
    ranked.sort(key=lambda t: t[0], reverse=True)
    top = ranked[:4]
    if not top:
        return False

    # Always write a crisp UTF-8 Markdown table too (zero font-glyph issues on GitHub README!)
    md_lines = [
        f"## Top Thai ASR Improvements: `base` vs `{ft_run}`",
        "",
        "| # | Base CER | FT CER | Δ CER | Reference | Base Pred | FT Pred |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, (gain, b, r) in enumerate(top, 1):
        md_lines.append(
            f"| {idx} | {b['cer']*100:.1f}% | {r['cer']*100:.1f}% | -{gain*100:.1f}% "
            f"| {b['reference']} | {b['prediction']} | {r['prediction']} |"
        )
    out_path.with_suffix(".md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    thai_font = _pick_thai_font()
    font_kw: dict[str, Any] = {"family": thai_font} if thai_font else {"family": "monospace"}

    fig, ax = plt.subplots(figsize=(11.5, 2.2 * len(top) + 1.2))
    try:
        ax.axis("off")
        blocks = []
        for idx, (gain, b, r) in enumerate(top, 1):
            ref = textwrap.shorten(b["reference"], width=95, placeholder="...")
            bp = textwrap.shorten(b["prediction"], width=95, placeholder="...")
            fp = textwrap.shorten(r["prediction"], width=95, placeholder="...")
            blocks.append(
                f"#{idx}  CER: {b['cer']*100:.1f}% -> {r['cer']*100:.1f}%  (improved -{gain*100:.1f}%)\n"
                f"  REF : {ref}\n"
                f"  BASE: {bp}\n"
                f"  FT  : {fp}"
            )
        ax.text(
            0.02,
            0.95,
            "\n\n".join(blocks),
            va="top",
            ha="left",
            fontsize=10.0,
            bbox={"boxstyle": "round,pad=0.7", "facecolor": "#f8f9fa", "edgecolor": "#d0d7de"},
            **font_kw,
        )
        fig.suptitle(f"Top Thai ASR Improvements: BASE vs {ft_run}", fontsize=13, fontweight="bold")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        return True
    finally:
        plt.close(fig)


def generate_asr_plots(results_dir: str | Path, out_dir: str | Path | None = None) -> list[Path]:
    res_dir = Path(results_dir)
    if not res_dir.exists():
        return []
    target = Path(out_dir) if out_dir is not None else res_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    metrics = _load_metrics(res_dir)
    evals = _load_evals(res_dir)

    if metrics:
        p1 = target / "training_curves.png"
        if _plot_training_curves(metrics, p1):
            created.append(p1)
    if evals:
        p2 = target / "cer_wer_comparison.png"
        if _plot_cer_wer_bars(evals, p2):
            created.append(p2)
    ft_candidate = "whisper_th_lora" if "whisper_th_lora" in evals else next((k for k in evals if k != "base"), None)
    if "base" in evals and ft_candidate:
        p3 = target / "transcript_diff_card.png"
        if _plot_transcript_diff_card(res_dir, p3, ft_run=ft_candidate):
            created.append(p3)
    return created
