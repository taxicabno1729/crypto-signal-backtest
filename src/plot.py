"""Write an equity-curve chart.

Uses matplotlib when available (PNG); otherwise emits a dependency-free SVG so
the artifact is always produced even on a bare interpreter.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _svg(curves: dict[str, np.ndarray], out: Path, title: str) -> None:
    width, height, pad = 900, 420, 48
    all_vals = np.concatenate([v for v in curves.values() if len(v)])
    lo, hi = float(all_vals.min()), float(all_vals.max())
    span = (hi - lo) or 1.0
    n = max(len(v) for v in curves.values())

    def x(i: int) -> float:
        return pad + (width - 2 * pad) * (i / max(n - 1, 1))

    def y(v: float) -> float:
        return height - pad - (height - 2 * pad) * ((v - lo) / span)

    colors = ["#2563eb", "#f59e0b", "#10b981", "#ef4444"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui,sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad}" y="26" font-size="16" font-weight="600" fill="#111827">{title}</text>',
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#d1d5db"/>',
        f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#d1d5db"/>',
        f'<text x="6" y="{y(hi):.1f}" font-size="11" fill="#6b7280">{hi:.2f}</text>',
        f'<text x="6" y="{y(lo):.1f}" font-size="11" fill="#6b7280">{lo:.2f}</text>',
    ]
    for k, (name, vals) in enumerate(curves.items()):
        if not len(vals):
            continue
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        color = colors[k % len(colors)]
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/>'
        )
        parts.append(
            f'<text x="{pad + 12 + (k % 4) * 190}" y="{height - 22 + (k // 4) * 16}" '
            f'font-size="12" fill="{color}">{name}</text>'
        )
    parts.append("</svg>")
    out.write_text("\n".join(parts))


def save_equity_curve(curves: dict[str, np.ndarray], out_stem: str, title: str) -> str:
    """Save the chart; returns the path actually written."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 4.2))
        for name, vals in curves.items():
            if len(vals):
                ax.plot(vals, label=name, linewidth=1.6)
        ax.set_title(title)
        ax.set_ylabel("equity (start = 1.0)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
        fig.tight_layout()
        out = Path(out_stem + ".png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        return str(out)
    except Exception:
        out = Path(out_stem + ".svg")
        _svg(curves, out, title)
        return str(out)
