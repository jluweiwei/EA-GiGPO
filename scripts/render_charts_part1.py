#!/usr/bin/env python3
"""Clean publication-grade SVG chart helpers + Figs 1 & 2 for EA-GiGPO final report."""
from __future__ import annotations

import glob
import math
import os
import re
from xml.sax.saxutils import escape

PALETTE = {
    "base": "#E07A2E",   # Warm orange: Baseline GiGPO
    "ea": "#1B8A5A",     # Deep emerald: EA-GiGPO (Ours)
    "accent": "#2E6BE0", # Royal blue
    "grid": "#E5E7EB",
    "axis": "#374151",
    "text": "#111827",
    "muted": "#6B7280",
    "bg": "#FFFFFF",
}


def parse_exp_logs(pattern: str):
    """Parse & stitch multi-session verl logs; later session overwrites resumed overlap."""
    train, val = {}, {}
    for path in sorted(glob.glob(pattern)):
        raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", open(path, errors="ignore").read())
        for line in raw.splitlines():
            m = re.search(r"step:(\d+)\s+-\s+(.*)", line)
            if not m:
                continue
            step = int(m.group(1))
            kvs = {k: float(v) for k, v in re.findall(r"([a-zA-Z0-9_./-]+):([-+]?\d+(?:\.\d+)?)", m.group(2))}
            if "val/success_rate" in kvs:
                val[step] = kvs
            if "timing_s/step" in kvs:
                train[step] = kvs
    return train, val


def moving_avg(xs, ys, win=5):
    out = []
    for i in range(len(ys)):
        lo = max(0, i - win + 1)
        out.append(sum(ys[lo : i + 1]) / (i - lo + 1))
    return xs, out


def nice_ticks(vmin: float, vmax: float, count: int = 5):
    if vmax <= vmin:
        vmax = vmin + 1.0
    span = vmax - vmin
    raw = span / max(1, count - 1)
    mag = 10 ** math.floor(math.log10(raw))
    step = raw / mag
    for cand in (1, 2, 2.5, 5, 10):
        if step <= cand:
            step = cand * mag
            break
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks = []
    v = lo
    while v <= hi + step * 1e-6:
        ticks.append(round(v, 6))
        v += step
    return lo, hi, ticks


class SvgCanvas:
    def __init__(self, w: int, h: int, title: str = ""):
        self.w, self.h = w, h
        self.elems = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;}</style>',
            f'<rect width="{w}" height="{h}" fill="{PALETTE["bg"]}" rx="12"/>',
        ]
        if title:
            self.elems.append(
                f'<text x="{w/2:.1f}" y="34" text-anchor="middle" font-size="20" font-weight="700" fill="{PALETTE["text"]}">{escape(title)}</text>'
            )

    def add(self, s: str):
        self.elems.append(s)

    def line_panel(
        self, x0, y0, pw, ph, title, xlabel, ylabel, series,
        ylim=None, xlim=(0, 60), hline=None, markers=False, legend_loc="tr"
    ):
        pl, pr, pt, pb = 62, 18, 36, 46
        ix, iy, iw, ih = x0 + pl, y0 + pt, pw - pl - pr, ph - pt - pb
        self.add(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FAFAFA" stroke="#E5E7EB" rx="8"/>')
        self.add(f'<text x="{ix + iw/2:.1f}" y="{y0 + 23}" text-anchor="middle" font-size="15" font-weight="600" fill="{PALETTE["text"]}">{escape(title)}</text>')

        all_y = [y for s in series for y in s["ys"]]
        ymin = ylim[0] if ylim else min(all_y) * (1.08 if min(all_y) < 0 else 0.92)
        ymax = ylim[1] if ylim else max(all_y) * (1.08 if max(all_y) > 0 else 0.92)
        if ylim is None and ymin == ymax:
            ymin, ymax = ymin - 1, ymax + 1
        ymin, ymax, yticks = nice_ticks(ymin, ymax, 5)
        xmin, xmax = xlim
        xticks = [0, 10, 20, 30, 40, 50, 60] if xmax == 60 else list(range(int(xmin), int(xmax) + 1, max(1, int((xmax - xmin) / 5))))

        sx = lambda v: ix + (v - xmin) / max(1e-9, xmax - xmin) * iw
        sy = lambda v: iy + ih - (v - ymin) / max(1e-9, ymax - ymin) * ih

        # Grid & ticks
        for yt in yticks:
            yy = sy(yt)
            if iy - 1 <= yy <= iy + ih + 1:
                self.add(f'<line x1="{ix}" y1="{yy:.1f}" x2="{ix+iw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
                lbl = f"{yt:.2f}" if abs(ymax - ymin) < 2 else (f"{yt:.1f}" if abs(yt - round(yt)) > 1e-4 else f"{int(round(yt))}")
                self.add(f'<text x="{ix-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11.5" fill="{PALETTE["muted"]}">{lbl}</text>')
        for xt in xticks:
            xx = sx(xt)
            self.add(f'<line x1="{xx:.1f}" y1="{iy}" x2="{xx:.1f}" y2="{iy+ih}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
            self.add(f'<text x="{xx:.1f}" y="{iy+ih+18}" text-anchor="middle" font-size="11.5" fill="{PALETTE["muted"]}">{xt}</text>')

        self.add(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="none" stroke="#9CA3AF" stroke-width="1.2"/>')
        self.add(f'<text x="{ix+iw/2:.1f}" y="{y0+ph-8}" text-anchor="middle" font-size="12" fill="{PALETTE["axis"]}">{escape(xlabel)}</text>')
        self.add(f'<text x="{x0+16}" y="{iy+ih/2:.1f}" text-anchor="middle" font-size="12" fill="{PALETTE["axis"]}" transform="rotate(-90 {x0+16} {iy+ih/2:.1f})">{escape(ylabel)}</text>')

        # Plot lines
        for s in series:
            pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(s["xs"], s["ys"]))
            dash = ' stroke-dasharray="6,4"' if s.get("dashed") else ""
            self.add(f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s.get("lw", 2.5)}"{dash} stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>')
            if markers or s.get("markers"):
                for x, y in zip(s["xs"], s["ys"]):
                    self.add(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.2" fill="{s["color"]}" stroke="#FFF" stroke-width="1.2"/>')

        if hline is not None:
            hy = sy(hline[0])
            self.add(f'<line x1="{ix}" y1="{hy:.1f}" x2="{ix+iw}" y2="{hy:.1f}" stroke="#DC2626" stroke-width="1.4" stroke-dasharray="5,4"/>')
            pill_w = max(130, len(hline[1]) * 6.8 + 16)
            px = ix + 24
            py = hy + 6
            self.add(f'<rect x="{px:.1f}" y="{py:.1f}" width="{pill_w:.1f}" height="19" fill="#FFFFFF" fill-opacity="0.95" stroke="#FCA5A5" stroke-width="1" rx="4"/>')
            self.add(f'<text x="{px+8:.1f}" y="{py+13.5:.1f}" text-anchor="start" font-size="10.5" font-weight="600" fill="#DC2626">{escape(hline[1])}</text>')

        # Legend
        lw_box = 175
        lh_box = 14 + 20 * len(series)
        lx = ix + iw - lw_box - 10 if "r" in legend_loc else ix + 10
        ly = iy + 10 if "t" in legend_loc else iy + ih - lh_box - 10
        self.add(f'<rect x="{lx}" y="{ly}" width="{lw_box}" height="{lh_box}" fill="#FFFFFF" fill-opacity="0.92" stroke="#D1D5DB" rx="5"/>')
        for idx, s in enumerate(series):
            yy = ly + 17 + idx * 20
            self.add(f'<line x1="{lx+10}" y1="{yy-4}" x2="{lx+30}" y2="{yy-4}" stroke="{s["color"]}" stroke-width="2.6"/>')
            self.add(f'<text x="{lx+36}" y="{yy}" font-size="11.5" font-weight="600" fill="{PALETTE["text"]}">{escape(s["label"])}</text>')

    def save(self, path: str):
        self.elems.append("</svg>")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.elems))


def render_fig1_fig2(log_dir: str, out_dir: str):
    b_tr, b_va = parse_exp_logs(os.path.join(log_dir, "exp2_baseline_gigpo_*.log"))
    e_tr, e_va = parse_exp_logs(os.path.join(log_dir, "exp3_ea_gigpo_*.log"))
    bs, es = sorted(b_tr), sorted(e_tr)
    bvs, evs = sorted(b_va), sorted(e_va)

    # Fig 1: Held-out Val Success Rate + Held-out Val Score + Train SR (5-step MA)
    c1 = SvgCanvas(1280, 440, "EA-GiGPO vs Baseline GiGPO: Learning Curves & Sample Efficiency (Qwen2.5-1.5B + ALFWorld)")
    c1.line_panel(
        20, 56, 400, 364, "Held-out Validation Success Rate (ID, 32 games)", "Training Step", "Success Rate (%)",
        [
            {"label": "GiGPO (Baseline)", "xs": bvs, "ys": [b_va[s]["val/success_rate"] * 100 for s in bvs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": evs, "ys": [e_va[s]["val/success_rate"] * 100 for s in evs], "color": PALETTE["ea"]},
        ],
        ylim=(0, 26), markers=True, legend_loc="tl",
    )
    c1.line_panel(
        440, 56, 400, 364, "Held-out Validation Score (ID, 32 games)", "Training Step", "Mean Episode Score",
        [
            {"label": "GiGPO (Baseline)", "xs": bvs, "ys": [b_va[s]["val/text/test_score"] for s in bvs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": evs, "ys": [e_va[s]["val/text/test_score"] for s in evs], "color": PALETTE["ea"]},
        ],
        ylim=(0, 1.5), markers=True, legend_loc="tl",
    )
    bx, by = moving_avg(bs, [b_tr[s]["episode/success_rate"] * 100 for s in bs], 5)
    ex, ey = moving_avg(es, [e_tr[s]["episode/success_rate"] * 100 for s in es], 5)
    c1.line_panel(
        860, 56, 400, 364, "Training Success Rate (5-step MA)", "Training Step", "Success Rate (%)",
        [
            {"label": "GiGPO (Baseline)", "xs": bx, "ys": by, "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": ex, "ys": ey, "color": PALETTE["ea"]},
        ],
        ylim=(0, 28), legend_loc="tl",
    )
    c1.save(os.path.join(out_dir, "fig1_learning_curves.svg"))

    # Fig 2: 2x2 Training Dynamics (Entropy, Min Advantage Spike, KL, Grad Norm)
    c2 = SvgCanvas(1160, 760, "Training Dynamics & Stability: Noise Spike Elimination and Variance Reduction")
    c2.line_panel(
        20, 56, 550, 332, "Policy Entropy (Exploration Preservation)", "Training Step", "Token Entropy",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["actor/entropy_loss"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["actor/entropy_loss"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(0.65, 1.30), legend_loc="tl",
    )
    c2.line_panel(
        590, 56, 550, 332, "Min Step Advantage (Noise Spike Check)", "Training Step", "Min Advantage",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["critic/advantages/min"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["critic/advantages/min"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(-28, 0), hline=(-5.0, "EA-GiGPO Clip Bound (-5.0)"), legend_loc="br",
    )
    c2.line_panel(
        20, 408, 550, 332, "KL Divergence to Reference Policy", "Training Step", "KL Loss",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["actor/kl_loss"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["actor/kl_loss"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(0, 0.095), legend_loc="tl",
    )
    c2.line_panel(
        590, 408, 550, 332, "Actor Gradient Norm (39.8% Lower Mean)", "Training Step", "Grad Norm (L2)",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["actor/grad_norm"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["actor/grad_norm"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(0, 4.6), legend_loc="tr",
    )
    c2.save(os.path.join(out_dir, "fig2_training_dynamics.svg"))
    print("Saved fig1_learning_curves.svg & fig2_training_dynamics.svg")


if __name__ == "__main__":
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    render_fig1_fig2(
        os.path.join(repo_root, "results", "logs"),
        os.path.join(repo_root, "assets", "figures"),
    )
