#!/usr/bin/env python3
"""Render Figs 3, 4, 5 (Behavior, Mechanism/Efficiency, 128-game ID/OOD Breakdown) + convert SVGs to PNGs."""
from __future__ import annotations

import os
import re
import subprocess
from xml.sax.saxutils import escape

from render_charts_part1 import PALETTE, SvgCanvas, nice_ticks, parse_exp_logs


def parse_eval_file(path: str) -> dict[str, float]:
    raw = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", open(path, errors="ignore").read())
    for line in raw.splitlines():
        if "val/success_rate:" in line:
            return {k: float(v) for k, v in re.findall(r"([a-zA-Z0-9_./-]+):([-+]?\d+(?:\.\d+)?)", line)}
    return {}


def draw_grouped_bar_panel(
    c: SvgCanvas, x0, y0, pw, ph, title, ylabel, categories, base_vals, ea_vals,
    ylim=(0, 55), fmt="{:.1f}%"
):
    pl, pr, pt, pb = 62, 18, 40, 74
    ix, iy, iw, ih = x0 + pl, y0 + pt, pw - pl - pr, ph - pt - pb
    c.add(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#FAFAFA" stroke="#E5E7EB" rx="8"/>')
    c.add(f'<text x="{ix+iw/2:.1f}" y="{y0+25}" text-anchor="middle" font-size="15.5" font-weight="600" fill="{PALETTE["text"]}">{escape(title)}</text>')

    ymin, ymax, yticks = nice_ticks(ylim[0], ylim[1], 5)
    sy = lambda v: iy + ih - (v - ymin) / max(1e-9, ymax - ymin) * ih

    for yt in yticks:
        yy = sy(yt)
        if iy - 1 <= yy <= iy + ih + 1:
            c.add(f'<line x1="{ix}" y1="{yy:.1f}" x2="{ix+iw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" stroke-width="1"/>')
            lbl = f"{yt:.1f}" if abs(ymax - ymin) < 3 else f"{int(round(yt))}"
            c.add(f'<text x="{ix-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11.5" fill="{PALETTE["muted"]}">{lbl}</text>')

    c.add(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" fill="none" stroke="#9CA3AF" stroke-width="1.2"/>')
    c.add(f'<text x="{x0+16}" y="{iy+ih/2:.1f}" text-anchor="middle" font-size="12" fill="{PALETTE["axis"]}" transform="rotate(-90 {x0+16} {iy+ih/2:.1f})">{escape(ylabel)}</text>')

    n = len(categories)
    slot = iw / n
    bw = min(36.0, slot * 0.34)
    gap = 4.0
    for i, (cat, bv, ev) in enumerate(zip(categories, base_vals, ea_vals)):
        cx = ix + slot * (i + 0.5)
        for val, col, dx in ((bv, PALETTE["base"], -(bw + gap / 2)), (ev, PALETTE["ea"], gap / 2)):
            bh = max(2.0, (sy(0) - sy(val)))
            by = sy(val)
            c.add(f'<rect x="{cx+dx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            c.add(f'<text x="{cx+dx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="{col}">{fmt.format(val)}</text>')
        # Multi-line category label
        for li, part in enumerate(cat.split("\n")):
            c.add(f'<text x="{cx:.1f}" y="{iy+ih+18+li*14}" text-anchor="middle" font-size="11.5" fill="{PALETTE["text"]}">{escape(part)}</text>')

    # Legend top-right
    lx, ly = ix + iw - 178, iy + 10
    c.add(f'<rect x="{lx}" y="{ly}" width="168" height="50" fill="#FFFFFF" fill-opacity="0.94" stroke="#D1D5DB" rx="5"/>')
    for idx, (lbl, col) in enumerate((("GiGPO (Baseline)", PALETTE["base"]), ("EA-GiGPO (Ours)", PALETTE["ea"]))):
        yy = ly + 19 + idx * 20
        c.add(f'<rect x="{lx+10}" y="{yy-10}" width="14" height="11" fill="{col}" rx="2"/>')
        c.add(f'<text x="{lx+30}" y="{yy}" font-size="11.5" font-weight="600" fill="{PALETTE["text"]}">{escape(lbl)}</text>')


def render_figs_3_4_5(log_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    b_tr, _ = parse_exp_logs(os.path.join(log_dir, "exp2_baseline_gigpo_*.log"))
    e_tr, _ = parse_exp_logs(os.path.join(log_dir, "exp3_ea_gigpo_*.log"))
    bs, es = sorted(b_tr), sorted(e_tr)

    # Fig 3: Agent Behavior (CoT Response Length, Valid Action Ratio, Early-Stop Stuck Ratio)
    c3 = SvgCanvas(1280, 430, "Agent Behavior Evolution: Deeper CoT Reasoning & Loop Elimination")
    c3.line_panel(
        20, 56, 400, 354, "Mean CoT Response Length (+31.7% Deeper)", "Training Step", "Tokens / Turn",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["response_length/mean"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["response_length/mean"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(65, 135), legend_loc="tl",
    )
    c3.line_panel(
        440, 56, 400, 354, "Valid Action Ratio (%)", "Training Step", "Valid Ratio (%)",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["episode/valid_action_ratio"] * 100 for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["episode/valid_action_ratio"] * 100 for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(82, 101), legend_loc="br",
    )
    c3.line_panel(
        860, 56, 400, 354, "Stuck-Loop Early-Stop Ratio (65.6% -> ~9%)", "Training Step", "Early-Stopped Episodes (%)",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [0.0 for _ in bs], "color": PALETTE["base"], "dashed": True},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["rollout/early_stop_stuck_ratio"] * 100 for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(0, 72), legend_loc="tr",
    )
    c3.save(os.path.join(out_dir, "fig3_agent_behavior.svg"))

    # Fig 4: Mechanism Proof (Anchor Group De-Aliasing + Active-Only vLLM Call Savings + Episode Length)
    c4 = SvgCanvas(1280, 430, "Mechanism Diagnostics: Progress-Anchor De-Aliasing & Active-Only Rollout Savings")
    c4.line_panel(
        20, 56, 400, 354, "Step-Level Anchor Group Size (De-Aliasing)", "Training Step", "Avg Group Size (n_g)",
        [
            {"label": "GiGPO Raw Obs (6.13)", "xs": bs, "ys": [b_tr[s]["ea_gigpo/step_group_avg_size"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO Anchor (3.36)", "xs": es, "ys": [e_tr[s]["ea_gigpo/step_group_avg_size"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(2.0, 9.0), legend_loc="tr",
    )
    c4.line_panel(
        440, 56, 400, 354, "Active-Only vLLM Step Call Savings (%)", "Training Step", "Calls Saved (%)",
        [
            {"label": "GiGPO Vanilla (0%)", "xs": bs, "ys": [0.0 for _ in bs], "color": PALETTE["base"], "dashed": True},
            {"label": "EA-GiGPO Active-Only", "xs": es, "ys": [e_tr[s]["rollout/active_step_savings_ratio"] * 100 for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(0, 36), legend_loc="tr",
    )
    c4.line_panel(
        860, 56, 400, 354, "Mean Episode Length (Turns)", "Training Step", "Turns / Episode",
        [
            {"label": "GiGPO (Baseline)", "xs": bs, "ys": [b_tr[s]["episode/length/mean"] for s in bs], "color": PALETTE["base"]},
            {"label": "EA-GiGPO (Ours)", "xs": es, "ys": [e_tr[s]["episode/length/mean"] for s in es], "color": PALETTE["ea"]},
        ],
        ylim=(19, 31), legend_loc="br",
    )
    c4.save(os.path.join(out_dir, "fig4_mechanism_efficiency.svg"))

    # Fig 5: Official 128-game ID vs OOD Overall + 6 ALFWorld OOD Sub-tasks
    b_id = parse_eval_file(os.path.join(log_dir, "eval_exp2_baseline_gigpo_step60_eval_in_distribution_active_True.log"))
    b_ood = parse_eval_file(os.path.join(log_dir, "eval_exp2_baseline_gigpo_step60_eval_out_of_distribution_active_True.log"))
    e_id = parse_eval_file(os.path.join(log_dir, "eval_exp3_ea_gigpo_step60_eval_in_distribution_active_True.log"))
    e_ood = parse_eval_file(os.path.join(log_dir, "eval_exp3_ea_gigpo_step60_eval_out_of_distribution_active_True.log"))

    c5 = SvgCanvas(1280, 470, "Official 128-Game ALFWorld Evaluation (Step 60): ID & OOD Generalization Breakdown")
    draw_grouped_bar_panel(
        c5, 20, 56, 460, 394,
        "Overall ID vs OOD Success Rate (128 games each)", "Success Rate (%)",
        ["ID\n(valid_seen)", "OOD\n(valid_unseen)", "ID -> OOD\nDrop (lower better)"],
        [b_id["val/success_rate"] * 100, b_ood["val/success_rate"] * 100, (b_id["val/success_rate"] - b_ood["val/success_rate"]) * 100],
        [e_id["val/success_rate"] * 100, e_ood["val/success_rate"] * 100, (e_id["val/success_rate"] - e_ood["val/success_rate"]) * 100],
        ylim=(0, 30), fmt="{:.1f}%",
    )
    tasks = [
        ("Pick &\nPlace", "val/pick_and_place_success_rate"),
        ("Look in\nLight", "val/look_at_obj_in_light_success_rate"),
        ("Clean &\nPlace", "val/pick_clean_then_place_in_recep_success_rate"),
        ("Heat &\nPlace", "val/pick_heat_then_place_in_recep_success_rate"),
        ("Cool &\nPlace", "val/pick_cool_then_place_in_recep_success_rate"),
    ]
    draw_grouped_bar_panel(
        c5, 500, 56, 760, 394,
        "OOD (valid_unseen) Per-Task Success Rate Breakdown (128 games)", "OOD Success Rate (%)",
        [t[0] for t in tasks],
        [b_ood.get(t[1], 0.0) * 100 for t in tasks],
        [e_ood.get(t[1], 0.0) * 100 for t in tasks],
        ylim=(0, 60), fmt="{:.1f}%",
    )
    c5.save(os.path.join(out_dir, "fig5_id_ood_breakdown.svg"))
    print("Saved fig3, fig4, fig5 SVGs")

    # Convert all SVGs -> crisp 2x Retina PNGs via headless Chrome (exact aspect ratio, no cropping)
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith(".svg"):
            src = os.path.join(out_dir, fn)
            txt = open(src, encoding="utf-8").read()
            mw = re.search(r'width="(\d+)"', txt)
            mh = re.search(r'height="(\d+)"', txt)
            w, h = (int(mw.group(1)), int(mh.group(1))) if (mw and mh) else (1280, 440)
            dst_png = src[:-4] + ".png"
            subprocess.run(
                [
                    chrome,
                    "--headless=new",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    "--force-device-scale-factor=2",
                    f"--window-size={w},{h}",
                    f"--screenshot={dst_png}",
                    f"file://{src}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            print(f"Rendered 2x Retina PNG ({w*2}x{h*2}): {os.path.basename(dst_png)}")


if __name__ == "__main__":
    from render_charts_part1 import render_fig1_fig2
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    log_dir = os.path.join(repo_root, "results", "logs")
    out_dir = os.path.join(repo_root, "assets", "figures")
    os.makedirs(out_dir, exist_ok=True)
    render_fig1_fig2(log_dir, out_dir)
    render_figs_3_4_5(log_dir, out_dir)
