"""Regenerate the README animations in assets/ from the numbers recorded in the notebook run.

Usage:  python scripts/make_gifs.py        (needs matplotlib, numpy, pillow)

Every number and model output below is copied from the saved Colab run
(ppo_tool_use_llm.ipynb outputs / results.json). Nothing is simulated.
"""
import io
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "assets"

# ---- recorded results -------------------------------------------------------
STEPS = [20, 40, 60, 80, 100]
REWARD = [0.400, 0.200, 0.200, 0.200, 0.200]
KL = [20.1964, 15.8237, 64.5959, 30.9158, 21.9148]
METRICS = {  # held-out test set, n = 100, greedy decoding
    "Base": (0.00, 0.00, 0.00),
    "SFT": (0.00, 1.00, 0.20),
    "RL": (0.05, 1.00, 0.24),
}
SFT_TRAIN_LOSS, SFT_VAL_LOSS = 0.9849, 0.5008
# test example 2, first two lines of each checkpoint's greedy output
EXAMPLE = "(17 - 13) + 3"
GOLD = 7
OUTPUTS = {
    "Base": ("<integer>", "Expression: (17 - 13) + 3", "echoes the prompt"),
    "SFT": ("17 - 13 = 0. 0 + 3 = 0.", "Answer: 0 + 3 = 0.", "format learned, collapsed to 0"),
    "RL": ("17 - 13 = 17. 17 + 3 = 3.", "Answer: 3 - 13 = 3.", "format kept, real numbers, still wrong"),
}

# ---- style ------------------------------------------------------------------
BG, INK, MUTED, FAINT = "#ffffff", "#1f2937", "#6b7280", "#e5e7eb"
C_BASE, C_SFT, C_RL, GOOD, BAD = "#9ca3af", "#4c78a8", "#f58518", "#2e9e6b", "#d64545"
MONO = "DejaVu Sans Mono"
W, H = 9.6, 5.4


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), c + h


def canvas():
    fig = plt.figure(figsize=(W, H), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 96)
    ax.set_ylim(54, 0)  # y grows downward
    ax.axis("off")
    return fig, ax


def grab(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def save_gif(frames, durations, name):
    pal = [f.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(OUT / name, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=2)
    print(f"{name}: {len(frames)} frames, {(OUT / name).stat().st_size / 1024:.0f} KB")


def box(ax, x, y, w, h, fc, ec, lw=1.5, r=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))


def arrow(ax, p, q, color=MUTED, lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0))


def reveal(s, f):
    return s[: int(round(len(s) * f))]


def header(ax, title, sub=None):
    ax.text(3, 5, title, fontsize=17, fontweight="bold", color=INK, va="center")
    if sub:
        ax.text(3, 9.6, sub, fontsize=10.5, color=MUTED, va="center")


# =============================================================================
# 1. pipeline.gif: how the whole thing runs, stage by stage
# =============================================================================
STAGES = [
    ("Data", C_BASE, "1,200 seeded arithmetic problems", "split 800 SFT / 200 val / 100 RL / 100 test",
     "Expression: (17 - 13) + 3", "gold answer: 7"),
    ("SFT", C_SFT, "distilgpt2 learns the two-line format", f"1 epoch, prompt tokens masked, val loss {SFT_VAL_LOSS:.2f}",
     "17 - 13 = 0. 0 + 3 = 0.", "Answer: 0     (format 0% -> 100%, but collapsed to 0)"),
    ("RL", C_RL, "REINFORCE + KL penalty to frozen SFT model", "100 steps, batch 4, beta 0.1, reward 1.0 / 0.2 / 0.0",
     "17 - 13 = 17. 17 + 3 = 3.", "Answer: 3     (real numbers, still wrong)"),
    ("Eval", GOOD, "100 held-out problems, greedy decoding", "exact accuracy: base 0, SFT 0, RL 5 / 100",
     "format adherence: 0%  ->  100%  ->  100%", "avg reward: 0.00  ->  0.20  ->  0.24"),
    ("Tool use", "#8b5cf6", "20 word problems -> calculator", "the expression is GIVEN, so 20 / 20 is the tool's ceiling",
     "calculator((18 - 5) + 8)  ->  21", "RL model answering directly: 0 / 20"),
]


def pipeline_frame(stage, frac):
    fig, ax = canvas()
    header(ax, "How it runs", "SFT + REINFORCE-with-KL fine-tuning of distilgpt2 (82M params), then calculator tool use")
    bw, gap, x0, y0, bh = 15.5, 3.6, 3, 15, 8
    for i, (name, col, *_rest) in enumerate(STAGES):
        x = x0 + i * (bw + gap)
        on = stage is not None and i <= stage
        box(ax, x, y0, bw, bh, col if on else "#f3f4f6", col if on else FAINT, lw=2)
        ax.text(x + bw / 2, y0 + bh / 2, name, ha="center", va="center", fontsize=13, fontweight="bold",
                color="white" if on else MUTED)
        if i < len(STAGES) - 1:
            arrow(ax, (x + bw + 0.4, y0 + bh / 2), (x + bw + gap - 0.4, y0 + bh / 2),
                  color=INK if stage is not None and i < stage else FAINT)
    if stage is not None:
        name, col, l1, l2, ex1, ex2 = STAGES[stage]
        box(ax, 3, 28, 90, 22, "#fafafa", col, lw=2)
        ax.text(6, 32.5, l1, fontsize=14, fontweight="bold", color=INK, va="center")
        ax.text(6, 37, l2, fontsize=11, color=MUTED, va="center")
        ax.text(6, 42.5, reveal(ex1, frac), fontsize=12.5, family=MONO, color=INK, va="center")
        ax.text(6, 46.8, reveal(ex2, frac), fontsize=11.5, family=MONO, color=col if stage in (1, 2) else MUTED, va="center")
    return grab(fig)


def pipeline_end():
    fig, ax = canvas()
    header(ax, "What it shows, and what it doesn't")
    rows = [
        ("Shows", GOOD, "SFT teaches the format (0% -> 100%); the SFT -> RL -> eval -> tool pipeline runs end to end."),
        ("Not full PPO", BAD, "REINFORCE + KL: no clipped ratio, no value head, no reward baseline."),
        ("Noisy", BAD, "0 -> 5% is 0/100 vs 5/100 from one seed: too small to call a real gain."),
        ("Drift", BAD, "KL reaches 16-65 nats while reward stays 0.2: it drifts more than it learns to compute."),
        ("Ceiling", BAD, "Tool use 20 / 20 is given the expression, so it measures the calculator, not the model."),
    ]
    for i, (k, c, t) in enumerate(rows):
        y = 16 + i * 7.4
        box(ax, 3, y - 2.6, 17, 5.2, c, c, r=1)
        ax.text(11.5, y, k, ha="center", va="center", fontsize=11, fontweight="bold", color="white")
        ax.text(22, y, t, va="center", fontsize=10.6, color=INK)
    return grab(fig)


def make_pipeline():
    frames, dur = [], []
    f = pipeline_frame(None, 0)
    frames.append(f), dur.append(900)
    for s in range(len(STAGES)):
        for fr, d in [(0.0, 300), (0.4, 250), (0.75, 250), (1.0, 2000)]:
            frames.append(pipeline_frame(s, fr)), dur.append(d)
    frames.append(pipeline_end()), dur.append(6000)
    save_gif(frames, dur, "pipeline.gif")


# =============================================================================
# 2. rl_loop.gif: one REINFORCE step, then the real training log
# =============================================================================
LOOP = [
    ("1  Sample 4 prompts", "from the 100 RL-train expressions"),
    ("2  Policy samples responses", "temperature 0.9, top-p 0.95, up to 80 tokens"),
    ("3  Rule-based reward", "1.0 correct | 0.2 well-formed, wrong | 0.0 malformed"),
    ("4  KL to frozen SFT model", "kl = log pi(y|x) - log pi_ref(y|x), summed over generated tokens"),
    ("5  Loss + AdamW step", "loss = -mean( r * log pi  -  0.1 * kl ),  grad-norm clip 1.0"),
]


def loop_frame(active, npts, note=False):
    fig, ax = canvas()
    header(ax, "One RL step, repeated 100 times", "REINFORCE + KL penalty (not full PPO)")
    y0, bh, gap = 13, 5.6, 2.2
    for i, (t, sub) in enumerate(LOOP):
        y = y0 + i * (bh + gap)
        on = active is not None and i <= active
        cur = active == i
        box(ax, 3, y, 44, bh, "#fff4e6" if cur else ("#f9fafb" if on else "#ffffff"), C_RL if cur else (MUTED if on else FAINT), lw=2.2 if cur else 1.3)
        ax.text(5, y + 1.9, t, fontsize=11.5, fontweight="bold", color=INK if on else "#b0b5bd", va="center")
        ax.text(5, y + 4.2, sub, fontsize=7.8, color=MUTED if on else "#c3c7cd", va="center")
        if i < len(LOOP) - 1:
            arrow(ax, (25, y + bh + 0.2), (25, y + bh + gap - 0.2), color=INK if on and (active or 0) > i else FAINT)
    if active is not None and active >= 4:
        ax.add_patch(FancyArrowPatch((47.3, y0 + 4 * (bh + gap) + bh / 2), (47.3, y0 + bh * 0.5 + gap * 0.2 + (bh + gap)),
                                     connectionstyle="arc3,rad=-0.0", arrowstyle="-|>", mutation_scale=11, color=C_RL, lw=1.6, ls="--"))
        ax.text(49, 33, "repeat", rotation=90, fontsize=9, color=C_RL, va="center")
    # right: the real log
    r1 = fig.add_axes([0.575, 0.57, 0.395, 0.22])
    r2 = fig.add_axes([0.575, 0.22, 0.395, 0.22])
    for a, ys, col, ttl, lim in [(r1, REWARD, C_RL, "batch mean reward", (0, 0.5)), (r2, KL, C_SFT, "batch mean KL to SFT (nats)", (0, 70))]:
        a.set_facecolor(BG)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.set_xlim(14, 106), a.set_ylim(*lim), a.set_xticks(STEPS)
        a.tick_params(labelsize=8, colors=MUTED)
        a.set_title(ttl, fontsize=9.5, loc="left", color=INK)
        if npts:
            a.plot(STEPS[:npts], ys[:npts], "o-", color=col, lw=2.2, ms=6)
    r2.set_xlabel("RL step (logged every 20; batch of 4, so noisy)", fontsize=8, color=MUTED)
    if note:
        ax.text(57.5, 51.6, "KL up to 65 nats, reward stuck at 0.2: drift, not learning",
                fontsize=8.3, color=BAD, va="center", fontweight="bold")
    return grab(fig)


def make_loop():
    frames, dur = [], []
    frames.append(loop_frame(None, 0)), dur.append(700)
    for i in range(len(LOOP)):
        frames.append(loop_frame(i, 0)), dur.append(1500)
    for n in range(1, 6):
        frames.append(loop_frame(4, n)), dur.append(900)
    frames.append(loop_frame(4, 5, note=True)), dur.append(6500)
    save_gif(frames, dur, "rl_loop.gif")


# =============================================================================
# 3. results.gif: outputs, metrics with uncertainty, tool-use ceiling
# =============================================================================
def results_outputs(fracs):
    fig, ax = canvas()
    header(ax, f"Same prompt, three checkpoints:  {EXAMPLE}   (gold = {GOLD})", "greedy decoding, first two lines of each output")
    cols = {"Base": C_BASE, "SFT": C_SFT, "RL": C_RL}
    for i, (k, (l1, l2, verdict)) in enumerate(OUTPUTS.items()):
        y = 15 + i * 12.5
        box(ax, 3, y, 90, 10.5, "#fafafa", cols[k], lw=1.8)
        box(ax, 3, y, 11, 10.5, cols[k], cols[k], lw=1.8)
        ax.text(8.5, y + 5.25, k, color="white", fontsize=13, fontweight="bold", ha="center", va="center")
        f = fracs[i]
        ax.text(16, y + 3.3, reveal(l1, min(1, f * 1.6)), family=MONO, fontsize=11.5, color=INK, va="center")
        ax.text(16, y + 7.3, reveal(l2, max(0, min(1, f * 1.6 - 0.6))), family=MONO, fontsize=11.5, color=INK, va="center")
        if f >= 1:
            ax.text(91, y + 5.25, verdict, fontsize=9.5, color=MUTED if k == "Base" else BAD, ha="right", va="center", style="italic")
    return grab(fig)


def results_bars(t):
    fig, ax = canvas()
    header(ax, "Held-out test set (n = 100)", "SFT teaches the format; RL moves exact accuracy from 0 to 5 correct out of 100")
    names = ["Exact accuracy", "Format adherence", "Average reward"]
    cols = {"Base": C_BASE, "SFT": C_SFT, "RL": C_RL}
    ph = fig.add_axes([0.07, 0.14, 0.62, 0.66])
    ph.set_facecolor(BG)
    for sp in ("top", "right"):
        ph.spines[sp].set_visible(False)
    w = 0.26
    for j, (k, vals) in enumerate(METRICS.items()):
        for m in range(3):
            v = vals[m] * t
            ph.bar(m + (j - 1) * w, v, w, color=cols[k], label=k if m == 0 else None)
            if t >= 1:
                ph.text(m + (j - 1) * w, v + 0.02, f"{vals[m]:.2f}", ha="center", fontsize=8.5, color=INK)
    ph.set_xticks(range(3)), ph.set_xticklabels(names, fontsize=10)
    ph.set_ylim(0, 1.12), ph.tick_params(labelsize=8.5, colors=MUTED)
    ph.legend(frameon=False, fontsize=9.5, loc="upper left")
    lo0, hi0 = wilson(0, 100)
    lo5, hi5 = wilson(5, 100)
    if t >= 1:
        box(ax, 72.5, 17, 22, 28, "#fff4e6", C_RL, lw=1.6)
        ax.text(83.5, 21, "Read with care", ha="center", fontsize=10.5, fontweight="bold", color=INK, va="center")
        txt = ["SFT: 0 / 100", f"  95% CI {lo0 * 100:.1f}-{hi0 * 100:.1f}%", "RL:  5 / 100", f"  95% CI {lo5 * 100:.1f}-{hi5 * 100:.1f}%",
               "", "The intervals nearly", "overlap, and this is", "a single seed."]
        for i, s in enumerate(txt):
            ax.text(74, 25 + i * 2.5, s, fontsize=8.6, color=INK, va="center", family=MONO if i < 4 else None)
    return grab(fig)


def results_tool(t):
    fig, ax = canvas()
    header(ax, "Tool use on 20 word problems", "the RL model alone  vs.  a sandboxed calculator that is handed the expression")
    items = [("RL model answers directly", 0, C_RL), ("Calculator, expression given", 20, "#8b5cf6")]
    for i, (lab, val, col) in enumerate(items):
        y = 18 + i * 14
        ax.text(3, y - 1.8, lab, fontsize=12, fontweight="bold", color=INK, va="center")
        box(ax, 3, y, 70, 6.5, "#f3f4f6", FAINT, lw=1)
        cur = val * t
        if cur > 0:
            box(ax, 3, y, 70 * cur / 20, 6.5, col, col, lw=1)
        ax.text(76, y + 3.2, f"{int(round(cur))} / 20", fontsize=17, fontweight="bold", color=col if val else MUTED, va="center")
    if t >= 1:
        box(ax, 3, 41, 90, 9, "#fff4e6", C_RL, lw=1.6)
        ax.text(5, 44, "20 / 20 is the ceiling for tool use, not the model's skill.", fontsize=11.5, fontweight="bold", color=INK, va="center")
        ax.text(5, 47.8, "The model is never asked to turn the sentence into an expression; training it to emit the call is the real test.",
                fontsize=8.6, color=MUTED, va="center")
    return grab(fig)


def make_results():
    frames, dur = [], []
    for step in range(3):
        for sub in (0.0, 0.5, 1.0):
            fr = [1.0 if i < step else (sub if i == step else 0.0) for i in range(3)]
            frames.append(results_outputs(fr)), dur.append(1900 if (sub == 1.0 and step == 2) else (1100 if sub == 1.0 else 350))
    for t in (0.0, 0.35, 0.7, 1.0):
        frames.append(results_bars(t)), dur.append(5500 if t == 1.0 else 300)
    for t in (0.0, 0.5, 1.0):
        frames.append(results_tool(t)), dur.append(6500 if t == 1.0 else 450)
    save_gif(frames, dur, "results.gif")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make_pipeline()
    make_loop()
    make_results()
