"""Render the proposed architecture, not a claim of an implemented experiment.

Run with the symile-drfuse Python environment. Output is vector SVG/PDF plus PNG.
Only uses matplotlib; creates no model, cached embeddings, or training artifacts.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 11,
    }
)
fig, ax = plt.subplots(figsize=(20, 14.5))
fig.patch.set_facecolor("white")
ax.set_xlim(0, 200)
ax.set_ylim(0, 145)
ax.axis("off")
fig.subplots_adjust(left=0.015, right=0.985, bottom=0.015, top=0.985)

INK = "#172B40"
MUTED = "#52677B"
EDGE = "#CFD9E3"
CXR = ("#EEE8F7", "#7553A1")
ECG = ("#E1F0F9", "#237DA6")
LAB = ("#E4F2EC", "#348568")
GEN = ("#FFF0DA", "#B77820")
NEUTRAL = ("#EDF2F7", "#516B85")
LOSS = ("#FBE8EC", "#B64C67")


def text(x, y, value, size=11, color=INK, weight="normal", ha="center"):
    return ax.text(
        x,
        y,
        value,
        ha=ha,
        va="center",
        fontsize=size,
        color=color,
        weight=weight,
        linespacing=1.5,
        zorder=5,
    )


def box(x, y, w, h, title, subtitle="", palette=NEUTRAL, size=11):
    fill, border = palette
    ax.add_patch(
        FancyBboxPatch(
            (x, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.1,rounding_size=1.25",
            linewidth=1.25,
            edgecolor=border,
            facecolor=fill,
            zorder=3,
        )
    )
    if subtitle:
        title_y = y + h / 2 - 2.2 if h >= 12 else y + 1.35
        text(x + w / 2, title_y, title, size=size, weight="bold")
        text(x + w / 2, y - 2.1, subtitle, size=size - 1.1, color=MUTED)
    else:
        text(x + w / 2, y, title, size=size)


def arrow(points, color=MUTED, dashed=False, width=1.5):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=color,
            lw=width,
            linestyle=(0, (3, 3)) if dashed else "-",
            zorder=2,
        )
    ax.add_patch(
        FancyArrowPatch(
            points[-2],
            points[-1],
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=width,
            color=color,
            linestyle=(0, (3, 3)) if dashed else "-",
            zorder=2,
            shrinkA=0,
            shrinkB=1,
        )
    )


def panel(bottom, top, letter, title, subtitle):
    ax.add_patch(
        FancyBboxPatch(
            (2, bottom),
            196,
            top - bottom,
            boxstyle="round,pad=0.0,rounding_size=1.7",
            linewidth=1,
            facecolor="#FCFDFE",
            edgecolor=EDGE,
            zorder=0,
        )
    )
    text(6, top - 3.8, letter, size=15, weight="bold", ha="left")
    text(12, top - 3.8, title, size=14, weight="bold", ha="left")
    text(12, top - 7.1, subtitle, size=10.2, color=MUTED, ha="left")


text(
    3,
    141.5,
    "ECG- and lab-conditioned synthesis of CXR representations",
    19,
    weight="bold",
    ha="left",
)
text(
    3,
    137.4,
    "Proposed architecture  |  SYMILE-MIMIC  |  14 CheXpert findings  |  B = batch size",
    11,
    color=MUTED,
    ha="left",
)

# A: generator training. Real CXR is supervision only.
panel(
    83,
    133,
    "a",
    "Stage 1: conditional diffusion training",
    "Paired training admissions; ECGFounder, lab encoder, projections and denoiser are optimized jointly.",
)
box(6, 116, 23, 9, "Real CXR", "JF transform → [B, 3, 512, 512]", CXR, size=10.2)
box(35, 116, 28, 9, "JF DenseNet-121", "Pretrained · frozen", CXR)
box(69, 116, 29, 9, "Pooled CXR target", "Normalize z → x₀  [B, 1024]", CXR, size=10.4)
box(104, 116, 28, 9, "Forward noising", "Sample t and ε ~ N(0, I)", GEN, size=10.7)
box(139, 116, 23, 9, "Noisy target xₜ", "[B, 1024]", GEN, size=10.5)
for left, right in [(29, 35), (63, 69), (98, 104), (132, 139)]:
    arrow([(left, 116), (right, 116)])

box(6, 101, 23, 9, "Real ECG", "Adapter → [B, 12, 5000]", ECG, size=10.3)
box(35, 101, 28, 9, "ECGFounder", "Pretrained · full fine-tuning", ECG, size=10.6)
box(69, 101, 29, 9, "ECG embedding", "[B, 1024]", ECG)
box(6, 88.7, 23, 8.5, "Real labs + mask", "50 values + 50 indicators", LAB, size=10.1)
box(
    35,
    88.7,
    28,
    8.5,
    "Lab MLP encoder",
    "100 → 512 → 256 · from scratch",
    LAB,
    size=10.2,
)
box(69, 88.7, 29, 8.5, "Lab embedding", "[B, 256]", LAB)
for y in [101, 88.7]:
    arrow([(29, y), (35, y)])
    arrow([(63, y), (69, y)])

box(
    106,
    96,
    26,
    17,
    "Condition tokens",
    "Project each → 1024\nAdd modality IDs\nStack → [B, 2, 1024]",
    NEUTRAL,
    size=10.5,
)
arrow([(98, 101), (102, 101), (102, 100), (106, 100)], color=ECG[1])
arrow([(98, 88.7), (102, 88.7), (102, 92), (106, 92)], color=LAB[1])
box(
    143,
    101,
    49,
    15,
    "Conditional noise predictor",
    "xₜ projection + timestep embedding\n3 × cross-attention / transformer blocks (width 1024)\nOutput: ε̂ [B, 1024]",
    GEN,
    size=10.7,
)
arrow([(132, 96), (137, 96), (137, 101), (143, 101)], color=GEN[1])
arrow([(150.5, 111.5), (150.5, 108.5)], color=GEN[1])
arrow(
    [(125, 111.5), (125, 109.8), (181, 109.8), (181, 108.5)], dashed=True, color=GEN[1]
)
text(178, 111, "t", size=9, color=GEN[1])
box(143, 87.5, 49, 7, "Noise loss: ½ L1(ε̂, ε) + ½ MSE(ε̂, ε)", palette=LOSS, size=10.4)
arrow([(167.5, 93.5), (167.5, 91)], color=LOSS[1])
arrow(
    [(118, 111.5), (118, 108), (135, 108), (135, 87.5), (143, 87.5)],
    dashed=True,
    color=LOSS[1],
)
text(137, 89.9, "ε", size=9, color=LOSS[1])

# B: prediction training with real embeddings, no diffusion in the training graph.
panel(
    46,
    80,
    "b",
    "Stage 2: train the finding predictor with real modality embeddings",
    "Freeze the Stage 1 ECG/lab encoders and the JF encoder; train only the fusion MLP. Diffusion is not called.",
)
box(7, 62, 30, 10, "Real ECG features", "[B, 1024] · frozen encoder", ECG, size=10.5)
box(47, 62, 30, 10, "Real lab features", "[B, 256] · frozen encoder", LAB, size=10.5)
box(87, 62, 32, 10, "Real CXR features", "[B, 1024] · frozen JF", CXR, size=10.5)
box(
    134,
    62,
    31,
    13,
    "Fusion classifier",
    "Concat [B, 2304]\nMLP 2304 → 256 → 14",
    NEUTRAL,
    size=10.5,
)
box(174, 62, 19, 10, "14 findings", "Sigmoid [B, 14]", LOSS, size=10.3)
for x in [22, 62, 103]:
    arrow([(x, 57), (x, 52), (127, 52), (127, 62), (134, 62)], width=1.15)
arrow([(165, 62), (174, 62)])
text(
    99,
    48.8,
    "Masked BCE with logits: include 0/1 labels; exclude −1/NaN labels",
    10.3,
    color=MUTED,
)

# C: actual proposed deployment graph. No CXR route is present.
panel(
    3,
    43,
    "c",
    "Proposed-method inference: real ECG + labs only",
    "Load the trained encoders, generator and classifier; all weights are fixed. The JF encoder is absent.",
)
box(7, 25, 27, 10, "ECG + labs", "Real measurements", NEUTRAL)
box(43, 25, 30, 10, "ECG / lab encoders", "[B, 1024] and [B, 256]", NEUTRAL, size=10.3)
box(82, 25, 26, 10, "Condition tokens", "[B, 2, 1024]", NEUTRAL, size=10.4)
box(
    117,
    25,
    34,
    12,
    "Reverse diffusion",
    "Gaussian noise → CXR vector\nConditioned on ECG + labs",
    GEN,
    size=10.4,
)
box(160, 25, 33, 10, "Synthesized CXR", "Denormalize → [B, 1024]", GEN, size=10.6)
for left, right in [(34, 43), (73, 82), (108, 117), (151, 160)]:
    arrow([(left, 25), (right, 25)])
box(
    117,
    10.8,
    34,
    9,
    "Same fusion classifier",
    "Trained on real features",
    NEUTRAL,
    size=10.5,
)
box(160, 10.8, 33, 9, "14 finding probabilities", "[B, 14]", LOSS, size=10.5)
arrow([(58, 20), (58, 10.8), (117, 10.8)])
text(87, 13.3, "Retain ECG + lab features", 9.7, color=MUTED)
arrow([(176.5, 20), (176.5, 17.4), (134, 17.4), (134, 15.3)], color=GEN[1])
arrow([(151, 10.8), (160, 10.8)])
text(
    7,
    6.2,
    "No real CXR image or embedding",
    10.2,
    weight="bold",
    ha="left",
    color=CXR[1],
)

for extension in ("svg", "pdf", "png"):
    path = OUT / f"pathgen_ecg_labs_cxr_architecture.{extension}"
    fig.savefig(
        path,
        dpi=320 if extension == "png" else 150,
        facecolor="white",
        metadata={"Creator": "Research architecture diagram"},
    )
    print(path)
plt.close(fig)
