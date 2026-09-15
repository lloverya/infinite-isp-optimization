# Results — rendered comparisons

Rendered comparisons (JPEG, full resolution ~5192 px wide), produced by running
each pipeline independently on the same RAW (2592×1536, 12-bit RGGB). Panels are
kept 1:1 with small labels (the original render style).

| Folder | Contents | What to look for |
|---|---|---|
| `ab_compare/` | `ColorChecker/Indoor1/Outdoor1-4` — original-vs-optimized side-by-side | Top-center PSNR; the optimized output has correct colors (no magenta reds, no clipped pure-color regions) |
| `ccm_x_cse_ablation/` | 2×2 ablation matrices: CCM (original/optimized) × CSE saturation (1.5/1.0) | See the ΔE_RGB table below — on the well-lit ColorChecker the optimized CCM wins at every saturation, but the saturation setting dominates. On Indoor1 the card is dimly lit so ΔE_RGB is lighting-dominated (all four panels ≈100) and carries no signal |

## A/B configuration

`AWB = norm_2`, `render_3a = true` (the default 3A loop), full module set,
built-in test images. See `scripts/README.md` → "Render configuration" for why
`norm_2` rather than the product default `pca`.
Badges: left panel `Original ISP <time> s`, right panel `Optimized ISP <time> s`,
center PSNR = optimized vs original output.

## Numbers behind the figures

A/B PSNR (optimized vs original) is finite by construction — direction B
deliberately changes color:

| Scene | ColorChecker | Indoor1 | Outdoor1 | Outdoor2 | Outdoor3 | Outdoor4 |
|---|---|---|---|---|---|---|
| PSNR (dB) | 18.05 | 15.30 | 17.40 | 18.96 | 16.66 | 19.00 |

CCM × CSE ablation, ΔE_RGB on the ColorChecker (24 patches, same anchor):

| | sat 1.5 | sat 1.0 |
|---|---|---|
| original CCM | 61.1 | 32.9 |
| **optimized CCM** | 56.2 | **15.7** |

Fixing the CCM alone at sat 1.5 buys 8%; fixing the saturation alone (original
CCM) gets to 32.9; doing both reaches 15.7 — the saturation setting dominates,
which is why CCM and `saturation_gain` were calibrated jointly. On Indoor1 all
four panels land near ΔE_RGB 100 (the card is dimly lit there, so the numbers are
lighting-dominated and carry no signal).

Clip metrics measured directly on the pipeline output pixels (clip = share of
pixels with some channel ≤ 1, the direct evidence of CSE oversaturation):

| Scene | Original ISP | Optimized ISP |
|---|---|---|
| ColorChecker | 8.8% | **0.1%** |
| Indoor1 | 24.1% | **0.5%** |
