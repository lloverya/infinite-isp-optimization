# Infinite-ISP Optimizations

Performance and color-accuracy optimizations on top of the open-source
[Infinite-ISP](https://github.com/10x-Engineers/Infinite-ISP)
reference ISP pipeline (Python), Apache-2.0. Two independent directions:

| # | Direction | What changed | Result |
|---|---|---|---|
| **A** | Denoise **speed** | 2 module files rewritten (redundant computation removed) | **2.2×** end-to-end, **bit-identical** output; up to **4.7×** visually lossless |
| **B** | **Camera-level** color accuracy (CCM) | Configuration only — no module code touched | 3-chart mean ΔE2000 **10.6 → 3.3** (−68%); real-scene clipping **2.7–24.1% → 0.3–1.0%** |

The two directions are independent: **A is lossless** (bit-identical, verifiable),
**B deliberately changes color** (this is why A/B PSNR is finite rather than ∞).

> ### ✅ Merged upstream
>
> Both directions were **reviewed and merged into 10xEngineers' official
> Infinite-ISP `main`** on 2026-11-19:
>
> | PR | Upstream merge commit |
> |---|---|
> | [#62](https://github.com/10x-Engineers/Infinite-ISP/pull/62) Denoise acceleration (2.2×, bit-identical) | [`c453a47`](https://github.com/10x-Engineers/Infinite-ISP/commit/c453a47cbc20ddf05689ec0773945c1ab7729445) |
> | [#63](https://github.com/10x-Engineers/Infinite-ISP/pull/63) Camera-level CCM calibration (ΔE2000 10.6 → 3.3) | [`2780412`](https://github.com/10x-Engineers/Infinite-ISP/commit/2780412f182c482316470ac762f1787f416fe57b) |
>
> The denoise acceleration and the new CCM matrix are now part of the upstream
> project; this repository retains the full derivation, verification scripts and
> rendered comparisons behind them.

> This repository is a **derivative work**. See [ORIGINAL.md](ORIGINAL.md) for the
> exact baseline, the list of modified files, and the attribution/licensing notes.
> Upstream copyright: `Infinite-ISP, Copyright 2024, 10xEngineers` (see [NOTICE](NOTICE)).

> **Disclaimer / 声明** — This project is the author's learning work on ISP
> (image signal processing). If there are any errors, or any infringement of
> existing work, it is unintentional — please point them out and it will be
> corrected. 本项目为作者为学习ISP（图像信号处理）的产物，如有错误或侵权，敬请指正！

## Acknowledgments

The optimizations in this repository were developed with the assistance of
**Claude (Anthropic)** — the profiling, the bit-identical denoise rewrite, the
joint CCM calibration, and the end-to-end verification were carried out
interactively with [Claude Code](https://claude.com/claude-code).

---

## A. Denoise acceleration — 2.2× with bit-identical output

### Problem

Profiling a 2592×1536 RGGB RAW shows the two denoise modules dominate:

| Module | Time | Share | Algorithm |
|---|---|---|---|
| **NR2D** (2D denoise) | 11.8 s | 60.6% | NLM |
| **BNR** (Bayer denoise) | 5.8 s | 29.7% | Joint bilateral filter |
| Demosaic + rest | ~1.9 s | ~10% | AHD + … |

They contain pure redundancy:

* `non_local_means.py`: the mean filter over each patch was 25 nested
  full-image `int32` accumulations per search-window offset (≈ 81×25 = 2025
  full-image scans per frame).
* `joint_bf.py`: `np.exp(...)` of the range term was computed **twice per offset**
  with the identical value.

### Fix (modified files in `patches/`)

| File | Change | Module speed-up |
|---|---|---|
| `modules/noise_reduction_2d/non_local_means.py` | 25-loop mean filter → one `cv2.boxFilter(normalize=False, borderType=BORDER_REFLECT_101)` + `S//25` | 3.05× |
| `modules/bayer_noise_reduction/joint_bf.py` | compute `np.exp()` once, reuse `s_kern*w` in both the normalizer and the weighted sum | 1.6× |

**Why bit-identical:** both edits remove redundant computation without changing
any arithmetic semantics — `boxFilter(normalize=False)` returns the exact integer
window sum (window sum ≤ 1.6e6 ≪ 2^53, exactly representable in float64), and
`S//25 == trunc(S/25.0)` for non-negative integers. Verified end-to-end:
`scripts/verify_patch_end2end.py` reports **`bit-identical: True`** (max diff = 0
over the full 1536×2592×3 output).

> Trap recorded: cv2 `BORDER_REFLECT_101` == `np.pad 'reflect'`, while
> `BORDER_REFLECT` is `'symmetric'`. The wrong border gives max diff 8141.

### Results (whole pipeline, same 3 RAW images)

| Config | Pipeline time | Speed-up | Quality vs original |
|---|---|---|---|
| Original | ≈ 19.5 s | 1.0× | baseline |
| **Patch (w9/f9)** | ≈ 8.9 s | **2.2×** | **bit-identical (PSNR = ∞)** |
| **Aggressive (w5/f5)** | ≈ 4.1 s | **4.7×** | PSNR 49.5 dB, max diff 7/255 |

PSNR ≥ 49 dB ⇔ pixel RMS < 0.9/255, below the visible threshold.

---

## B. Camera-level CCM color calibration — ΔE2000 10.6 → 3.3

### Problem

The out-of-box CCM is not calibrated for this sensor: rendering a ColorChecker
RAW gives **ΔE2000 ≈ 11.0** (ΔE_RGB ≈ 61) and visibly wrong saturated colors
(red `[200,27,0]` renders far too saturated, and the neutral white patch comes
out `[190,202,178]` — dark and green). The root cause is structural:

> The pipeline applies CSE (color saturation enhancement) **after gamma**, scaling
> YUV chroma by `saturation_gain: 1.5`. The CCM chroma gain + a second ×1.5
> saturation multiply stack and push high-saturation patches out of the sRGB
> gamut — so a new CCM alone cannot fix it; **CCM and saturation_gain must be
> calibrated together**.

Real scenes confirm it is a global effect, not a test-card artifact: 2.7–24.1% of
pixels are clipped to a pure color on all 5 built-in scenes (worst: 24.1% on a
warm-lit indoor scene).

### Method

1. **Joint linear-domain calibration** (`scripts/joint_ccm_calibrate.py`) — fit
   one camera-level 3×3 CCM on 72 non-saturated patches of 3 ColorChecker RAWs
   (different ISO/lighting), with leave-one-out cross-validation (2 fit /
   1 predict): each fold drops ΔE2000 13.5–15.0 → 3.9–4.0, so it generalizes, not overfits.
2. **Key insight — the linear-domain fit misses the pipeline's nonlinearity.**
   The real chain is
   `CCM → gamma LUT (4096, non-sRGB) → CSC (BT.601, CSE ×1.5) → RGBC → 8bit`.
3. **End-to-end optimization** (`scripts/optimize_ccm_end2end.py`) — build a
   forward surrogate of that whole chain (validation error ≈ 3/255), then fit
   the 3×3 CCM against the **actual rendered output vs X-Rite sRGB** with
   `least_squares`. A saturation-gain sweep shows 1.5 is the accuracy
   bottleneck; **sat 1.0 + neutral-patch weighting is optimal**.
4. **Final**: `M_e2e` + `saturation_gain: 1.0` (matrix in
   [`config/ccm_end2end_g100_n3_raw.yml`](config/ccm_end2end_g100_n3_raw.yml)).

### Results

ColorChecker rendered-domain color difference (24 patches, same anchors).
Metrics (`scripts/color_metrics.py`, pure NumPy): **ΔE_RGB** = sRGB 0-255 Euclidean
**distance, *not* a ΔE** — it is the differentiable end-to-end loss; **ΔE76** /
**ΔE2000** = real CIELAB color differences (JND≈2) — the reporting metrics.

| Chart image | Metric | Original | M_joint (linear) | **M_e2e (sat 1.0)** |
|---|---|---|---|---|
| ColorChecker | ΔE_RGB | 61.1 | 36.9 | **15.7** |
| | ΔE76 | 20.4 | 15.3 | **5.3** |
| | **ΔE2000** | 11.0 | 6.5 | **3.3** |
| ISO2500 | ΔE_RGB | 54.1 | 38.1 | **15.5** |
| | ΔE76 | 19.7 | 15.5 | **5.3** |
| | **ΔE2000** | 10.0 | 7.2 | **3.3** |
| 100DPs | ΔE_RGB | 60.0 | 37.7 | **16.0** |
| | ΔE76 | 20.2 | 15.5 | **5.4** |
| | **ΔE2000** | 10.8 | 6.7 | **3.4** |

**3-chart mean: ΔE2000 10.6 → 3.3 (−68%), ΔE76 20.1 → 5.3 (−73%), ΔE_RGB 58.4 → 15.7 (−73%).**

Saturated patches all fixed (rendered → X-Rite): red `[200,27,0]` → `[192,46,79]`
(target `[175,54,60]`); moderate red `[208,61,1]` → `[206,85,111]`; cyan
`[0,117,196]` → `[30,133,173]`; blue `[5,45,191]` → `[41,63,154]`. The neutral
gray ramp goes ΔE2000 8.5–15.4 → **0.7–3.4** (the white patch alone renders
`[190,202,178]` before, `[228,227,226]` after). Worst remaining patch is #15 red
(ΔE2000 6.6–7.1) — the classic weak spot of a 3×3 matrix: reaching a gamut corner
needs more chroma gain than the neutral axis tolerates.

Real-scene generalization (5 built-in scenes, % pixels clipped to pure color):

| Scene | Original | M_joint | **M_e2e (sat 1.0)** |
|---|---|---|---|
| Indoor1 | 24.1% | 1.1% | **0.5%** |
| Outdoor1 | 3.0% | 0.5% | **0.3%** |
| Outdoor2 | 2.7% | 0.9% | **0.3%** |
| Outdoor3 | 5.4% | 1.5% | **1.0%** |
| Outdoor4 | 4.3% | 1.6% | **1.0%** |

Why M_e2e: on **scene clipping** both calibrated matrices already do the job
(≤1.6% vs ≤1.0%) — M_e2e's advantage is **chart color accuracy**: ΔE2000 3.3–3.4
against M_joint's 6.5–7.2, roughly half the error. M_joint is the simpler,
slightly-less-accurate alternative, not a broken one. M_e2e also models the full
chain (`CCM → gamma LUT → CSC/CSE → RGBC`), which is what lets `saturation_gain`
drop to 1.0 without losing accuracy — measured, sat 1.0 beats the alternative
`ts120` (`sat 1.5` + target saturation ×1.2) by ΔE2000 3.3 vs 4.8, at the cost
of slightly lower scene saturation (0.19–0.26 vs 0.24–0.31).

### Render configuration

Every number and figure above comes from **one** configuration: full module set,
`platform.render_3a: true` (the AWB-measured gains + AE loop are active), and
`auto_white_balance.algorithm: norm_2`. `render_3a: true` matters — `run_pipeline()`
alone never calls `load_3a_statistics()`, so AWB's gains are silently discarded and
WB falls back to the static `r_gain`/`b_gain`; only `execute()` writes them back.

`norm_2` rather than the product default `pca` because `pca` mis-estimates the white
point on a ColorChecker (gains `b=3.2366`, neutrals rendered `[140 142 158]` — a blue
cast) while `norm_2` gives `b=2.8098` and neutrals `[142 142 143]`. Evaluating CCM
accuracy through a white point skewed by the card's own saturated patches is not a
fair test — measured, that pairing costs the final matrix ΔE2000 3.3 → 6.8. The AWB
weakness is real but belongs to AWB, so it is reported separately rather than allowed
to contaminate the color-accuracy numbers; it is listed as a follow-up direction.
Full rationale in [`scripts/README.md`](scripts/README.md) → "Render configuration".

---

## Repository layout

```
├── README.md                this file
├── ORIGINAL.md              baseline & modification declaration
├── LICENSE                  Apache-2.0 (upstream, retained)
├── NOTICE                   upstream attribution (retained)
├── requirements.txt         upstream deps + opencv-python (new)
├── patches/                 ← the only modified upstream files
│   ├── noise_reduction_2d/  non_local_means.py (+ .bak_orig, .patch)
│   └── bayer_noise_reduction/ joint_bf.py (+ .bak_orig, .patch)
├── config/
│   └── ccm_end2end_g100_n3_raw.yml   ← final CCM matrix (M_e2e, sat 1.0)
├── scripts/
│   ├── make_ab_render3a.py           A/B comparison generator (results/ab_compare)
│   ├── make_cse_cross_test.py        CCM × CSE ablation generator (results/ccm_x_cse_ablation)
│   ├── color_metrics.py              ΔE_RGB / ΔE76 / ΔE2000 (pure NumPy, no new deps)
│   ├── joint_ccm_calibrate.py        joint linear-domain CCM fit + LOO cross-validation
│   ├── optimize_ccm_end2end.py       end-to-end CCM optimization (forward surrogate)
│   └── verify_patch_end2end.py       bit-identical proof of the denoise patch
└── results/                 rendered comparisons (full resolution)
    ├── ab_compare/          original-vs-optimized A/B, all 6 built-in scenes
    └── ccm_x_cse_ablation/  CCM × CSE-saturation 2×2 ablation matrices
```

## Reproduce

> **Shortcut:** both changes are already in upstream
> [`10x-Engineers/Infinite-ISP`](https://github.com/10x-Engineers/Infinite-ISP)
> `main` (since 2026-11-19), so cloning upstream latest gives you the optimized
> pipeline directly. The steps below are for reproducing the numbers from this
> repository against the original (pre-merge) baseline.

```bash
# 1) apply the denoise acceleration (bit-identical):
#    patches/noise_reduction_2d/non_local_means.py       -> modules/noise_reduction_2d/
#    patches/bayer_noise_reduction/joint_bf.py           -> modules/bayer_noise_reduction/
pip install -r requirements.txt          # includes opencv-python (new dependency)

# 2) apply the CCM calibration (configuration-only):
#    write color_correction_matrix from config/ccm_end2end_g100_n3_raw.yml
#    into configs.yml, and set saturation_enhancement.saturation_gain: 1.0
#
#    to reproduce the numbers/figures in this repo, also set the render
#    configuration they were measured under:
#      platform.render_3a: true
#      auto_white_balance.algorithm: norm_2
#    (rationale in scripts/README.md -> "Render configuration")

# 3) reproduce the results/ comparisons (adjust the two project paths in each script):
python scripts/make_ab_render3a.py       # runs both pipelines, renders A/B + PSNR
python scripts/make_cse_cross_test.py    # CCM × CSE 2×2 ablation
```

## A/B comparison (original vs optimized)

Produced by running each pipeline independently on the same RAW (left: original
ISP, right: optimized ISP; top-center PSNR of the optimized output vs the
original). The composites are rendered at full resolution (~5192 px wide, 2592×1536
panels kept 1:1) with small labels, the original render style.

PSNR (optimized vs original) is finite by construction — direction B deliberately
changes color: 18.05 / 15.30 / 17.40 / 18.96 / 16.66 / 19.00 dB for
ColorChecker / Indoor1 / Outdoor1–4.

**ColorChecker** — the CCM recalibration fixes the oversaturated/magenta reds:

![ColorChecker A/B](https://cdn.jsdelivr.net/gh/lloverya/infinite-isp-optimization@main/results/ab_compare/ColorChecker.jpg?v=3)

**Indoor1**:

![Indoor1 A/B](https://cdn.jsdelivr.net/gh/lloverya/infinite-isp-optimization@main/results/ab_compare/Indoor1.jpg?v=3)

**CCM × CSE-saturation ablation** — the 2×2 matrix (rows: original / optimized
CCM, columns: saturation 1.5 / 1.0). It shows both changes are needed, and that
the saturation setting dominates. ΔE_RGB on the ColorChecker (24 patches, same
anchor):

| | sat 1.5 | sat 1.0 |
|---|---|---|
| original CCM | 61.1 | 32.9 |
| **optimized CCM** | 56.2 | **15.7** |

Fixing the CCM alone at sat 1.5 buys only 8%; fixing the saturation alone
(original CCM) gets to 32.9; doing both reaches 15.7. The optimized CCM wins at
every saturation, but it is the `saturation_gain` change that unlocks most of it
— which is exactly why the two were calibrated jointly.

![CCM x CSE ablation](https://cdn.jsdelivr.net/gh/lloverya/infinite-isp-optimization@main/results/ccm_x_cse_ablation/ColorChecker.jpg?v=3)
