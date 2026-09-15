# Scripts

## Reproduce the `results/` comparisons

Both scripts inject the RAW `filename` / `RAW_DATA` into each project's
`configs.yml` and `isp_pipeline.py`, run `isp_pipeline.py`, parse the elapsed
time, then composite the comparison. **Adjust the two project root paths at the
top of each script** (`ROOT_E` = original project, `ROOT_D` = optimized project
with the patches + CCM config applied) before running.

| Script | Produces |
|---|---|
| `make_ab_render3a.py` | `results/ab_compare/*` — A/B comparison for the 6 built-in scenes (ColorChecker, Indoor1, Outdoor1–4) |
| `make_cse_cross_test.py` | `results/ccm_x_cse_ablation/*` — 2×2 ablation: CCM (original/optimized) × CSE saturation (1.5/1.0), each panel tagged with its render time; the CCM correctness claim is backed by the quantitative tables in the root README, not by numbers burned into the figure |

## Render configuration (unified)

Every rendered artifact in this repository — `results/`, and the quantitative
tables in the root README — uses **one** configuration, so the figures and the
numbers describe the same pipeline:

```
full module set                (no module disabled)
platform.render_3a: true       (AWB measured gains + AE loop active)
auto_white_balance.algorithm: norm_2
```

`render_3a: true` matters: `run_pipeline()` on its own never calls
`load_3a_statistics()`, so AWB's computed gains are silently discarded and WB
falls back to the static `r_gain`/`b_gain` in the config. Only `execute()` runs
the 3A path that writes the measured gains back.

**Why `norm_2` and not the product default `pca`:** on a ColorChecker, `pca`
mis-estimates the white point — it returns gains `b=3.2366` and renders the
neutral patches as `[140 142 158]` (a visible blue cast), while `norm_2` returns
`b=2.8098` and renders them as `[142 142 143]` (correctly neutral). The CCM is
calibrated for a correctly-neutral white point, so evaluating CCM color accuracy
through a white point skewed by the card's own saturated patches is not a fair
test — measured, the `pca` pairing costs ΔE2000 3.3 → 6.8 on the final matrix.
The AWB limitation is real but belongs to the AWB subsystem, not to the CCM; it
is reported separately rather than allowed to contaminate the color-accuracy
numbers. `pca` remains the shipped default in the pipeline.

## Method / verification scripts

| Script | Purpose |
|---|---|
| `color_metrics.py` | Color-difference metrics, **pure NumPy, zero new dependencies**: `delta_e_rgb` (the historical sRGB 0-255 Euclidean distance — the differentiable end-to-end loss, *not* a ΔE), `delta_e_76` and `delta_e_2000` (real CIELAB color difference: sRGB→linear→XYZ(D65)→Lab). Imported by `joint_ccm_calibrate.py`. |
| `joint_ccm_calibrate.py` | Fit one camera-level 3×3 CCM on 3 ColorChecker RAWs (linear domain) + leave-one-out cross-validation |
| `optimize_ccm_end2end.py` | End-to-end CCM optimization: forward surrogate of `CCM→gamma→CSE→CSC→RGBC`, fitted against X-Rite sRGB; `--gain/--weight/--target_sat` sweepable |
| `verify_patch_end2end.py` | Run the patched vs original pipeline on the same RAW and assert byte-identical output (`bit-identical: True`, max diff = 0) |
