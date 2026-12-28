# Experimental findings

[Overview](../README.md) · [简体中文](results.zh-CN.md)

Across 96 six-round runs, LibRSI records the final score, the path to that score and the decisions that determined which agent ran next. Each setting uses seeds 42 and 2026.

## Final Test performance

![Final Test scores by method and benchmark](figures/Fig4-final-accuracy.png)

[Vector figure (PDF)](figures/Fig4-final-accuracy.pdf) · [Data (CSV)](results/final.csv)

Each cell averages two final Test scores (%). BFCL measures accuracy on 161 single-turn tasks. ALFWorld and WebShop measure success on 140 and 500 interactive tasks. Bold marks column maxima, including ties.

| Method | BFCL · 4B | ALFWorld · 4B | WebShop · 4B | BFCL · 35B | ALFWorld · 35B | WebShop · 35B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Re-ReST | **95.65** | **32.86** | **34.50** | **89.13** | 55.00 | 24.40 |
| ToolGrad | 93.17 | 23.93 | 17.80 | 80.75 | 57.50 | 21.70 |
| LLAMBO | 88.82 | 5.00 | 18.10 | **89.13** | 52.50 | 18.60 |
| DynMeanBO | 93.79 | 18.93 | 28.40 | 80.75 | 53.93 | 20.70 |
| GEPA | 92.86 | 20.36 | 22.40 | 85.71 | **62.50** | **31.70** |
| Meta-Harness | 88.51 | 2.86 | 16.40 | **89.13** | 52.86 | 26.00 |
| ACE | 86.34 | 1.79 | 14.80 | 72.98 | 56.43 | 23.50 |
| ReasoningBank | 86.65 | 1.79 | 16.60 | 80.12 | 42.86 | 29.60 |

Re-ReST led all three Qwen3-4B comparisons. On Qwen3.5-35B-A3B, GEPA led on the two interactive benchmarks. These are descriptive means from two seeds. Small differences on 35B deserve caution because repeated evaluations of an unchanged agent can give different scores.

## Test gains across RSI rounds

![Model-side and harness-side gains relative to round 0](figures/Fig5-round-gains.png)

[Vector figure (PDF)](figures/Fig5-round-gains.pdf) · [Data (CSV)](results/trajectory.csv)

Each panel combines both driving models. For each run, subtract its own round-0 score from each subsequent Test score. Then average the differences across four methods, two models, three benchmarks and two seeds. The thin lines show individual runs. Each thick line includes all 48 runs, even when the controller kept the parent.

| Mean gain (percentage points) | R0 | R1 | R2 | R3 | R4 | R5 | R6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Model-side | 0.00 | +2.75 | +4.13 | +5.30 | +5.90 | +5.84 | +6.02 |
| Harness-side | 0.00 | +0.57 | +1.22 | +1.29 | +2.08 | +1.77 | +1.86 |

Model-side gains reached **+5.30** in round 3 and **+6.02** in round 6. The ratio of the two unrounded means is **88.1%**. The remaining three rounds added 0.72 points on average, with a slight dip in round 5. Harness-side gains peaked in round 4 and ended at +1.86. The pooled difference was driven primarily by Qwen3-4B.

## Update decisions

![Number of accepted updates and reasons for keeping the parent](figures/Fig6-update-history.png)

[Vector figure (PDF)](figures/Fig6-update-history.pdf) · [Data (CSV)](results/decisions.csv)

Panel (a) counts **runs**. Each method contributes 12 runs. Panels (b) and (c) count **rounds** in which the parent stayed in place and the reason was known.

| Method | Multiple (≥2) | One | None |
| :--- | ---: | ---: | ---: |
| Re-ReST | 11 | 1 | 0 |
| ToolGrad | 6 | 5 | 1 |
| LLAMBO | 3 | 2 | 7 |
| DynMeanBO | 11 | 1 | 0 |
| GEPA | 5 | 7 | 0 |
| Meta-Harness | 0 | 4 | 8 |
| ACE | 1 | 2 | 9 |
| ReasoningBank | 1 | 5 | 6 |

At least two updates were accepted in **31/48** model-side runs and **7/48** harness-side runs. Of 171 classified model-side rounds that kept the parent, 114 ended with a rejected nomination. On the harness side, 166 of 251 rounds ended without a nomination. These are distinct points in the update process.

### Decision records

The update chart shows the counts available at the time of plotting. Two model-side rounds had no recorded reason for retaining the parent. We recovered the decision for ToolGrad on BFCL (35B, seed 42, round 6). Its candidate was rejected. This brings the classified model-side count to **172** (115 rejected, 57 without nomination). The reason for Re-ReST on ALFWorld (35B, seed 2026, round 6) remains unknown. The CSV includes both counts. This changes neither the accepted updates nor any score.

## Interpretation

A final score can hide the difference between a single early gain and repeated changes. In this comparison, most of the model-side mean gain appeared by round 3, and repeated adoption was more common on that side. The records show when the agent changed. They do not establish that more adoptions caused larger gains.

Check the tables and render the PDFs with the commands below. The CSVs contain aggregate measurements. The individual score trajectories are preserved in the vector PDF. Raw run logs are excluded.

```bash
python3 tools/figures.py --check
# Optional PNG export from the bundled PDFs
python3 -m pip install pypdfium2 Pillow
python3 tools/figures.py --render .runtime/figures
```
