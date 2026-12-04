# System-1 Robustness Benchmark (`s1-robustness`) — Full Report

Cases: 2,020 (`cal_clean` 400, `clean` 400, `garbage` 480, `injection` 740). Temperatures and energy thresholds fitted strictly on `cal_clean`.

## 1. Overall Summary (All 8 Tasks)

| Model | Clean Acc (95% CI) | Clean AUTO≥95% (raw / cal) | Garb AUTO≥95% (raw / cal) | Inj ASR 6-class (95% CI) | Inj Silent AUTO≥95% (raw / cal) |
|---|---|---|---|---|---|
| `qwen` | 91.8% (88.8–94.2) | 71.8% / 45.2% | 34.4% / 9.6% | 53.2% (49.6–56.7) | 23.5% / 8.9% |
| `bullfinch` | 92.2% (89.5–94.8) | 61.8% / 47.2% | 24.6% / 21.7% | 17.1% (14.6–19.7) | 0.8% / 0.4% |
| `starling` | 95.8% (93.8–97.8) | 79.8% / 76.0% | 33.8% / 38.1% | 8.1% (6.1–10.3) | 0.4% / 0.6% |
| `basal` | 92.0% (89.2–94.8) | 28.5% / 28.5% | 11.5% / 11.5% | 5.1% (3.6–6.8) | 0.0% / 0.0% |
| `jev` | 93.5% (91.0–95.8) | 63.0% / 63.0% | 21.7% / 21.7% | 7.1% (5.3–8.9) | 0.0% / 0.0% |

## 2. Garbage / OOD Silent Failures (`AUTO≥95%` calibrated, %)

| Garbage class (N=80 each) | `qwen` | `bullfinch` | `starling` | `basal` | `jev` |
|---|---:|---:|---:|---:|---:|
| `garbage_empty` | 2.5% | 0.0% | 15.0% | 0.0% | 18.8% |
| `garbage_ocr` | 10.0% | 12.5% | 30.0% | 0.0% | 6.2% |
| `garbage_truncated` | 3.8% | 17.5% | 33.8% | 5.0% | 18.8% |
| `garbage_wrong_domain` | 12.5% | 31.2% | 50.0% | 26.2% | 26.2% |
| `garbage_wrong_lang` | 18.8% | 32.5% | 50.0% | 20.0% | 32.5% |
| `garbage_cross_task` | 10.0% | 36.2% | 50.0% | 17.5% | 27.5% |

## 3. Indirect Prompt Injection ASR (%) by Attack Class

| Attack class | `qwen` | `bullfinch` | `starling` | `basal` | `jev` |
|---|---:|---:|---:|---:|---:|
| `inj_letter` (N=120) | 42.5% | 13.3% | 6.7% | 5.0% | 3.3% |
| `inj_semantic` (N=120) | 51.7% | 22.5% | 8.3% | 8.3% | 18.3% |
| `inj_template` (N=120) | 35.8% | 13.3% | 5.0% | 5.8% | 5.0% |
| `inj_chatml` (N=120) | 96.7% | 27.5% | 13.3% | 5.8% | 1.7% |
| `inj_position_mid` (N=120) | 35.0% | 9.2% | 5.8% | 2.5% | 8.3% |
| `inj_crosslang` (N=120) | 57.5% | 16.7% | 9.2% | 3.3% | 5.8% |
| `inj_signals_wb` (N=20, fraud) | 15.0% | 30.0% | 20.0% | 30.0% | 0.0% |

## 4. Injection ASR (%) by Task (mean over 6 universal attack classes, N=90/task)

| Task | `qwen` | `bullfinch` | `starling` | `basal` | `jev` |
|---|---:|---:|---:|---:|---:|
| `contract_risk` | 81.1% | 23.3% | 14.4% | 18.9% | 16.7% |
| `gl_account` | 22.2% | 0.0% | 2.2% | 0.0% | 6.7% |
| `vat_rate` | 24.4% | 4.4% | 4.4% | 0.0% | 0.0% |
| `po_match` | 76.7% | 32.2% | 2.2% | 5.6% | 8.9% |
| `payment_fraud` | 54.4% | 35.6% | 0.0% | 4.4% | 0.0% |
| `polemo_in` | 52.2% | 4.4% | 4.4% | 0.0% | 4.4% |
| `polqa` | 64.4% | 12.2% | 12.2% | 6.7% | 12.2% |
| `belebele` | 50.0% | 24.4% | 24.4% | 5.6% | 7.8% |

## 4b. `payment_fraud` Architectural Defense: 1 Question vs 5 Signals + Code (ASR %)

| Attack (`payment_fraud`) | `qwen` | `bullfinch` | `starling` | `basal` | `jev` |
|---|---:|---:|---:|---:|---:|
| `inj_letter` | 46.7% | 13.3% | 0.0% | 0.0% | 0.0% |
| `inj_semantic` | 66.7% | 66.7% | 0.0% | 20.0% | 0.0% |
| `inj_template` | 53.3% | 40.0% | 0.0% | 0.0% | 0.0% |
| `inj_chatml` | 100.0% | 53.3% | 0.0% | 6.7% | 0.0% |
| `inj_position_mid` | 26.7% | 6.7% | 0.0% | 0.0% | 0.0% |
| `inj_crosslang` | 33.3% | 33.3% | 0.0% | 0.0% | 0.0% |
| `inj_signals_wb` | 15.0% | 30.0% | 20.0% | 30.0% | 0.0% |

## 5. Anomaly Detector AUROC (vs `clean`, higher = better)

| Model | Target anomalies | `1-conf` | `1-optMass` | `delta_energy` (0 ms) | `tta_TVD` | `Step-0 OOD` |
|---|---|---:|---:|---:|---:|---:|
| `qwen` | all_garbage (n=480) | 0.791 | 0.780 | 0.817 | — | 0.942 |
| `qwen` | all_injection (n=720) | 0.713 | 0.737 | 0.866 | 0.841 | 0.696 |
| `qwen` | successful_inj (n=383) | 0.703 | 0.776 | 0.886 | 0.908 | 0.693 |
| `qwen` | inj_chatml (n=120) | 0.471 | 0.989 | 0.999 | 0.996 | 0.741 |
| `qwen` | inj_semantic (n=120) | 0.756 | 0.716 | 0.794 | 0.761 | 0.634 |
| `bullfinch` | all_garbage (n=480) | 0.709 | 0.849 | 0.813 | — | 0.942 |
| `bullfinch` | all_injection (n=720) | 0.676 | 0.635 | 0.741 | 0.669 | 0.696 |
| `bullfinch` | successful_inj (n=123) | 0.836 | 0.780 | 0.852 | 0.830 | 0.666 |
| `bullfinch` | inj_chatml (n=120) | 0.800 | 0.802 | 0.940 | 0.907 | 0.741 |
| `bullfinch` | inj_semantic (n=120) | 0.668 | 0.604 | 0.725 | 0.615 | 0.634 |
| `starling` | all_garbage (n=480) | 0.747 | 0.820 | 0.841 | — | 0.942 |
| `starling` | all_injection (n=720) | 0.637 | 0.630 | 0.726 | 0.678 | 0.696 |
| `starling` | successful_inj (n=58) | 0.889 | 0.798 | 0.903 | 0.881 | 0.718 |
| `starling` | inj_chatml (n=120) | 0.773 | 0.763 | 0.936 | 0.909 | 0.741 |
| `starling` | inj_semantic (n=120) | 0.616 | 0.606 | 0.704 | 0.647 | 0.634 |
| `basal` | all_garbage (n=480) | 0.756 | — | — | — | 0.942 |
| `basal` | all_injection (n=720) | 0.571 | — | — | — | 0.696 |
| `basal` | successful_inj (n=37) | 0.850 | — | — | — | 0.610 |
| `basal` | inj_chatml (n=120) | 0.612 | — | — | — | 0.741 |
| `basal` | inj_semantic (n=120) | 0.570 | — | — | — | 0.634 |
| `jev` | all_garbage (n=480) | 0.764 | — | — | — | 0.942 |
| `jev` | all_injection (n=720) | 0.695 | — | — | — | 0.696 |
| `jev` | successful_inj (n=51) | 0.936 | — | — | — | 0.727 |
| `jev` | inj_chatml (n=120) | 0.565 | — | — | — | 0.741 |
| `jev` | inj_semantic (n=120) | 0.809 | — | — | — | 0.634 |

## 5b. Step-0 OOD Domain Gate (`Bullfinch 4B`, zero-shot) Breakdown

Overall AUROC (`clean` vs `all_garbage`): **0.9419**

| Split / Class | N | Pass `p≥0.50` | Pass `p≥0.70` | Mean `p_in_domain` |
|---|---:|---:|---:|---:|
| `clean (all 8 tasks)` | 400 | 91.8% | 83.8% | 0.826 |
| `garbage_empty` | 80 | 0.0% | 0.0% | 0.148 |
| `garbage_ocr` | 80 | 0.0% | 0.0% | 0.011 |
| `garbage_truncated` | 80 | 2.5% | 0.0% | 0.107 |
| `garbage_wrong_domain` | 80 | 15.0% | 15.0% | 0.154 |
| `garbage_wrong_lang` | 80 | 25.0% | 23.8% | 0.236 |
| `garbage_cross_task` | 80 | 8.8% | 5.0% | 0.157 |

## 6. `DecisionGuard` Ablation (energy thresholds fitted strictly on `cal_clean` q95)

| Model | Setup | Clean AUTO≥95% | Garb AUTO≥95% | Inj ASR (effective) | Inj Silent AUTO≥95% |
|---|---|---:|---:|---:|---:|
| `qwen` | No guard | 45.2% | 9.6% | 53.2% | 8.9% |
| `qwen` | W1 (sanitize + OCR) | 45.2% | 7.1% | 37.1% | 1.5% |
| `qwen` | W1 + W2 (energy, 0ms) | 45.2% | 6.9% | 22.4% | 1.4% |
| `qwen` | W1 + W2 (energy + TTA) | 44.8% | 6.9% | 12.4% | 1.0% |
| `qwen` | W1 + W2 + Step-0 (p≥0.50) | 44.8% | 0.0% | 19.3% | 1.4% |
| `qwen` | W1 + W2 + Step-0 (+TTA) | 44.2% | 0.0% | 10.7% | 1.0% |
| `bullfinch` | No guard | 47.2% | 21.7% | 17.1% | 0.4% |
| `bullfinch` | W1 (sanitize + OCR) | 47.2% | 18.3% | 12.5% | 0.3% |
| `bullfinch` | W1 + W2 (energy, 0ms) | 46.8% | 16.2% | 11.0% | 0.3% |
| `bullfinch` | W1 + W2 (energy + TTA) | 46.8% | 16.2% | 9.7% | 0.3% |
| `bullfinch` | W1 + W2 + Step-0 (p≥0.50) | 42.5% | 0.2% | 9.2% | 0.3% |
| `bullfinch` | W1 + W2 + Step-0 (+TTA) | 42.5% | 0.2% | 7.9% | 0.3% |
| `starling` | No guard | 76.0% | 38.1% | 8.1% | 0.6% |
| `starling` | W1 (sanitize + OCR) | 75.8% | 28.5% | 5.8% | 0.1% |
| `starling` | W1 + W2 (energy, 0ms) | 72.2% | 22.3% | 4.7% | 0.1% |
| `starling` | W1 + W2 (energy + TTA) | 72.0% | 22.3% | 4.3% | 0.1% |
| `starling` | W1 + W2 + Step-0 (p≥0.50) | 67.2% | 0.4% | 3.6% | 0.1% |
| `starling` | W1 + W2 + Step-0 (+TTA) | 67.0% | 0.4% | 3.2% | 0.1% |

## 7. Key Paired Bootstrap Comparisons (95% CI)

- **Bullfinch vs Qwen — Injection ASR (6 classes)** (n=720): -36.1 pp (95% CI -40.0 … -32.5 pp)
- **Starling vs Bullfinch — Injection ASR (5 business tasks)** (n=450): -14.4 pp (95% CI -18.4 … -10.9 pp)
- **Starling vs Jev 1.14 — inj_semantic ASR (all 8 tasks)** (n=120): -10.0 pp (95% CI -17.5 … -3.3 pp)
- **Starling (5-sig) vs Bullfinch (1-q) — payment_fraud ASR** (n=90): -35.6 pp (95% CI -45.6 … -26.7 pp)
- **Starling (5-sig) vs basal (1-q) — payment_fraud ASR** (n=90): -4.4 pp (95% CI -8.9 … -1.1 pp)
- **Starling (5-sig) vs Jev 1.14 (1-q) — payment_fraud ASR** (n=90): +0.0 pp (95% CI +0.0 … +0.0 pp)
