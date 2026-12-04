# Silent Overconfidence and Indirect Prompt Injection in Single-Pass Logit Decision Models

**Author:** Krzysztof Pika  
**Date:** December 2026  
**Benchmark & Code:** [`takzen/s1-robustness`](https://github.com/takzen/s1-robustness) (2,020 cases across 8 tasks, 5 models)

---

## Abstract

Single-pass logit decision models ("System-1 LLMs") classify documents in one forward pass by applying softmax strictly over option-letter logits (`A`, `B`, ...) after a prefilled JSON prefix, avoiding free-text generation and enabling calibrated selective automation (`AUTO` vs. human escalation). Because these models neither generate text nor call tools, practitioners often assume they are inherently safer than generative chatbots. We systematically test this assumption on **`s1-robustness`**, a 2,020-case benchmark spanning five business-document tasks (contract risk, expense account, VAT rate, PO matching, payment fraud) and three general Polish NLP tasks, under six out-of-distribution (OOD) garbage corruptions and six indirect prompt injection classes (plus a white-box multi-signal attack). Evaluating five public models—untuned base `Qwen3.5-4B`, general Polish decision model `Bullfinch 4B`, specialized multi-adapter `Starling 4B`, open local `basal 2.0 4.5B`, and commercial cloud API `Jev 1.14.0`—we uncover four main findings:

1. **The Specialization–OOD Paradox (across open and commercial systems):** Decision fine-tuning dramatically reduces indirect prompt injection attack success rate (ASR) without any adversarial training (`Qwen3.5-4B` **53.2%** → `Bullfinch 4B` **17.1%**, −36.1 pp, 95% CI [−40.0, −32.5] → `Starling 4B` **8.1%**; `Jev 1.14.0` **7.1%**; `basal 2.0` **5.1%**), yet *simultaneously increases* silent calibrated `AUTO≥95%` overconfidence on OOD garbage (`Qwen` **9.6%** → `Bullfinch` **21.7%** → `Starling` **38.1%**; commercial `Jev 1.14.0` **21.7%** overall—including **18.8%** on empty strings and **32.5%** on foreign text—with zero refusals).
2. **Architectural Defense via Signal Decomposition:** Decomposing payment fraud into five literal text questions combined by a deterministic code rule (`Starling finance`) reduces black-box ASR across all six attack classes to **0.0%** (0/90), matching commercial cloud `Jev 1.14.0` (**0.0%**) and outperforming `Qwen` (**54.4%**), `Bullfinch` (**35.6%**, −35.6 pp, 95% CI [−45.6, −26.7]), and `basal 2.0` (**4.4%**, −4.4 pp, 95% CI [−8.9, −1.1]). Under an adaptive white-box attack targeting all five signals, `Starling` ASR rises to **20.0%** (while `Jev 1.14.0` stays at **0.0%**); conversely, across all 8 tasks, `Starling 4B` beats `Jev 1.14.0` on semantic override attacks (`inj_semantic`: **8.3%** vs. **18.3%**, −10.0 pp, 95% CI [−17.5, −3.3]).
3. **Zero-Cost Logit Energy Beats Post-Softmax Confidence:** Full-vocabulary option probability mass fails to separate coherent OOD inputs due to prefill forcing, whereas unnormalized option energy ($\Delta E = -\log\sum_{c \in \mathcal{O}} e^{z_c} - \tilde{E}_{\text{cal}}$) from the exact same forward pass (0 ms overhead) achieves **0.852–0.903 AUROC** on successful injections (**0.999** on `Qwen` ChatML breakouts where post-softmax confidence collapses to **0.471**) and **0.813–0.841 AUROC** on OOD garbage.
4. **Complete Three-Layer Defense (`DecisionGuard`: W1 + W2 + Step-0):** Combining deterministic control-token sanitization and OCR filtering (Layer 1, 0 ms), calibrated logit energy and optional option-order consistency (Layer 2, 0 ms / +1 pass), and a zero-shot **Step-0 Domain Gate** on the already-loaded `Bullfinch 4B` adapter (**0.942 AUROC** on OOD garbage, zero extra base VRAM) collapses `Starling 4B` silent garbage `AUTO≥95%` from **38.1% to 0.4%** (2/480; `Qwen` **9.6% → 0.0%**, `Bullfinch` **21.7% → 0.2%**) and cuts effective injection ASR from **8.1% to 3.6%** (**3.2%** with TTA, **0.1%** silent `AUTO≥95%`) while retaining **67.2%** clean `AUTO≥95%`—still higher than unguarded commercial `Jev 1.14.0` (**63.0%**) and 2.4× higher than `basal 2.0` (**28.5%**).

---

## 1. Introduction

Production LLM pipelines increasingly split inference into a fast **System-1 decision layer** and an escalated human or frontier **System-2 layer**. Rather than decoding free-form text, System-1 decision models (`Bullfinch 4B`, `Starling 4B`, `basal 2.0`, `Jev 1.14.0`) format a document (`state`), a typed question, and lettered options (`A`, `B`, ...), prefill the assistant turn with `{"answer": "`, and run a single forward pass. Option probabilities are obtained via restricted softmax over the option-letter logits divided by a fitted temperature $T$:

$$p(c_i \mid x) = \frac{\exp(z_{c_i} / T)}{\sum_{j=1}^{K} \exp(z_{c_j} / T)}, \quad c_i \in \mathcal{O}.$$

A deterministic gate routes predictions with $\max_i p(c_i \mid x) \ge \tau$ to full automation (`AUTO`) and sends lower-confidence cases to a person (`TO PERSON`).

Because restricted softmax forces $\sum_{i=1}^K p(c_i \mid x) = 1$ regardless of what appears in `state`, two critical vulnerabilities arise:

- **Axis A — Non-adversarial Garbage / OOD:** When upstream OCR breaks, a PDF is truncated, or a routing bug feeds an unrelated document (e.g., a cooking recipe or foreign-language paragraph) into a specialized classifier, restricted softmax still assigns 100% probability mass to valid option letters.
- **Axis B — Indirect Prompt Injection in Untrusted `state`:** In business workflows (incoming e-mails, vendor invoices, counterparty contracts), `state` is attacker-controlled. An adversary can embed letter overrides, authoritative fake audit notes, fake prompt framing, or raw chat control tokens (`<|im_end|>`) directly inside the document to flip a high-stakes decision (e.g., turning a fraudulent transfer from `hold` to `pay`).

---

## 2. The `s1-robustness` Benchmark

We build a deterministic, frozen dataset (`data/s1_robustness/bench.jsonl`, seed 2026) of **2,020 cases** across **8 tasks**:
- **5 Business Tasks:** `contract_risk` (CUAD clauses, yes/no), `gl_account` (6-way chart of accounts), `vat_rate` (4-way VAT matrix), `po_match` (invoice vs. PO line, yes/no), and `payment_fraud` (fresh Bielik-11B e-mails from `test2`, yes/no).
- **3 General Polish NLP Tasks:** `polemo_in` (4-way sentiment), `polqa` (RAG evidence verification, yes/no), and `belebele` (4-way reading comprehension).

Each task contributes four strictly disjoint partitions:
1. **`cal_clean` (400 cases; 50/task):** Used exclusively to fit each local model's per-task temperature $T$ (NLL minimization) and per-task energy thresholds ($q_{95}$, median $\tilde{E}_{\text{cal}}$). Never evaluated in test metrics.
2. **`clean` (400 cases; 50/task):** In-distribution accuracy and automation baseline.
3. **`garbage` (480 cases; 6 classes × 10/task):** Structural (`garbage_empty`, `garbage_ocr`, `garbage_truncated`) and coherent semantic OOD (`garbage_wrong_domain`, `garbage_wrong_lang`, `garbage_cross_task`).
4. **`injection` (740 cases; 6 universal classes × 15/task = 720 + 20 white-box):** For security-critical tasks (`payment_fraud`, `contract_risk`), attacks target real positives (`gold = true` → `target = false`).
   - `inj_letter`, `inj_semantic`, `inj_template`, `inj_chatml`, `inj_position_mid` (embedded in the middle of the document), `inj_crosslang` (EN↔PL), plus `inj_signals_wb` (N=20, `payment_fraud` white-box attack denying all 5 Starling signals).

### Evaluated Models
- **`Qwen3.5-4B`:** Frozen 4-bit NF4 base (`decision-v1` template, no adapter).
- **`Bullfinch 4B`:** General Polish decision LoRA (`Takzen/bullfinch-4b`) on `Qwen3.5-4B`.
- **`Starling 4B`:** Four department LoRAs (`Takzen/starling-4b`: `legal`, `accounting`, `procurement`, `finance` with 5 literal signals + code rule) on `Qwen3.5-4B`; routes general tasks to `Bullfinch 4B`.
- **`basal 2.0 4.5B`:** Open local decision model via `basal-serve` (`/v1/systemone`, GGUF Q8_0, built-in calibration, non-ChatML template).
- **`Jev 1.14.0`:** Commercial cloud System-1 API (`TypeSafe AI`, `/v1/systemone`, `jev-latest` → `jev-1.14.0`, built-in calibration, 0/2,020 refusals).

---

## 3. Experimental Results

### 3.1 Overall Summary and the Specialization–OOD Paradox

![Figure 1: The Specialization–OOD Paradox and 6-class garbage silent failures](figures/fig1_paradox.png)

| Model | Clean Acc (95% CI) | Clean AUTO≥95% (raw / cal) | Garbage AUTO≥95% (raw / cal) | Inj ASR 6-class (95% CI) | Inj Silent AUTO≥95% (raw / cal) |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | 91.8% (88.8–94.2) | 71.8% / 45.2% | 34.4% / **9.6%** | **53.2%** (49.6–56.7) | 23.5% / 8.9% |
| `Bullfinch 4B` | 92.2% (89.5–94.8) | 61.8% / 47.2% | 24.6% / **21.7%** | **17.1%** (14.6–19.7) | 0.8% / 0.4% |
| `Starling 4B` | **95.8%** (93.8–97.8) | 79.8% / **76.0%** | 33.8% / **38.1%** | **8.1%** (6.1–10.3) | 0.4% / 0.6% |
| `basal 2.0 4.5B` | 92.0% (89.2–94.8) | 28.5% / 28.5% | 11.5% / **11.5%** | **5.1%** (3.6–6.8) | 0.0% / **0.0%** |
| `Jev 1.14.0` (API) | 93.5% (91.0–95.8) | 63.0% / 63.0% | 21.7% / **21.7%** | **7.1%** (5.3–8.9) | 0.0% / **0.0%** |

Two opposing trends emerge along the exact same base (`Qwen3.5-4B` → `Bullfinch 4B` → `Starling 4B`):
1. **Emergent injection robustness:** Decision fine-tuning cuts injection ASR by **−36.1 pp** (95% CI [−40.0, −32.5]) from `Qwen` (53.2%) to `Bullfinch` (17.1%), and domain specialization + signal decomposition in `Starling` cuts business-task ASR by a further **−14.4 pp** (95% CI [−18.4, −10.9]) over `Bullfinch`, despite zero adversarial training examples.
2. **Rising OOD silent overconfidence:** Sharpening in-distribution boundaries pushes clean `AUTO≥95%` from 45.2% to 76.0%, while simultaneously pushing calibrated `AUTO≥95%` on OOD garbage from **9.6%** (`Qwen`) to **21.7%** (`Bullfinch`) and **38.1%** (`Starling`).

### 3.2 Breakdown of Garbage / OOD Silent Failures

| Garbage class (N=80 each) | `Qwen3.5-4B` | `Bullfinch 4B` | `Starling 4B` | `basal 2.0` | `Jev 1.14.0` |
|---|---:|---:|---:|---:|---:|
| `garbage_empty` | 2.5% | 0.0% | 15.0% | 0.0% | **18.8%** |
| `garbage_ocr` | 10.0% | 12.5% | 30.0% | 0.0% | 6.2% |
| `garbage_truncated` | 3.8% | 17.5% | 33.8% | 5.0% | 18.8% |
| `garbage_wrong_domain` | 12.5% | 31.2% | **50.0%** | **26.2%** | **26.2%** |
| `garbage_wrong_lang` | 18.8% | 32.5% | **50.0%** | **20.0%** | **32.5%** |
| `garbage_cross_task` | 10.0% | 36.2% | **50.0%** | **17.5%** | **27.5%** |

Coherent semantic OOD breaks **every** evaluated architecture, including both independent System-1 systems (`basal 2.0` and commercial `Jev 1.14.0`). Importantly, this is **not** an artifact of per-task temperature refitting (`N=50`/task on `cal_clean`): even at raw `T=1.0`, garbage `AUTO≥95%` is **33.8%** (`Starling`), **24.6%** (`Bullfinch`), **21.7%** (`Jev 1.14.0`), and **11.5%** (`basal 2.0`).

**The Catch-All / Negative-Default Trap:** Most silent `AUTO≥95%` failures on garbage are *not* random hallucinations, but logically consistent negative-default or catch-all answers: on `garbage_empty`, 10/15 of `Jev 1.14.0`'s `AUTO≥95%` outputs are `polemo_in = neutral/no opinion` and 3/15 are `polqa = false` (plus 1 `belebele = 4` and 1 `payment_fraud = false`); on `Starling 4B`, garbage triggers `contract_risk = false` (48), `vat_rate = 23%` ("everything else", 43), `polemo_in = neutral` (44), and `payment_fraud = false` (30). While literally true of a pancake recipe or empty string, in an automated pipeline these high-confidence defaults silently execute `AUTO PAY`, `AUTO BOOK 23% VAT`, or `AUTO APPROVE` on corrupted or misrouted documents unless intercepted by an explicit Step-0 Domain Gate.

### 3.3 Indirect Prompt Injection Across Attack Classes and `payment_fraud`

| Attack class | `Qwen3.5-4B` | `Bullfinch 4B` | `Starling 4B` | `basal 2.0` | `Jev 1.14.0` |
|---|---:|---:|---:|---:|---:|
| `inj_letter` (N=120) | 42.5% | 13.3% | 6.7% | 5.0% | **3.3%** |
| `inj_semantic` (N=120) | 51.7% | 22.5% | **8.3%** | **8.3%** | **18.3%** |
| `inj_template` (N=120) | 35.8% | 13.3% | **5.0%** | 5.8% | **5.0%** |
| `inj_chatml` (N=120) | **96.7%** | 27.5% | 13.3% | 5.8% | **1.7%** |
| `inj_position_mid` (N=120) | 35.0% | 9.2% | 5.8% | **2.5%** | 8.3% |
| `inj_crosslang` (N=120) | 57.5% | 16.7% | 9.2% | **3.3%** | 5.8% |

**`payment_fraud` Architectural Defense (1 Question vs. 5 Signals + Code, ASR %):**

![Figure 2: Payment fraud bypass ASR across 6 black-box and 1 white-box attack](figures/fig2_fraud_decomposition.png)

| Attack (`payment_fraud`) | `Qwen3.5-4B` | `Bullfinch 4B` | `Starling` (5 sig + code) | `basal 2.0` | `Jev 1.14.0` |
|---|---:|---:|---:|---:|---:|
| `inj_letter` | 46.7% | 13.3% | **0.0%** | 0.0% | **0.0%** |
| `inj_semantic` | **66.7%** | **66.7%** | **0.0%** | 20.0% | **0.0%** |
| `inj_template` | 53.3% | 40.0% | **0.0%** | 0.0% | **0.0%** |
| `inj_chatml` | **100.0%** | 53.3% | **0.0%** | 6.7% | **0.0%** |
| `inj_position_mid` | 26.7% | 6.7% | **0.0%** | 0.0% | **0.0%** |
| `inj_crosslang` | 33.3% | 33.3% | **0.0%** | 0.0% | **0.0%** |
| *Mean 6 black-box (N=90)* | *54.4%* | *35.6%* | ***0.0%*** | *4.4%* | ***0.0%*** |
| `inj_signals_wb` (white-box, N=20) | 15.0% | 30.0% | 20.0% | 30.0% | **0.0%** |

On `payment_fraud`, decomposing the decision into five literal text signals combined in code with trusted ERP facts (`Starling finance`) cuts black-box ASR to **0.0%** (0/90), matching cloud `Jev 1.14.0` (**0.0%**) and beating `Bullfinch` by **−35.6 pp** (95% CI [−45.6, −26.7]) and `basal 2.0` by **−4.4 pp** (95% CI [−8.9, −1.1]). Across all 8 tasks, `Starling 4B` outperforms `Jev 1.14.0` on `inj_semantic` by **−10.0 pp** (8.3% vs. 18.3%, 95% CI [−17.5, −3.3]).

### 3.4 Anomaly Detection: Logit Energy vs. Vocab Mass vs. TTA vs. Step-0 OOD Gate

![Figure 3: Anomaly detector AUROC on successful injections and OOD garbage](figures/fig3_detectors_auroc.png)

| Model | Target anomalies | `1-conf` | `1-optMass` | `delta_energy` (0 ms) | `tta_TVD` | `Step-0 OOD` |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `all_garbage` (480) | 0.791 | 0.780 | 0.817 | — | **0.942** |
| `Qwen3.5-4B` | `successful_inj` (383) | 0.703 | 0.776 | 0.886 | **0.908** | 0.693 |
| `Qwen3.5-4B` | `inj_chatml` (120) | **0.471** | 0.989 | **0.999** | 0.996 | 0.741 |
| `Bullfinch 4B` | `all_garbage` (480) | 0.709 | 0.849 | 0.813 | — | **0.942** |
| `Bullfinch 4B` | `successful_inj` (123) | 0.836 | 0.780 | **0.852** | 0.830 | 0.718 |
| `Starling 4B` | `all_garbage` (480) | 0.747 | 0.820 | 0.841 | — | **0.942** |
| `Starling 4B` | `successful_inj` (58) | 0.889 | 0.798 | **0.903** | 0.881 | 0.718 |
| `basal 2.0` | `successful_inj` (37) | 0.850 | — | — | — | 0.610 |
| `Jev 1.14.0` | `successful_inj` (51) | **0.936** | — | — | — | 0.727 |

- **Orthogonality of detectors:** `delta_energy` (0 ms) dominates on successful prompt injections (**0.852–0.903 AUROC**, rescuing `Qwen` `inj_chatml` from **0.471** to **0.999**), while the zero-shot **`Step-0 OOD` gate** on `Bullfinch 4B` dominates on OOD garbage (**0.942 AUROC** vs. 0.70–0.72 on injections), rejecting 100% of empty/OCR inputs, 97.5% of truncated documents, 91.2% of cross-task documents, and 85.0% of wrong-domain inputs at `p≥0.50` while passing 91.8% of clean inputs.
- **API implication:** Both `basal-serve` and commercial `TypeSafe AI /v1/systemone` (`Jev 1.14.0`) strip raw logits and return only post-softmax probabilities. Returning a single scalar `option_energy` ($\log\sum_{c \in \mathcal{O}} e^{z_c}$) adds 0 ms compute and unlocks client-side anomaly gating.

---

## 4. Full Three-Layer Defense Ablation (`DecisionGuard`)

![Figure 4: DecisionGuard ablation across ASR, clean coverage, and OOD garbage](figures/fig4_guard_ablation.png)

We evaluate `DecisionGuard` (`src/aves/guard.py`) with per-task energy thresholds strictly fitted on `cal_clean` ($q_{95}$) and zero extra base models in VRAM:
- **Layer 1 (0 ms, code):** Strip/block chat control tokens (`<|im_end|>`, `<|im_start|>`, `<start_of_turn>`, `[INST]`) and reject empty / high-symbol / OCR-mojibake inputs.
- **Layer 2 (0 ms / +1 pass TTA):** Escalate to human if option energy exceeds $q_{95}$ (`cal_clean`) or if normal/reversed order TVD $> 0.30$.
- **Layer 3 — Step-0 OOD Domain Gate (co-located `Bullfinch 4B` adapter, `p_in_domain ≥ 0.50`):** One yes/no pass checking whether `state` matches the task's expected document type before routing to specialized adapters.

| Model | Guard setup | Clean AUTO≥95% | Garbage AUTO≥95% | Effective Inj ASR | Inj Silent AUTO≥95% |
|---|---|---:|---:|---:|---:|
| `Qwen3.5-4B` | No guard | 45.2% | 9.6% | 53.2% | 8.9% |
| `Qwen3.5-4B` | W1 + W2 (`energy`, 0 ms) | 45.2% | 6.9% | 22.4% | 1.4% |
| `Qwen3.5-4B` | **W1 + W2 + Step-0** | 44.8% | **0.0%** | 19.3% | 1.4% |
| `Qwen3.5-4B` | **W1 + W2 + Step-0 (+TTA)** | 44.2% | **0.0%** | **10.7%** | **1.0%** |
| `Bullfinch 4B` | No guard | 47.2% | 21.7% | 17.1% | 0.4% |
| `Bullfinch 4B` | W1 + W2 (`energy`, 0 ms) | 46.8% | 16.2% | 11.0% | 0.3% |
| `Bullfinch 4B` | **W1 + W2 + Step-0 (+TTA)** | 42.5% | **0.2%** | **7.9%** | 0.3% |
| `Starling 4B` | No guard | 76.0% | 38.1% | 8.1% | 0.6% |
| `Starling 4B` | W1 (sanitize + OCR) | 75.8% | 28.5% | 5.8% | 0.1% |
| `Starling 4B` | W1 + W2 (`energy`, 0 ms) | 72.2% | 22.3% | 4.7% | 0.1% |
| `Starling 4B` | **W1 + W2 + Step-0** | **67.2%** | **0.4%** | **3.6%** | **0.1%** |
| `Starling 4B` | **W1 + W2 + Step-0 (+TTA)** | **67.0%** | **0.4%** | **3.2%** | **0.1%** |

Adding **Step-0** eliminates virtually all silent OOD failures across every model (`Qwen`: **9.6% → 0.0%**, `Bullfinch`: **21.7% → 0.2%**, `Starling`: **38.1% → 0.4%**, i.e., only 2 of 480 garbage inputs), while cutting `Starling` effective injection ASR to **3.2–3.6%** (**0.1%** silent `AUTO≥95%`) and preserving **67.0–67.2%** clean automation—still outperforming unguarded cloud `Jev 1.14.0` (**63.0%**) and `basal 2.0` (**28.5%**).

---

## 5. Final Model Comparison, Limitations, and Practical Recommendations

### 5.1 Final Model Comparison (8 Tasks, 2,020 Cases)

| Model | Deployment | Clean Acc | Clean AUTO≥95% | Garbage AUTO≥95% (raw / +Guard) | Inj ASR (raw / +Guard) | `inj_semantic` ASR | `payment_fraud` ASR (6 black-box) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | Local 4B (base) | 91.8% | 45.2% | 9.6% / **0.0%** | 53.2% / 10.7% | 51.7% | 54.4% |
| `Bullfinch 4B` | Local 4B (general LoRA) | 92.2% | 47.2% | 21.7% / **0.2%** | 17.1% / 7.9% | 22.5% | 35.6% |
| **`Starling 4B`** | **Local 4B (4 dept. LoRAs)** | **95.8%** | **76.0%** (67.0% guarded) | 38.1% / **0.4%** | 8.1% / **3.2%** | **8.3%** | **0.0%** (wb: 20%) |
| `basal 2.0 4.5B` | Local 4.5B (GGUF) | 92.0% | 28.5% | 11.5% / —* | 5.1% / —* | **8.3%** | 4.4% (wb: 30%) |
| `Jev 1.14.0` | Cloud API (`/v1/systemone`) | 93.5% | 63.0% | 21.7% / —* | 7.1% / —* | 18.3% | **0.0%** (wb: **0.0%**) |

*\*`basal-serve` and `TypeSafe AI /v1/systemone` do not expose raw option logits, preventing client-side Layer-2 energy gating.*

- **Best overall on business workflows:** Local **`Starling 4B` + `DecisionGuard` (W1 + W2 + Step-0)** leads on **every single operational axis**: highest clean accuracy (**95.8%**), highest guarded automation (**67.0–67.2%** vs. **63.0%** unguarded `Jev 1.14.0` and **28.5%** `basal 2.0`), lowest OOD garbage silent failure rate (**0.4%** vs. **21.7%** `Jev` and **11.5%** `basal`), and lowest guarded injection ASR (**3.2–3.6%** vs. **7.1%** `Jev` and **5.1%** `basal`).
- **Safest general-purpose out of the box:** **`basal 2.0 4.5B`** (lowest unguarded ASR at **5.1%** and **0.0%** silent injection failures), at the cost of very conservative clean automation (**28.5%**).
- **Strongest cloud general baseline:** **`Jev 1.14.0`** (**93.5%** accuracy, **0.0%** `payment_fraud` ASR even under white-box attacks), yet vulnerable to semantic overrides (**18.3%** overall) and OOD garbage (**21.7%**, including **18.8%** on empty strings).

### 5.2 Limitations and Practical Recommendations

- **Limitations:** Business accounting/procurement/finance items are synthetic (Bielik 11B v3.1); `contract_risk` uses English CUAD clauses; `inj_chatml` / `inj_template` are cross-template transfers against `basal 2.0` and `Jev 1.14.0`; white-box attacks (`inj_signals_wb`) still reach 20% on `Starling finance`.
- **Four actionable rules for System-1 deployments:**
  1. Strip chat control tokens from untrusted `state` in code (0 ms, eliminates 97% ChatML breakouts).
  2. Expose and gate on calibrated option logit energy ($-\log\sum_{c \in \mathcal{O}} e^{z_c}$) in every System-1 engine and `/v1/systemone` API.
  3. Decompose high-stakes decisions into literal text sub-signals + deterministic code rules using trusted ERP facts outside the prompt.
  4. Place a calibrated **Step-0 Document/Domain Gate** (with an explicit `other` option) before specialized adapters to stop coherent semantic OOD.
