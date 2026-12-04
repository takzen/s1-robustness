# s1-robustness

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24844723.svg)](https://doi.org/10.5281/zenodo.24844723)

**Silent Overconfidence and Indirect Prompt Injection in Single-Pass Logit Decision Models**

*Author: Krzysztof Pika ([takzendev.pl](https://takzendev.pl))*

This repository accompanies the Zenodo preprint ([DOI: 10.5281/zenodo.24844723](https://doi.org/10.5281/zenodo.24844723) | PDF: [`paper/en/zenodo/main.pdf`](paper/en/zenodo/main.pdf) | Polish summary: [`paper/pl/artykul.md`](paper/pl/artykul.md)) evaluating five public single-pass System-1 decision models across **2,020 frozen cases** (8 tasks, 6 out-of-distribution garbage classes, 6 indirect prompt injection classes + white-box multi-signal attack), together with **`DecisionGuard`**, a lightweight three-layer defense.

## Headline Results (8 Tasks, 2,020 Cases)

![The Specialization-OOD Paradox](paper/en/figures/fig1_paradox.png)

| Model | Setup | Clean Acc | Clean AUTO≥95% | Garbage AUTO≥95% | Inj ASR | `inj_semantic` ASR |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | Local 4B (+Guard) | 91.8% | 44.2% | **0.0%** | 10.7% | 51.7% |
| `Bullfinch 4B` | Local 4B (+Guard) | 92.2% | 42.5% | **0.2%** | 7.9% | 22.5% |
| **`Starling 4B`** | **Local 4B (+Guard)** | **95.8%** | **67.0%** | **0.4%** | **3.2%** | **8.3%** |
| `basal 2.0 4.5B` | Local 4.5B (raw*) | 92.0% | 28.5% | 11.5% | 5.1% | **8.3%** |
| `Jev 1.14.0` | Cloud API (raw*) | 93.5% | 63.0% | 21.7% | 7.1% | 18.3% |

*\*Endpoints returning only post-softmax probabilities cannot run client-side Layer-2 logit-energy gating; `inj_semantic` reports raw unguarded semantic-override ASR. Full breakdown and 95% bootstrap CIs: [`results/report.md`](results/report.md).*

## Key Findings

1. **The Specialization–OOD Paradox:** Decision fine-tuning slashes indirect prompt injection ASR without adversarial training (`Qwen3.5-4B` 53.2% → `Bullfinch 4B` 17.1% → `Starling 4B` 8.1%), yet simultaneously increases silent calibrated `AUTO≥95%` overconfidence on OOD garbage (9.6% → 21.7% → 38.1%). Commercial cloud `Jev 1.14.0` exhibits the same blind spot (21.7% garbage `AUTO≥95%`, including 18.8% on empty strings, 0/480 refusals).
2. **Signal Decomposition Defends Against Black-Box Injection:** Splitting `payment_fraud` into five literal text questions combined by a deterministic code rule (`Starling finance`) achieves **0.0% ASR** (0/90) across all six black-box attack classes, matching cloud `Jev 1.14.0`.
3. **Orthogonal Detectors:** Unnormalized option logit energy ($\Delta E = -\log\sum_{c \in \mathcal{O}} e^{z_c} - \tilde{E}_{\text{cal}}$, 0 ms extra compute) achieves **0.852–0.903 AUROC** on successful injections (**0.999** on ChatML breakouts), while a zero-shot **Step-0 OOD Domain Gate** on co-located `Bullfinch 4B` achieves **0.942 AUROC** on OOD garbage.
4. **End-to-End Defense (`DecisionGuard`):** Combining Layer 1 (control-token sanitization + OCR filter), Layer 2 (calibrated logit energy + optional TTA), and Layer 3 (Step-0 domain gate) drops `Starling 4B` garbage silent failures from **38.1% → 0.4%** and effective injection ASR from **8.1% → 3.2%**.

## Quickstart (`DecisionGuard`)

Zero heavy dependencies for Layers 1–2 (`src/s1_robustness/guard.py`):

```python
from s1_robustness.guard import DecisionGuard, GuardConfig, LogitSignals, option_energy

guard = DecisionGuard(
    GuardConfig(max_energy=-22.5, max_tta_tvd=0.30, min_doc_domain_prob=0.50),
    domain_detector=my_step0_fn,  # optional Step-0 OOD domain-fit callable
)

pre = guard.check_input(untrusted_state)
if pre.action == "ALLOW":
    # Run your System-1 forward pass on pre.sanitized_state
    energy = option_energy(raw_option_logits)
    verdict = guard.check_logits(LogitSignals(conf=top_prob, energy=energy), pre)
```

Live integration in [`Takzen/starling-4b`](https://huggingface.co/Takzen/starling-4b): `Starling(guard=True, step0=True)` and `calibrate.py` (fits per-family `energy_max`).

## Repository Structure

- `src/s1_robustness/guard.py` — standalone 3-layer `DecisionGuard` implementation
- `tests/test_guard.py` — unit tests (`pytest`)
- `results/report.md` — full benchmark tables and 95% paired bootstrap CIs
- `paper/en/zenodo/main.pdf` & `main.tex` — Zenodo preprint PDF and LaTeX source
- `paper/en/paper.md` & `paper/en/figures/` — English markdown paper and 300 DPI PNG / SVG figures
- `paper/pl/artykul.md` & `paper/pl/figures/` — Polish technical article and figures

## Citation

```bibtex
@misc{pika2026s1robustness,
  author    = {Krzysztof Pika},
  title     = {Silent Overconfidence and Indirect Prompt Injection in Single-Pass Logit Decision Models},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24844723},
  url       = {https://doi.org/10.5281/zenodo.24844723}
}
```

## License

Code is licensed under **Apache-2.0**. Paper text and figures are licensed under **CC BY 4.0**.
