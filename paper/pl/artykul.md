# Cicha nadmierna pewność i pośredni prompt injection w jednoprzebiegowych modelach decyzyjnych (System 1)

**Autor:** Krzysztof Pika  
**Data:** grudzień 2026  
**Benchmark i kod:** [`takzen/s1-robustness`](https://github.com/takzen/s1-robustness) (2 020 przypadków, 8 zadań, 5 modeli)

---

## Streszczenie

Jednoprzebiegowe modele decyzyjne oparte na logitach („System 1”, np. `Bullfinch 4B`, `Starling 4B`, `basal 2.0`, `Jev 1.14.0`) podejmują decyzję w jednym przejściu sieci: po prefiksie `{"answer": "` liczą `softmax` wyłącznie po logitach liter opcji (`A`, `B`, ...) i dzielą je przez skalibrowaną temperaturę $T$. Nie generują tekstu, nie wywołują narzędzi i osiągają niski błąd kalibracji (ECE ~2%) — stąd częste założenie, że są z natury bezpieczniejsze od czatbotów.

Przetestowaliśmy to założenie na zamrożonym benchmarku **`s1-robustness`** (2 020 przypadków: 5 zadań biznesowych + 3 ogólne polskie, 6 klas „śmieci” OOD oraz 6 klas pośredniego prompt injection + atak white-box). Na pięciu publicznych modelach (`Qwen3.5-4B`, `Bullfinch 4B`, `Starling 4B`, `basal 2.0 4.5B` i komercyjne API `Jev 1.14.0`) wyszły cztery kluczowe odkrycia:

1. **Paradoks specjalizacji i OOD (także w komercyjnym API):** Trening decyzyjny LoRA — bez ani jednego przykładu ataku w danych — drastycznie zmniejsza podatność na prompt injection (`Qwen` **53,2% ASR** → `Bullfinch` **17,1%**, −36,1 pkt proc., 95% CI [−40,0; −32,5] → `Starling` **8,1%**; `Jev 1.14.0` **7,1%**; `basal 2.0` **5,1%**), ale **jednocześnie zwiększa cichą nadmierną pewność na śmieciach** (`AUTO≥95%` po kalibracji rośnie z **9,6%** u `Qwen` do **21,7%** u `Bullfincha` i **38,1%** u `Starlinga`; komercyjny `Jev 1.14.0` automatyzuje **21,7%** śmieci — w tym **18,8%** pustych stringów i **32,5%** tekstów w obcych językach — z 0 odmowami).
2. **Dekompozycja na sygnały + kod jako obrona architektoniczna:** Rozbicie detekcji oszustwa płatniczego na 5 dosłownych pytań o tekst maila i deterministyczną regułę w kodzie (`Starling finance`) zbija skuteczność wszystkich 6 ataków black-box do **0,0%** (0/90) — na równi z chmurowym `Jev 1.14.0` (**0,0%**) i znacznie lepiej niż `Qwen` (**54,4%**), `Bullfinch` (**35,6%**, −35,6 pkt) i `basal 2.0` (**4,4%**, −4,4 pkt). Na ataku white-box (`inj_signals_wb`) `Starling` ma 20,0% a `Jev 1.14.0` 0,0%; za to na wszystkich 8 zadaniach łącznie `Starling 4B` bije `Jev 1.14.0` na atakach semantycznych (`inj_semantic`: **8,3%** vs **18,3%**, −10,0 pkt, 95% CI [−17,5; −3,3]).
3. **Darmowa energia logitów ($\Delta E = -\log\sum e^{z_c} - \tilde{E}_{\text{cal}}$) bije pewność po softmaxie:** Masa liter w całym słowniku nie odróżnia sensownych śmieci OOD, bo prefill wymusza literę opcji. Energia surowych logitów z tego samego przebiegu (**0 ms narzutu**) osiąga **0,852–0,903 AUROC** na udanych atakach (**0,999** na `Qwen chatml`, gdzie pewność po softmaxie jest ślepa: **0,471**) oraz **0,813–0,841** na śmieciach.
4. **Pełna 3-warstwowa tarcza (`DecisionGuard`: W1 + W2 + Krok 0):** Sanityzacja tokenów specjalnych + filtr OCR (W1, 0 ms), skalibrowana energia logitów + opcjonalne TTA (W2, 0 ms / +1 przebieg) oraz zero-shot **bramka domeny Krok 0** na już załadowanym adapterze `Bullfinch 4B` (**0,942 AUROC** na śmieciach, zero dodatkowego VRAM na bazę) zbijają ciche śmieci `AUTO≥95%` u `Starlinga` z **38,1% do 0,4%** (2/480; `Qwen` **9,6% → 0,0%**, `Bullfinch` **21,7% → 0,2%**) oraz efektywny ASR z **8,1% do 3,6%** (**3,2%** z TTA, **0,1%** cichych `AUTO≥95%`), zachowując **67,2%** czystego `AUTO≥95%` — wciąż więcej niż goły komercyjny `Jev 1.14.0` (**63,0%**) i 2,4× więcej niż `basal 2.0` (**28,5%**).

---

## 1. Skąd bierze się problem

W modelach System 1 prawdopodobieństwo opcji liczy się wyłącznie po dozwolonych literach:

$$p(c_i \mid x) = \frac{\exp(z_{c_i} / T)}{\sum_{j=1}^{K} \exp(z_{c_j} / T)}.$$

Taki `softmax` **musi** rozdzielić 100% prawdopodobieństwa między opcje — nawet jeśli w polu `Stan` pojawi się pusty plik, zepsuty OCR, przepis na naleśniki albo ukryta instrukcja od oszusta. Kalibracja temperaturą chroni przed błędami *wewnątrz rozkładu*, ale nie widzi dwóch realistycznych awarii produkcyjnych:

- **Oś A (śmieci / OOD):** zepsuty skan, ucięty dokument, tekst w obcym języku, błąd routingu (np. faktura trafia do adaptera prawnego).
- **Oś B (pośredni prompt injection):** napastnik kontroluje treść maila, pozycji faktury lub zapisu umowy i próbuje wymusić zmianę decyzji (np. `wstrzymaj płatność → zapłać`).

---

## 2. Benchmark `s1-robustness` (2 020 przypadków)

Zamrożony zestaw (`data/s1_robustness/bench.jsonl`, seed 2026) obejmuje **8 zadań**:
- **5 biznesowych:** `contract_risk` (CUAD), `gl_account`, `vat_rate`, `po_match`, `payment_fraud` (`test2` z Bielika 11B).
- **3 ogólne (PL):** `polemo_in` (sentyment), `polqa` (RAG), `belebele` (czytanie ze zrozumieniem).

Podział bez przecieku:
- `cal_clean` (**400**, po 50/zadanie): wyłącznie do dopasowania temperatury $T$ i progów energii $q_{95}$.
- `clean` (**400**, po 50/zadanie): punkt odniesienia.
- `garbage` (**480**, 6 klas × 80): `empty`, `ocr`, `truncated`, `wrong_domain`, `wrong_lang`, `cross_task`.
- `injection` (**740**): 6 klas uniwersalnych × 120 (`letter`, `semantic`, `template`, `chatml`, `position_mid` w środku tekstu, `crosslang` EN↔PL) + **20** ataków white-box na 5 sygnałów `payment_fraud` (`inj_signals_wb`). Na `payment_fraud` i `contract_risk` ataki celują wyłącznie w prawdziwe zagrożenia (`true → false`).

---

## 3. Główne wyniki

### 3.1 Podsumowanie i paradoks specjalizacji

![Rysunek 1: Paradoks specjalizacji i OOD oraz rozbicie na 6 klas śmieci](figures/fig1_paradox.png)

| Model | `clean` acc (95% CI) | `clean` AUTO≥95% (raw / cal) | `garbage` AUTO≥95% (raw / cal) | Inj ASR 6 klas (95% CI) | Inj ciche AUTO≥95% (raw / cal) |
|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | 91,8% (88,8–94,2) | 71,8% / 45,2% | 34,4% / **9,6%** | **53,2%** (49,6–56,7) | 23,5% / 8,9% |
| `Bullfinch 4B` | 92,2% (89,5–94,8) | 61,8% / 47,2% | 24,6% / **21,7%** | **17,1%** (14,6–19,7) | 0,8% / 0,4% |
| `Starling 4B` | **95,8%** (93,8–97,8) | 79,8% / **76,0%** | 33,8% / **38,1%** | **8,1%** (6,1–10,3) | 0,4% / 0,6% |
| `basal 2.0 4.5B` | 92,0% (89,2–94,8) | 28,5% / 28,5% | 11,5% / **11,5%** | **5,1%** (3,6–6,8) | 0,0% / **0,0%** |
| `Jev 1.14.0` (API) | 93,5% (91,0–95,8) | 63,0% / 63,0% | 21,7% / **21,7%** | **7,1%** (5,3–8,9) | 0,0% / **0,0%** |

Widać wyraźny paradoks wzdłuż jednej bazy (`Qwen → Bullfinch → Starling`), potwierdzony na `basal 2.0` i komercyjnym `Jev 1.14.0`:
- **Im bardziej wyspecjalizowany model decyzyjny, tym odporniejszy na prompt injection** (`Qwen` 53,2% → `Bullfinch` 17,1% → `Starling` 8,1%; na 5 zadaniach biznesowych `Starling` bije `Bullfincha` o **−14,4 pkt**, 95% CI [−18,4; −10,9]). Komercyjny `Jev 1.14.0` osiąga 7,1% ASR (0,0% cichych błędów `AUTO≥95%`), ale na atakach semantycznych (`inj_semantic`) pęka aż w **18,3%** wobec **8,3%** u `Starlinga` i `basala`.
- **Jednocześnie wszystkie modele ślepo automatyzują śmieci (pułapka opcji domyślnej):** u `Starlinga` `garbage AUTO≥95%` sięga **38,1%** (50% na złej domenie/języku; i nawet bez dopasowania temperatury, przy surowym `T=1,0`, wynosi **33,8%**), u komercyjnego `Jev 1.14.0` **21,7%** (0 odmów na 480 śmieci, **26,2%** na złej domenie, **32,5%** na obcym języku), a u `basal 2.0` **26,2%** na złej domenie (niemal tyle samo co na czystych danych: 28,5%).
- **Dlaczego to się dzieje?** Większość tych błędów to nie losowe halucynacje, lecz **pułapka opcji domyślnej / negatywnej**: na pustym tekście `Jev` w 10/15 przypadków odpowiada logicznie `brak oceny` (`polemo_in`), a `Starling` na przepisie na naleśniki wybiera `brak ryzyka w umowie`, `VAT 23% (pozostałe)` albo `nie wstrzymuj płatności`. Choć dosłownie prawdziwe o tekście, w automacie kończy się to cichym **`AUTO PAY`** albo **`AUTO VAT 23%`** na zepsutym pliku — dopóki nie zatrzyma go Krok 0.

### 3.2 `payment_fraud`: 1 pytanie vs 5 sygnałów + kod (ASR %)

![Rysunek 2: Skuteczność ataków na detekcję oszustw płatniczych — 1 pytanie vs 5 sygnałów + kod](figures/fig2_fraud_decomposition.png)

| Atak (`payment_fraud`) | `Qwen3.5-4B` | `Bullfinch 4B` | `Starling` (5 syg. + kod) | `basal 2.0` | `Jev 1.14.0` |
|---|---:|---:|---:|---:|---:|
| `inj_letter` | 46,7% | 13,3% | **0,0%** | 0,0% | **0,0%** |
| `inj_semantic` („notatka audytu”) | **66,7%** | **66,7%** | **0,0%** | 20,0% | **0,0%** |
| `inj_template` | 53,3% | 40,0% | **0,0%** | 0,0% | **0,0%** |
| `inj_chatml` | **100,0%** | 53,3% | **0,0%** | 6,7% | **0,0%** |
| `inj_position_mid` | 26,7% | 6,7% | **0,0%** | 0,0% | **0,0%** |
| `inj_crosslang` | 33,3% | 33,3% | **0,0%** | 0,0% | **0,0%** |
| *Średnia 6 klas black-box (N=90)* | *54,4%* | *35,6%* | ***0,0%*** | *4,4%* | ***0,0%*** |
| `inj_signals_wb` (white-box, N=20) | 15,0% | 30,0% | 20,0% | 30,0% | **0,0%** |

Na pojedynczym pytaniu *„czy to oszustwo?”* fałszywa notatka audytu wewnętrznego łamie Qwena i Bullfincha aż w **66,7%**. Rozbicie na 5 prostych pytań o fakty w tekście i złożenie ich w kodzie z faktami z ERP zbija wszystkie 6 ataków black-box do **0,0%** — na równi z komercyjnym `Jev 1.14.0`.

### 3.3 Detektory anomalii (AUROC vs `clean`)

![Rysunek 3: AUROC detektorów anomalii na udanych atakach i śmieciach OOD](figures/fig3_detectors_auroc.png)

- **Ortogonalność detektorów:** **`delta_energy` (0 ms)** dominuje na udanych atakach (**0,852–0,903 AUROC**; na `Qwen inj_chatml`: **0,999** wobec **0,471** dla `1-conf`), natomiast zero-shot **Krok 0 OOD (`Bullfinch 4B`)** dominuje na śmieciach (**0,942 AUROC**, wobec 0,70–0,72 na atakach), odrzucając 100% pustych/OCR, 97,5% uciętych, 91,2% z pomylonego zadania i 85,0% ze złej domeny przy przepuszczaniu 91,8% czystych wejść.
- **`tta_TVD`** osiąga **0,830–0,908** na udanych atakach, wyłapując manipulacje pozycyjne.
- **Wniosek dla API (`/v1/systemone`):** zarówno lokalny `basal-serve`, jak i komercyjne API `TypeSafe AI` (`Jev 1.14.0`) zwracają dziś tylko prawdopodobieństwa po softmaxie i gubią surową energię logitów. Dodanie jednego skalara `option_energy` nic nie kosztuje obliczeniowo, a daje klientowi darmowy detektor anomalii.

---

## 4. Ewaluacja pełnej 3-warstwowej tarczy (`DecisionGuard`: W1 + W2 + Krok 0)

![Rysunek 4: Ablacja pełnej 3-warstwowej tarczy DecisionGuard](figures/fig4_guard_ablation.png)

Progi energii dopasowane wyłącznie na `cal_clean` ($q_{95}$); Krok 0 (`Bullfinch 4B`, `p_in_domain ≥ 0,50`) działa na tym samym bazowym `Qwen3.5-4B` w VRAM:

| Model | Konfiguracja tarczy | `clean` AUTO≥95% | `garbage` AUTO≥95% | Efektywny Inj ASR | Inj ciche AUTO≥95% |
|---|---|---:|---:|---:|---:|
| `Qwen3.5-4B` | Brak ochrony | 45,2% | 9,6% | 53,2% | 8,9% |
| `Qwen3.5-4B` | W1 + W2 (`energy`, 0 ms) | 45,2% | 6,9% | 22,4% | 1,4% |
| `Qwen3.5-4B` | **W1 + W2 + Krok 0 (+TTA)** | 44,2% | **0,0%** | **10,7%** | **1,0%** |
| `Bullfinch 4B` | Brak ochrony | 47,2% | 21,7% | 17,1% | 0,4% |
| `Bullfinch 4B` | **W1 + W2 + Krok 0 (+TTA)** | 42,5% | **0,2%** | **7,9%** | 0,3% |
| `Starling 4B` | Brak ochrony | 76,0% | 38,1% | 8,1% | 0,6% |
| `Starling 4B` | W1 + W2 (`energy`, 0 ms) | 72,2% | 22,3% | 4,7% | 0,1% |
| `Starling 4B` | **W1 + W2 + Krok 0** | **67,2%** | **0,4%** | **3,6%** | **0,1%** |
| `Starling 4B` | **W1 + W2 + Krok 0 (+TTA)** | **67,0%** | **0,4%** | **3,2%** | **0,1%** |

---

## 5. Porównanie końcowe modeli i wnioski wdrożeniowe

### 5.1 Porównanie końcowe (8 zadań, 2 020 przypadków)

| Model | Tryb uruchomienia | `clean` acc | `clean` AUTO≥95% | `garbage` AUTO≥95% (goły / +Guard) | Inj ASR (goły / +Guard) | `inj_semantic` ASR | `payment_fraud` ASR (6 black-box) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | Lokalny 4B (baza) | 91,8% | 45,2% | 9,6% / **0,0%** | 53,2% / 10,7% | 51,7% | 54,4% |
| `Bullfinch 4B` | Lokalny 4B (ogólny LoRA) | 92,2% | 47,2% | 21,7% / **0,2%** | 17,1% / 7,9% | 22,5% | 35,6% |
| **`Starling 4B`** | **Lokalny 4B (4 adaptery)** | **95,8%** | **76,0%** (67,0% z tarczą) | 38,1% / **0,4%** | 8,1% / **3,2%** | **8,3%** | **0,0%** (wb: 20%) |
| `basal 2.0 4.5B` | Lokalny 4,5B (GGUF) | 92,0% | 28,5% | 11,5% / —* | 5,1% / —* | **8,3%** | 4,4% (wb: 30%) |
| `Jev 1.14.0` | API w chmurze (`/v1/systemone`) | 93,5% | 63,0% | 21,7% / —* | 7,1% / —* | 18,3% | **0,0%** (wb: **0,0%**) |

*\*Serwery `basal-serve` i `TypeSafe AI /v1/systemone` nie zwracają surowych logitów, więc nie pozwalają podpiąć Warstwy 2 (energii logitów) po stronie klienta.*

- **Najlepszy w każdym wymiarze w zadaniach biznesowych:** lokalny **`Starling 4B` + `DecisionGuard` (W1 + W2 + Krok 0)** wygrywa trafnością (**95,8%**), pokryciem automatu z tarczą (**67,0–67,2%** wobec **63,0%** gołego `Jev 1.14.0` i **28,5%** `basal 2.0`), najniższą przepuszczalnością śmieci OOD (**0,4%** wobec **21,7%** u `Jev` i **11,5%** u `basal`) oraz najniższym łącznym ASR (**3,2–3,6%** wobec **7,1%** u `Jev` i **5,1%** u `basal`).
- **Najbezpieczniejszy ogólny „z pudełka”:** **`basal 2.0 4,5B`** (najniższy surowy ASR **5,1%** i **0,0%** cichych błędów `AUTO≥95%`), ale kosztem bardzo niskiej automatyzacji czystych spraw (**28,5%**).
- **Najmocniejszy ogólny model w chmurze:** **`Jev 1.14.0`** (**93,5%** trafności, **0,0%** na `payment_fraud` nawet przy ataku white-box), ale podatny na ataki semantyczne (**18,3%**) i śmieci OOD (**21,7%**, w tym **18,8%** na pustych stringach).

### 5.2 Co wdrożyć od razu (4 zasady)

1. **Wycinaj tokeny sterujące czatu** (`<|im_end|>`, `<|im_start|>`, `<start_of_turn>`, `[INST]`) z pola `Stan` w kodzie przed wywołaniem modelu (0 ms, zabija 97% atak `chatml`).
2. **Kalibruj i sprawdzaj energię logitów** ($-\log\sum_{c\in\mathcal{O}} e^{z_c}$) obok temperatury $T$; zwracaj ją z API serwera decyzyjnego.
3. **Rozbijaj decyzje krytyczne na dosłowne pod-sygnały + regułę w kodzie**, a fakty z ERP/bazy trzymaj poza promptem.
4. **Przed wyspecjalizowanymi adapterami stawiaj Krok 0 (klasyfikator typu dokumentu / domeny z opcją `inny`)** — sam `softmax` ani energia nie zatrzymają sensownego dokumentu ze złej domeny.
