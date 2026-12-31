# Thai Whisper ASR Lab: Fine-Tuning `whisper-large-v3-turbo`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/papinwit0323/thai-whisper-asr-lab/blob/main/notebooks/colab_whisper_th_asr.ipynb)

> **Status:** Codebase, Thai learning guide, and turnkey Colab L4/A100 notebook are complete and CPU-tested. Live GPU benchmark runs are pending; all metric cells below are marked `TBD`.

A reproducible **Speech / Audio AI** lab fine-tuning **`openai/whisper-large-v3-turbo`** (~809M params, 32-layer encoder + fast 4-layer decoder) for **Thai ASR** on the **non-gated `google/fleurs` (`th_th`)** dataset using **PEFT LoRA**, **SpecAugment**, **Thai Unicode normalization** (`เเ`→`แ`, `ํา`→`ำ`, zero-width removal), **`pythainlp` word-segmented WER**, **CER**, and **Real-Time Factor (RTF)** benchmarking.

Third project in my AI Engineer portfolio alongside:
- [text2sql-rlvr-lab](https://github.com/papinwit0323/text2sql-rlvr-lab) (LLM Reasoning RLVR: GRPO vs Dr. GRPO vs GSPO)
- [vlm-chart-rlvr-lab](https://github.com/papinwit0323/vlm-chart-rlvr-lab) (Multimodal VLM Chart Reasoning RLVR)

Deep-dive Thai learning guide: [docs/LEARN_THAI_ASR.md](docs/LEARN_THAI_ASR.md).

---

## Architecture

```mermaid
flowchart LR
    A["google/fleurs (th_th)\nNon-gated Thai Speech"] --> B["16kHz Resample + Filter\n0.5s <= dur <= 30s"]
    B --> C["Log-Mel Spectrogram\n+ SpecAugment"]
    C --> D["whisper-large-v3-turbo\nLoRA (r=32) or Full FT"]
    D --> E["Thai Text Normalizer\nNFC, เเ->แ, ํา->ำ, zero-width"]
    E --> F["Scoring: CER, pythainlp WER\n& Real-Time Factor (RTF)"]
    F --> G["Plots & Transcript Diff Card\n(results/figures/)"]
```

---

## Compute Budget (Runs Fast on **Colab L4 24GB** & A100!)

Because `whisper-large-v3-turbo` is only ~809M parameters (4-layer decoder), it is **far cheaper and faster** than 4B–8B LLMs/VLMs:

| Stage | Est. Time (L4 24GB) | Est. CU (L4 ~3–5 CU/hr) |
| --- | --- | --- |
| Smoke test (`configs/smoke.yaml`, 30 steps) | ~2 min | ~0.1–0.2 CU |
| Base eval (`test`, 300 utterances) | ~2–3 min | ~0.2 CU |
| **LoRA fine-tune (`configs/whisper_th_lora.yaml`, 400 steps) + eval** | **~15–25 min** | **~1–2 CU** |
| Optional Full FT (`configs/whisper_th_full.yaml`, 400 steps) + eval | ~20–30 min | ~2–3 CU |

---

## Reproduction Commands

```bash
pip install -e .
pytest -v

# 1. Smoke test (30 steps)
python scripts/run_train.py --config configs/smoke.yaml

# 2. Evaluate base whisper-large-v3-turbo
python scripts/run_eval.py --run-name base --split test --max-samples 300

# 3. Fine-tune with LoRA + SpecAugment
python scripts/run_train.py --config configs/whisper_th_lora.yaml

# 4. Evaluate fine-tuned adapter
python scripts/run_eval.py --run-name whisper_th_lora --adapter-path outputs/whisper_th_lora/adapter --split test --max-samples 300

# 5. Generate plots & Before/After Thai transcript diff card
python scripts/make_plots.py --results-dir results
```

---

## Results (Placeholder — Pending GPU Run)

| Run | CER (%) ↓ | WER (%) ↓ | RTF ↓ | Peak VRAM (GB) | Train Time |
| --- | --- | --- | --- | --- | --- |
| `base` (`whisper-large-v3-turbo`) | TBD | TBD | TBD | TBD | — |
| `whisper_th_lora` (`r=32`, SpecAugment) | TBD | TBD | TBD | TBD | TBD |
| `whisper_th_full` *(optional ablation)* | TBD | TBD | TBD | TBD | TBD |

### Portfolio Figures (`results/figures/`)
- `results/figures/training_curves.png` — Training loss & validation CER (%)
- `results/figures/cer_wer_comparison.png` — Test CER & WER comparison (Base vs Fine-tuned)
- `results/figures/transcript_diff_card.png` — Top improved Thai utterances side-by-side (`REF` / `BASE` / `FT`)
