# TranslitAI — Final Verification Report (All 9 Languages Operational)

**Date:** 2026-12-19  
**Model Status:** **MODEL READY — 9 / 9 Languages Operational** (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `pa`, `ta`, `te`)  
**Training Environment:** Local PC (no Google Colab, no hardcoded dictionaries, no external APIs)

---

## 1. Hardware Detected
- **OS:** Windows-11-10.0.26300-SP0
- **Python:** 3.13.3
- **CPU:** AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD (12 logical cores, 8 PyTorch threads)
- **RAM:** 15.92 GB total (5.86 GB free during run)
- **Disk Free:** 5.97 GB / 464.73 GB
- **PyTorch:** `2.16.0+cpu` (CPU wheel kept intentionally to protect limited C: free space)
- **Physical GPU Present:** NVIDIA GeForce RTX 3050 (8192 MiB VRAM)

---

## 2. All 9 Operational Languages & Datasets (AI4Bharat Aksharantar)

| Code | Language | Script | Train | Valid | Test | Status |
|---|---|---|---|---|---|---|
| `bn` | Bengali | Bengali | 8,000 | 600 | 598 | **Operational** |
| `gu` | Gujarati | Gujarati | 8,000 | 600 | 600 | **Operational** |
| `hi` | Hindi | Devanagari | 8,000 | 600 | 598 | **Operational** |
| `kn` | Kannada | Kannada | 8,000 | 600 | 600 | **Operational** |
| `ml` | Malayalam | Malayalam | 8,000 | 600 | 600 | **Operational** |
| `mr` | Marathi | Devanagari | 8,000 | 600 | 600 | **Operational** |
| `pa` | Punjabi | Gurmukhi | 8,000 | 600 | 600 | **Operational** |
| `ta` | Tamil | Tamil | 8,000 | 600 | 600 | **Operational** |
| `te` | Telugu | Telugu | 8,000 | 600 | 599 | **Operational** |
| **Total** | **9 Languages** | **8 Indic Scripts** | **72,000** | **5,400** | **5,395** | **All Live** |

---

## 3. Custom 9-Language Transformer Architecture
- **Type:** Custom PyTorch Pre-LN Character-Level Encoder–Decoder Transformer (built from scratch)
- **Conditioning Tokens:** `<lang:bn>`, `<lang:gu>`, `<lang:hi>`, `<lang:kn>`, `<lang:ml>`, `<lang:mr>`, `<lang:pa>`, `<lang:ta>`, `<lang:te>`
- **Embedding Dimension (`d_model`):** `128`
- **Attention Heads (`n_heads`):** `4`
- **Encoder / Decoder Layers:** `3` / `3`
- **Feed-Forward Dimension (`d_ff`):** `512`
- **Dropout:** `0.1`
- **Max Sequence Length:** `64`
- **Shared Vocab Sizes:** `src = 39` tokens, `tgt = 493` tokens
- **Total Parameters:** `1,520,749`

---

## 4. Training Summary (Real Loss Curve)
- **Optimizer:** AdamW (`lr=0.001`, warmup + cosine decay, `weight_decay=1e-4`, `grad_clip=1.0`)
- **Loss:** CrossEntropyLoss (`ignore_index=0`, `label_smoothing=0.05`)
- **Batching:** `batch_size=128` with `LengthBucketBatchSampler`
- **Completed Epochs:** `10` (`1,773.23 s` = `29.55 min`)
- **Best Validation Loss:** **`0.810413`** (Epoch 10) — improved from **`0.853869`** in the 4-language run!

| Epoch | Train Loss | Val Loss | LR | Time (s) |
|---|---|---|---|---|
| 1 | 3.1104 | 1.4921 | 9.96e-04 | 176.03 |
| 2 | 1.4930 | 1.1112 | 9.46e-04 | 175.68 |
| 3 | 1.2364 | 0.9735 | 8.47e-04 | 177.46 |
| 4 | 1.1211 | 0.8998 | 7.10e-04 | 177.30 |
| 5 | 1.0566 | 0.8654 | 5.50e-04 | 180.00 |
| 6 | 1.0121 | 0.8414 | 3.84e-04 | 180.27 |
| 7 | 0.9815 | 0.8242 | 2.31e-04 | 179.57 |
| 8 | 0.9592 | 0.8165 | 1.08e-04 | 176.56 |
| 9 | 0.9466 | 0.8109 | 2.77e-05 | 174.18 |
| 10 | 0.9402 | 0.8104 | 0.00e+00 | 175.66 |

---

## 5. Held-Out Test Set Evaluation (Greedy Decoding, 150 unseen words/lang)

| Language | Samples | CER | Word Accuracy | Exact-Match Accuracy | Avg Latency |
|---|---|---|---|---|---|
| **Overall** | **1,350** | **14.18%** | **35.78%** | **35.78%** | **4.71 ms** |
| **Kannada (`kn`)** | 150 | **8.00%** | **42.67%** | **42.67%** | 4.51 ms |
| **Telugu (`te`)** | 150 | **9.06%** | **55.33%** | **55.33%** | 3.33 ms |
| **Tamil (`ta`)** | 150 | **9.51%** | **41.33%** | **41.33%** | 3.78 ms |
| **Gujarati (`gu`)** | 150 | **14.29%** | **40.00%** | **40.00%** | 2.88 ms |
| **Malayalam (`ml`)** | 150 | **14.83%** | **31.33%** | **31.33%** | 15.39 ms |
| **Marathi (`mr`)** | 150 | **16.25%** | **31.33%** | **31.33%** | 3.51 ms |
| **Bengali (`bn`)** | 150 | **17.60%** | **30.00%** | **30.00%** | 3.47 ms |
| **Hindi (`hi`)** | 150 | **18.98%** | **28.00%** | **28.00%** | 2.84 ms |
| **Punjabi (`pa`)** | 150 | **24.93%** | **22.00%** | **22.00%** | 2.64 ms |

### Positive Cross-Lingual Transfer Observed (4-lang → 9-lang)
- `ta`: CER `13.65% → 9.51%` | Exact `39.00% → 41.33%`
- `te`: CER `16.42% → 9.06%` | Exact `35.00% → 55.33%` (**+20.33%**)
- `hi`: CER `24.22% → 18.98%` | Exact `22.50% → 28.00%`
- `pa`: CER `26.95% → 24.93%` | Exact `22.00% → 22.00%`

---

## 6. Post-Export Reload Smoke-Test Inference (All 9 Languages)
- `bn`: `nomoskar` → `নমস্কার`
- `gu`: `namaste` → `નમસ્તે`
- `hi`: `namaste` → `नमस्ते`
- `kn`: `namaskara` → `ನಮಸ್ಕರ`
- `ml`: `namaskaram` → `നമസ്കരം`
- `mr`: `namaskar` → `नामस्कर`
- `pa`: `sat` → `ਸਤ`
- `ta`: `vanakkam` → `வனக்கம்`
- `te`: `namaskaram` → `నమస్కరం`

---

## 7. Exported Artifacts (`models/`)
- `models/multilingual_transformer.pt` (`weights_only=True`)
- `models/vocab.json`
- `models/model_config.json`
- `models/languages.json`
- `models/evaluation.json`
- `models/training_history.json`
- `models/model_manifest.json` (SHA-256 verified at startup)

---

## 8. Tests & Live Status
- **Backend pytest (`pytest -v`):** **24 passed, 0 failed** (1.83s)
- **FastAPI Backend (`http://127.0.0.1:8000`):** Running with all 9 languages loaded (`1,520,749` params on `cpu`)
- **React Frontend (`http://127.0.0.1:5174`):** Connected and live

---

## 9. Remaining Improvement Opportunities
- All 9 planned languages are trained and operational. To push CER even lower (especially on `pa` and `hi`), free C: disk space to enable CUDA PyTorch on the RTX 3050 GPU and train with larger subsets (`50k–200k` words/lang) for `20–30` epochs.
