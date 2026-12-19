# TranslitAI — Project Audit Report

**Audit Date:** 2026-12-19  
**Workspace Root:** TranslitAI repository root (`.`)  
**Scope:** Complete inspection of all 14 architecture, training, API, UI, artifact, and testing components.

---

## 1. Component-by-Component Audit

| # | Component | Existing File(s) | Status | Findings & Required Repairs |
|---|---|---|---|---|
| 1 | Frontend implementation | `frontend/src/*` | Working (partial) | React 18 + Vite + TypeScript + Tailwind + Framer Motion build cleanly with 6 pages (`Home`, `Studio`, `Languages`, `Model Info`, `Evaluation`, `About`). **Missing:** `Transformer Lab` page (`/lab`) for real attention heatmaps, causal mask visualization, and sinusoidal positional encoding inspection. |
| 2 | FastAPI backend | `backend/app/main.py`, `backend/app/api/routes.py` | Working (partial) | CORS, lifespan loading, Pydantic validation, and honest 503 missing-model handling work. **Missing:** `GET /api/attention` & `POST /api/attention` endpoint. **Issue:** `Settings` only reads `MODELS_DIR`, not `MODEL_DIR` alias. |
| 3 | Transformer Encoder | `backend/app/models/transformer.py` | Complete (minor enhancement) | Explicit Pre-LN `EncoderLayer` with character embedding (`× √d_model`), sinusoidal `PositionalEncoding`, `MultiHeadAttention`, GELU FFN, residuals, `LayerNorm`, and source padding mask. **Enhancement:** Expose optional `return_attention=True` to extract real encoder self-attention weights without altering predictions. |
| 4 | Transformer Decoder | `backend/app/models/transformer.py` | Complete (minor enhancement) | Explicit Pre-LN `DecoderLayer` with masked self-attention, cross-attention, causal + padding masks, FFN, residuals, `LayerNorm`, and linear projection. **Enhancement:** Expose optional `return_attention=True` for both masked self-attention and cross-attention weights. |
| 5 | Multi-head attention | `MultiHeadAttention` | Complete | Implements explicit `w_q`, `w_k`, `w_v`, `w_o`, scaled dot-product `Attention(Q,K,V) = softmax(QKᵀ / √dₖ)V`, AMP-safe `torch.finfo(scores.dtype).min` masking, NaN guard, and dropout. Already returns `(output, attn_weights)`. |
| 6 | Cross-attention | `DecoderLayer.cross_attn` | Complete (minor enhancement) | Attends decoder queries to encoder memory with source padding mask. Previously discarded returned weights (`cross_out, _ = ...`). Will capture optionally. |
| 7 | Character tokenizer | `backend/app/models/tokenizer.py` | Complete | Separate src/tgt vocabs, special tokens `<pad>` (0), `<sos>` (1), `<eos>` (2), `<unk>` (3), Unicode NFC normalization, truncation, and `vocab.json` I/O. |
| 8 | Positional encoding | `PositionalEncoding` | Complete | Standard sinusoidal PE (`sin`/`cos`) buffer, non-persistent, bounds-checked against `max_seq_len`. |
| 9 | Training notebook | `training/TranslitAI_Tamil_Training.ipynb` | Needs repair/update | All 10 sections parse cleanly. **Required updates:** (a) Align default hyperparameters to requested `d_model=128`, `n_heads=4`, `num_encoder_layers=3`, `num_decoder_layers=3`, `d_ff=512`, `dropout=0.1`, `batch_size=128`, `lr=0.0005`, `epochs=10`, `MAX_TRAIN_SAMPLES=200_000` (scalable to full split); (b) Sync updated `transformer.py` / `decoding.py` with attention extraction; (c) Add `manifest.json` generation & reload verification during export; (d) Include `amma` and `chennai` alongside `vanakkam`, `nandri`, `epdi iruka`, `saptiya` in sample inference. |
| 10 | Dataset preprocessing | `backend/data/*.py` | Complete | `download_dataset.py` (CRC check, zip-slip guard, skip-if-exists), `dataset_utils.py` (auto-format & content-ratio column detection, dynamic padding), `preprocess_dataset.py` (NFC, dedup, leakage prevention). **Missing:** `backend/data/export_model.py` for validated artifact export & manifest generation. |
| 11 | Model loading code | `backend/app/services/model_registry.py` | Needs hardening | Correctly loads once at startup with `weights_only=True` and validates vocab sizes. **Issues:** (a) Missing `manifest.json` checksum/version validation; (b) Error message exposed the machine's absolute Windows path (`C:\Users\Murugan\...`) instead of clean relative path (`models/`); (c) Add `MODEL_DIR` environment alias. |
| 12 | Existing API endpoints | `backend/app/api/routes.py` | Partial | Has `/api/health`, `/api/transliterate`, `/api/transliterate/batch`, `/api/model-info`, `/api/evaluation`, `/api/languages`. **Missing:** `/api/attention` (GET & POST). |
| 13 | Current `models/` directory | `models/` | Missing trained artifacts | Contains only `.gitkeep`. Required artifacts (`tamil_transformer.pt`, `vocab.json`, `model_config.json`, `evaluation.json`, `manifest.json`) **must be produced by real training in Google Colab** — will NOT be fabricated with random weights. |
| 14 | Existing tests | `backend/tests/*.py` | Partial (19 passing) | Covers config, PE, masks, forward/backward, checkpoint parity, greedy/beam decoding, tokenizer, dataset extraction/leakage, metrics, and API. **Missing tests:** attention extraction invariance & shapes, causal masking of decoder attention weights, `export_model.py` & `manifest.json` mismatch rejection, `/api/attention` (missing model & loaded model), and end-to-end sample inputs (`vanakkam`, `nandri`, `amma`, `chennai`, `epdi iruka`, `saptiya`). |

---

## 2. Root Cause of Current “Model Not Trained / Integrated” State

The frontend and backend are both functioning properly. The warning is **intentional and truthful**: `models/` does not yet contain `tamil_transformer.pt`, `vocab.json`, and `model_config.json` because the custom PyTorch Transformer has not yet been trained on AI4Bharat Aksharantar in Google Colab.

## 3. Planned Repairs

1. Add real attention-weight extraction (`return_attention` + `decode_with_attention`) to `transformer.py` and `decoding.py` without changing model predictions.
2. Add `backend/data/export_model.py` and `backend/app/models/manifest.py` with SHA-256 checksums, version metadata, reload verification, and test inference.
3. Harden `backend/app/core/config.py` (`MODEL_DIR` / `MODELS_DIR`) and `backend/app/services/model_registry.py` (relative error paths + manifest validation).
4. Add `GET /api/attention` and `POST /api/attention` endpoints returning real encoder self-attention, decoder masked self-attention, encoder–decoder cross-attention, causal mask, and positional encoding values.
5. Update `training/TranslitAI_Tamil_Training.ipynb` with the exact requested hyperparameters (`d_model=128`, `n_heads=4`, `layers=3/3`, `d_ff=512`, `batch=128`, `lr=5e-4`, `epochs=10`, `MAX_TRAIN_SAMPLES=200_000`), manifest export, reload verification, and all test words.
6. Add the `Transformer Lab` page (`/lab`) to the React frontend preserving the existing design.
7. Expand pytest coverage, rebuild frontend, restart live backend/frontend, update docs, and produce `docs/final_verification_report.md`.
