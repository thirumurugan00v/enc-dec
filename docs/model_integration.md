# TranslitAI Model Integration Guide

## Required Artifacts

Place these files exported from Google Colab inside the project-relative `models/` directory (or the path specified by `MODEL_DIR` / `MODELS_DIR`):

- `tamil_transformer.pt` — weights-only PyTorch `state_dict` (loaded with `weights_only=True`)
- `vocab.json` — exact source and target character vocabularies fitted during training
- `model_config.json` — complete Transformer architecture hyperparameters
- `evaluation.json` — actual measured held-out test metrics (`cer`, `word_accuracy`, `exact_match_accuracy`, `avg_inference_time_ms`)
- `manifest.json` — SHA-256 checksums and version fingerprint locking all artifacts together
- `training_history.json` *(optional)* — epoch loss curves for the Evaluation page chart

## Validated Export Command (Local)

If you downloaded raw outputs from Colab and want to verify, bundle, and generate `manifest.json`:

```powershell
cd backend
.\.venv\Scripts\python.exe data\export_model.py `
  --checkpoint ..\colab_outputs\best_tamil_transformer.pt `
  --vocab ..\colab_outputs\vocab.json `
  --config ..\colab_outputs\model_config.json `
  --evaluation ..\colab_outputs\evaluation.json `
  --history ..\colab_outputs\training_history.json `
  --output-dir ..\models `
  --version 1.0.0
```

The script verifies:
1. All required files exist.
2. Vocab sizes in `vocab.json` match `model_config.json`.
3. `manifest.json` SHA-256 checksums match every exported file.
4. Reloading succeeds with `weights_only=True`.
5. A real smoke-test inference runs on `vanakkam`.

## Verifying Integration

1. Restart FastAPI:
   ```powershell
   cd backend
   .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
   ```
2. Check health status:
   - `GET http://127.0.0.1:8000/api/health` → `"model_loaded": true`, `"operational_languages": ["ta"]`
3. Open the React UI:
   - Navbar badge changes from **Awaiting Model** to **Model Ready**.
   - **Studio** produces real Tamil neural predictions.
   - **Evaluation** shows real CER, word accuracy, exact-match accuracy, and loss chart.
   - **Transformer Lab (`/lab`)** displays real encoder self-attention, decoder masked self-attention, and cross-attention heatmaps.

## Integrity Protection

If any artifact is swapped or corrupted so its SHA-256 checksum no longer matches `manifest.json`, `ModelRegistry` **refuses to load** the mismatched bundle and logs the exact error instead of serving corrupted predictions.
