# TranslitAI Google Colab Training Guide

## Step 1: Open the Notebook in Colab
1. Upload `training/TranslitAI_Tamil_Training.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime → Change runtime type → Hardware accelerator → T4 GPU** (or better).

## Step 2: Run Sections 1–5
- **Section 1**: Verifies Python, PyTorch, and GPU availability.
- **Section 2**: Mounts Google Drive and creates `/MyDrive/TranslitAI/` subdirectories.
- **Section 3**: Automatically downloads `tam.zip` from `ai4bharat/Aksharantar`, verifies CRC, extracts safely, inspects actual files/formats, and auto-detects Romanized source and Tamil target columns.
- **Section 4**: Cleans, NFC-normalizes, deduplicates, prevents train/valid/test leakage, and builds the character vocabulary. Defaults to `MAX_TRAIN_SAMPLES = 200_000` (set to `None` to train on the entire split).
- **Section 5**: Defines the exact same Transformer, tokenizer, and decoding code used by the FastAPI backend.

## Step 3: Train & Monitor (Sections 6–7)
- Uses AMP mixed precision on CUDA, AdamW with warmup + cosine decay, gradient clipping, label smoothing, early stopping, and automatic checkpoint saving to Google Drive after every epoch.
- If Colab disconnects, simply re-run from the top with `RESUME_FROM_CHECKPOINT = True` to resume from `checkpoint_latest.pt`.

## Step 4: Test & Evaluate (Sections 8–9)
- Runs real inference on sample inputs (`vanakkam`, `nandri`, `epdi iruka`, `saptiya`, `en peyar guru`).
- Evaluates on the held-out test split and computes CER, Word-level accuracy (not `1 - CER`), Exact-match accuracy, and average inference time.

## Step 5: Export Artifacts to Local Project (Section 10)
Download these files from Google Drive `/MyDrive/TranslitAI/models/` into your local `models/` directory:
- `tamil_transformer.pt`
- `vocab.json`
- `model_config.json`
- `evaluation.json`
- `training_history.json` (optional, enables loss curve chart in Evaluation page)

Restart the FastAPI backend. Tamil will automatically flip from **Awaiting Model** to **Operational**.
