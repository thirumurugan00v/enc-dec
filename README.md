# TranslitAI — Custom Encoder–Decoder Transformer for Indian Language Transliteration

TranslitAI is a full-stack neural transliteration platform that converts Romanized text (e.g., `vanakkam`, `epdi iruka`) into native Indian-language scripts (`வணக்கம்`, `எப்படி இருக்க`) while preserving pronunciation.

It is powered by a **custom character-level PyTorch Encoder–Decoder Transformer** trained on the official **AI4Bharat Aksharantar** dataset. There are **no hardcoded dictionaries, no rule-based transliteration, no external APIs, and no fabricated predictions**.

## Project Structure

```
.
├── frontend/                  # React + Vite + TypeScript + Tailwind CSS UI
├── backend/
│   ├── app/
│   │   ├── api/               # FastAPI route handlers
│   │   ├── core/              # Settings & logging
│   │   ├── models/            # Custom Transformer, tokenizer, greedy & beam decoding
│   │   ├── schemas/           # Pydantic request/response schemas
│   │   ├── services/          # Model registry, language registry, inference service
│   │   └── utils/             # Unicode text helpers & exact CER/accuracy metrics
│   ├── data/                  # Aksharantar downloader, inspector & preprocessor
│   ├── tests/                 # Pytest unit & API integration tests
│   └── requirements.txt
├── training/
│   └── TranslitAI_Tamil_Training.ipynb  # Complete 10-section Colab GPU notebook
├── datasets/                  # raw/ & processed/ (gitignored)
├── models/                    # Trained model artifacts exported from Colab (gitignored)
├── docs/                      # Architecture, training guide & API docs
├── .env.example
└── .gitignore
```

## Windows Local Setup

### 1. Backend Setup
```powershell
python -m venv backend\.venv
backend\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

Start the FastAPI backend:
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --reload --host 0.0.0.0 --port 8000
```
API docs: http://localhost:8000/docs

### 2. Frontend Setup
In a new terminal:
```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```
App UI: http://localhost:5173

### 3. Run Automated Tests
```powershell
cd backend
.\.venv\Scripts\pytest.exe -v
```

### 4. Dataset Pipeline (Optional Local Verification)
```powershell
cd backend
.\.venv\Scripts\python.exe data\download_dataset.py
.\.venv\Scripts\python.exe data\preprocess_dataset.py --max-train-samples 200000
```
> Note: Full model training is designed to run on **Google Colab GPU** using `training/TranslitAI_Tamil_Training.ipynb`.

## Integrating Trained Artifacts from Google Colab
1. Open `training/TranslitAI_Tamil_Training.ipynb` in Google Colab (T4 GPU runtime).
2. Run all 10 sections. Artifacts are saved to Google Drive under `TranslitAI/models/`.
3. Copy these files into the local `models/` directory:
   - `tamil_transformer.pt`
   - `vocab.json`
   - `model_config.json`
   - `evaluation.json`
   - `training_history.json` (optional)
4. Restart FastAPI. Tamil automatically changes from **Awaiting Model** to **Operational**.

## Deployment Preparation
- **Frontend (Vercel / Netlify)**:
  - Root directory: `frontend`
  - Build command: `npm run build`
  - Output directory: `dist`
  - Env var: `VITE_API_BASE_URL=https://<your-backend-url>`
- **Backend (Render / Railway / Cloud VM)**:
  - Root directory: `backend`
  - Build command: `pip install -r requirements.txt`
  - Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
  - Env vars: `CORS_ORIGINS=https://<your-frontend-url>`, `MODELS_DIR=models`, `MODEL_DEVICE=cpu`
  - **Model artifact hosting**: Do not commit `.pt` checkpoints to GitHub. Download them securely at deploy/startup from Hugging Face Hub private repo, S3/R2, or a persistent mounted disk into `models/`.

## Documentation
- [Project Audit Report](docs/project_audit.md)
- [Architecture Overview](docs/architecture.md)
- [Google Colab Training Guide](docs/training_guide.md)
- [Model Integration & Export Guide](docs/model_integration.md)
- [API Documentation](docs/api_documentation.md)
- [Final Verification Report](docs/final_verification_report.md)
