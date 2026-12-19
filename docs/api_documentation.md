# TranslitAI API Documentation

Base URL (local): `http://localhost:8000`  
Interactive Swagger UI: `http://localhost:8000/docs`

## Endpoints

### `GET /api/health`
Returns backend health, whether a trained model is loaded, operational languages, and inference device.

### `GET /api/languages`
Lists all supported/planned Indian languages with real operational status (`operational`, `awaiting_model`, or `coming_soon`).

### `GET /api/model-info`
Returns loaded Transformer architecture metadata (`total_parameters`, `d_model`, `n_heads`, layers, vocab sizes, device), or `available: false` with missing artifact names when untrained.

### `GET /api/evaluation`
Returns actual held-out test metrics from `models/evaluation.json` and optional loss curves from `models/training_history.json`. Returns `available: false` if not yet evaluated.

### `POST /api/transliterate`
Request body:
```json
{
  "text": "vanakkam",
  "target_language": "ta",
  "decoding_method": "beam",
  "beam_size": 4
}
```
Responses:
- `200 OK`: Returns `original_text`, `transliterated_text`, `target_language`, `decoding_method`, `beam_size`, `inference_time_ms`.
- `400 Bad Request`: Input exceeds `MAX_INPUT_LENGTH`.
- `422 Unprocessable Entity`: Empty/invalid input or unsupported/coming-soon language.
- `503 Service Unavailable`: Trained model artifacts are not yet loaded.

### `POST /api/transliterate/batch`
Request body:
```json
{
  "texts": ["vanakkam", "nandri", "guru"],
  "target_language": "ta",
  "decoding_method": "greedy"
}
```
Returns per-item results and `total_inference_time_ms`.

### `GET /api/attention` & `POST /api/attention`
Extracts **real** attention weights from the loaded custom Transformer during greedy decoding (no change to predictions).

Query (`GET`): `/api/attention?text=vanakkam&target_language=ta`  
Body (`POST`):
```json
{
  "text": "vanakkam",
  "target_language": "ta"
}
```
Returns:
- `original_text`, `transliterated_text`
- `source_tokens`, `target_tokens`
- `encoder_self_attention` (`[layer][head][src][src]`)
- `decoder_self_attention` (`[layer][head][tgt_in][tgt_in]`)
- `cross_attention` (`[layer][head][tgt_in][src]`)
- `causal_mask` (`[tgt_in][tgt_in]`)
- `positional_encoding` (`[src][min(d_model, 16)]`)
- `inference_time_ms`

Returns `503 Service Unavailable` when trained artifacts are missing.
