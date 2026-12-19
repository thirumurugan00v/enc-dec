# TranslitAI Architecture Overview

## High-Level System Design

TranslitAI uses a two-environment workflow separating heavy GPU training from lightweight serving:

- **Environment A (Local / Production Hosting)**: FastAPI inference backend, React/Vite/TypeScript frontend, shared PyTorch Transformer definition, automated dataset scripts, and unit tests.
- **Environment B (Google Colab GPU)**: Downloads AI4Bharat Aksharantar Tamil directly, preprocesses with leakage prevention, trains the custom Encoder–Decoder Transformer with AMP + checkpointing + early stopping, evaluates on the held-out test set, and exports artifacts.

## Model Architecture (`backend/app/models/`)

1. **Character-Level Tokenizer (`tokenizer.py`)**:
   - Reserved tokens: `<pad>` (0), `<sos>` (1), `<eos>` (2), `<unk>` (3).
   - Separate source (Romanized) and target (Tamil) vocabularies fitted strictly on the training split.
   - Unicode NFC normalization on both source and target (essential for Tamil vowel sign composition).
2. **Encoder–Decoder Transformer (`transformer.py`)**:
   - Token embeddings scaled by √d_model + sinusoidal positional encoding.
   - **Encoder stack**: Pre-LN multi-head self-attention + GELU feed-forward network + residual connections + source padding mask.
   - **Decoder stack**: Pre-LN masked multi-head self-attention (causal + padding mask) + encoder–decoder cross-attention + GELU feed-forward network + residual connections.
   - Linear output projection to `tgt_vocab_size`.
   - Default Colab configuration: `d_model=256`, `n_heads=8`, `num_encoder_layers=4`, `num_decoder_layers=4`, `d_ff=1024`, `dropout=0.1`, `max_seq_len=128`.
3. **Decoding (`decoding.py`)**:
   - **Greedy decoding**: Batched autoregressive argmax with cached encoder memory and early EOS termination.
   - **Beam search decoding**: Active-beam batched expansion with length penalty normalization.
4. **Weights-Only Safe Checkpoints**:
   - Final model weights are saved as a pure tensor `state_dict` (`tamil_transformer.pt`) so inference loads safely with `torch.load(..., weights_only=True)`.
   - Vocabulary (`vocab.json`), architecture config (`model_config.json`), metrics (`evaluation.json`), and loss curves (`training_history.json`) live alongside the weights.

## Inference Flow

```
React Frontend -> POST /api/transliterate -> FastAPI Validation
  -> TransliterationService (splits words & preserves punctuation verbatim)
  -> Loaded PyTorch EncoderDecoderTransformer (cached once at startup)
  -> greedy_decode / beam_search_decode (torch.inference_mode())
  -> Unicode NFC join -> JSON response with actual inference_time_ms
```

If trained artifacts are missing from `models/`, the API returns HTTP `503 Service Unavailable` with explicit instructions — never fabricated outputs.
