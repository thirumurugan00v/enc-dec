"""Per-language held-out test set evaluation for the multilingual Transformer."""

from __future__ import annotations

import time
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from app.models import CharacterTokenizer, EncoderDecoderTransformer, greedy_decode
from app.utils.metrics import compute_transliteration_metrics
from training.config import MULTILINGUAL_SPECS
from training.dataset_loader import MultilingualTransliterationDataset, make_collate_fn


def evaluate_multilingual_model(
    model: EncoderDecoderTransformer,
    tokenizer: CharacterTokenizer,
    test_by_lang: dict[str, list[tuple[str, str]]],
    max_seq_len: int = 64,
    eval_samples_per_lang: int = 250,
    batch_size: int = 64,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate CER, word accuracy, exact-match accuracy, and latency per language."""
    torch_device = torch.device(device)
    model.eval()
    model.to(torch_device)

    per_language: dict[str, dict[str, Any]] = {}
    all_preds: list[str] = []
    all_refs: list[str] = []
    total_time_ms = 0.0
    total_samples = 0
    spec_map = {s.code: s for s in MULTILINGUAL_SPECS}

    for lang_code, pairs in sorted(test_by_lang.items()):
        subset = pairs[:eval_samples_per_lang] if eval_samples_per_lang else pairs
        if not subset:
            continue
        items = [(lang_code, src, tgt) for src, tgt in subset]
        loader = DataLoader(
            MultilingualTransliterationDataset(items, tokenizer, max_seq_len=max_seq_len),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=make_collate_fn(tokenizer.pad_id),
        )
        sos_id = tokenizer.tgt_lang_token_id(lang_code)
        preds: list[str] = []
        refs = [tgt for _, tgt in subset]

        t0 = time.perf_counter()
        for src_batch, _ in tqdm(loader, desc=f"Eval {lang_code}", leave=False):
            pred_batch = greedy_decode(
                model=model,
                src=src_batch,
                src_pad_id=tokenizer.pad_id,
                sos_id=sos_id,
                eos_id=tokenizer.eos_id,
                max_len=max_seq_len,
                device=torch_device,
            )
            for p_ids in pred_batch:
                preds.append(tokenizer.decode_target(p_ids, strip_special=True))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = elapsed_ms / max(1, len(subset))

        summary = compute_transliteration_metrics(preds, refs, avg_inference_time_ms=avg_ms)
        lang_dict = summary.to_dict()
        lang_dict["name"] = spec_map[lang_code].name if lang_code in spec_map else lang_code
        lang_dict["sample_predictions"] = [
            {"input": subset[i][0], "reference": refs[i], "prediction": preds[i]}
            for i in range(min(5, len(subset)))
        ]
        per_language[lang_code] = lang_dict

        all_preds.extend(preds)
        all_refs.extend(refs)
        total_time_ms += elapsed_ms
        total_samples += len(subset)

        print(
            f"[EVAL] {lang_code} ({lang_dict['name']:10s}) | "
            f"n={len(subset):3d} | CER={summary.cer*100:5.2f}% | "
            f"Exact={summary.exact_match_accuracy*100:5.2f}% | "
            f"WordAcc={summary.word_accuracy*100:5.2f}% | "
            f"latency={avg_ms:.2f} ms",
            flush=True,
        )

    overall_avg_ms = total_time_ms / max(1, total_samples)
    overall = compute_transliteration_metrics(all_preds, all_refs, avg_inference_time_ms=overall_avg_ms)
    result = overall.to_dict()
    result["decoding_method"] = "greedy"
    result["dataset_split"] = "test"
    result["per_language"] = per_language
    return result
