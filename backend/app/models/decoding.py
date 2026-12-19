"""Greedy and beam search decoding for the Encoder–Decoder Transformer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .transformer import EncoderDecoderTransformer, create_src_padding_mask, create_tgt_mask


def greedy_decode(
    model: EncoderDecoderTransformer,
    src: torch.Tensor,
    src_pad_id: int = 0,
    sos_id: int = 1,
    eos_id: int = 2,
    max_len: int | None = None,
    device: torch.device | str | None = None,
) -> list[list[int]]:
    """Run batched greedy autoregressive decoding.

    Args:
        model: Trained EncoderDecoderTransformer in eval mode.
        src: Source token IDs of shape [batch, src_len].
        max_len: Maximum generated sequence length (including SOS/EOS).

    Returns:
        List of generated token ID lists (one per item in batch, including SOS).
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    limit = max_len if max_len is not None else model.config.max_seq_len
    limit = min(limit, model.config.max_seq_len)

    if src.dim() == 1:
        src = src.unsqueeze(0)
    src = src.to(device)
    batch_size = src.size(0)
    if batch_size == 0:
        return []

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            src_mask = create_src_padding_mask(src, src_pad_id)
            memory = model.encode(src, src_mask=src_mask)

            generated = torch.full((batch_size, 1), sos_id, dtype=torch.long, device=device)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

            for _ in range(max(0, limit - 1)):
                tgt_mask = create_tgt_mask(generated, src_pad_id)
                logits = model.decode(generated, memory=memory, tgt_mask=tgt_mask, src_mask=src_mask)
                next_tokens = torch.argmax(logits[:, -1, :], dim=-1)  # [batch]
                # Keep emitting PAD for sequences that already reached EOS
                next_tokens = torch.where(
                    finished,
                    torch.full_like(next_tokens, src_pad_id),
                    next_tokens,
                )
                generated = torch.cat([generated, next_tokens.unsqueeze(1)], dim=1)
                finished = finished | (next_tokens == eos_id)
                if bool(finished.all()):
                    break

            results = generated.cpu().tolist()
    finally:
        if was_training:
            model.train()

    return results


def _length_penalty_factor(length: int, alpha: float) -> float:
    if alpha <= 0.0:
        return 1.0
    return ((5.0 + float(length)) / 6.0) ** alpha


def beam_search_decode(
    model: EncoderDecoderTransformer,
    src: torch.Tensor,
    src_pad_id: int = 0,
    sos_id: int = 1,
    eos_id: int = 2,
    max_len: int | None = None,
    beam_size: int = 4,
    length_penalty: float = 0.6,
    device: torch.device | str | None = None,
) -> list[list[int]]:
    """Run beam search decoding for each sequence in a batch.

    Args:
        model: Trained EncoderDecoderTransformer in eval mode.
        src: Source token IDs of shape [batch, src_len] or [src_len].
        beam_size: Number of beams to keep at each step (>= 1).
        length_penalty: Google NMT length penalty exponent (0.0 disables).

    Returns:
        List of best token ID sequences (one per item in batch).
    """
    if beam_size < 1:
        raise ValueError(f"beam_size must be >= 1, got {beam_size}.")
    if beam_size == 1:
        return greedy_decode(
            model,
            src,
            src_pad_id=src_pad_id,
            sos_id=sos_id,
            eos_id=eos_id,
            max_len=max_len,
            device=device,
        )

    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    limit = max_len if max_len is not None else model.config.max_seq_len
    limit = min(limit, model.config.max_seq_len)

    if src.dim() == 1:
        src = src.unsqueeze(0)
    src = src.to(device)
    if src.size(0) == 0:
        return []

    was_training = model.training
    model.eval()
    results: list[list[int]] = []

    try:
        with torch.inference_mode():
            for idx in range(src.size(0)):
                single_src = src[idx : idx + 1]  # [1, S]
                src_mask = create_src_padding_mask(single_src, src_pad_id)
                memory = model.encode(single_src, src_mask=src_mask)

                # Each beam is (token_ids, cumulative_log_prob, is_finished)
                beams: list[tuple[list[int], float, bool]] = [([sos_id], 0.0, False)]

                for _ in range(max(0, limit - 1)):
                    active_indices = [i for i, (_, _, done) in enumerate(beams) if not done]
                    if not active_indices:
                        break

                    # Batch-evaluate all active beams against cached encoder memory
                    active_seqs = torch.tensor(
                        [beams[i][0] for i in active_indices],
                        dtype=torch.long,
                        device=device,
                    )
                    n_active = active_seqs.size(0)
                    expanded_memory = memory.expand(n_active, -1, -1)
                    expanded_src_mask = src_mask.expand(n_active, -1, -1, -1)
                    tgt_mask = create_tgt_mask(active_seqs, src_pad_id)

                    logits = model.decode(
                        active_seqs,
                        memory=expanded_memory,
                        tgt_mask=tgt_mask,
                        src_mask=expanded_src_mask,
                    )
                    log_probs = F.log_softmax(logits[:, -1, :], dim=-1)  # [n_active, vocab]

                    # Keep already-finished beams untouched
                    candidates: list[tuple[list[int], float, bool]] = [
                        b for b in beams if b[2]
                    ]

                    k = min(beam_size, log_probs.size(-1))
                    top_log_probs, top_token_ids = torch.topk(log_probs, k=k, dim=-1)

                    for row_idx, beam_idx in enumerate(active_indices):
                        seq, score, _ = beams[beam_idx]
                        for rank in range(k):
                            next_tok = int(top_token_ids[row_idx, rank].item())
                            next_score = score + float(top_log_probs[row_idx, rank].item())
                            candidates.append((seq + [next_tok], next_score, next_tok == eos_id))

                    # Rank candidates by length-normalized log probability
                    candidates.sort(
                        key=lambda item: item[1]
                        / _length_penalty_factor(max(1, len(item[0]) - 1), length_penalty),
                        reverse=True,
                    )
                    beams = candidates[:beam_size]

                best_seq = beams[0][0]
                results.append(best_seq)
    finally:
        if was_training:
            model.train()

    return results


def decode_with_attention(
    model: EncoderDecoderTransformer,
    src: torch.Tensor,
    src_pad_id: int = 0,
    sos_id: int = 1,
    eos_id: int = 2,
    max_len: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[list[int], dict[str, list[torch.Tensor]]]:
    """Run single-sequence greedy decoding and extract exact attention matrices.

    Runs one final teacher-forced decoder pass over the generated sequence so
    that encoder_self_attention, decoder_self_attention, and cross_attention
    share clean, aligned [n_heads, q_len, k_len] tensors without altering predictions.
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)

    if src.dim() == 1:
        src = src.unsqueeze(0)
    if src.size(0) != 1:
        raise ValueError(
            f"decode_with_attention expects a single sequence (batch_size=1), got {src.size(0)}."
        )

    limit = max_len if max_len is not None else model.config.max_seq_len
    limit = min(limit, model.config.max_seq_len)
    src = src.to(device)

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            # Step 1: exact greedy generation
            generated_list = greedy_decode(
                model=model,
                src=src,
                src_pad_id=src_pad_id,
                sos_id=sos_id,
                eos_id=eos_id,
                max_len=limit,
                device=device,
            )[0]

            # Step 2: aligned forward pass with return_attention=True
            src_mask = create_src_padding_mask(src, src_pad_id)
            memory, enc_attns = model.encode(src, src_mask=src_mask, return_attention=True)

            # Decoder input excludes final token if len > 1, matching autoregressive steps
            tgt_ids = generated_list[:-1] if len(generated_list) > 1 else generated_list
            tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long, device=device)
            tgt_mask = create_tgt_mask(tgt_tensor, src_pad_id)
            _, dec_self_attns, cross_attns = model.decode(
                tgt_tensor,
                memory=memory,
                tgt_mask=tgt_mask,
                src_mask=src_mask,
                return_attention=True,
            )

            attentions = {
                "encoder_self_attention": [t[0].cpu() for t in enc_attns],
                "decoder_self_attention": [t[0].cpu() for t in dec_self_attns],
                "cross_attention": [t[0].cpu() for t in cross_attns],
            }
    finally:
        if was_training:
            model.train()

    return generated_list, attentions
