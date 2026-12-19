"""REST API routes for TranslitAI."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from app.schemas.transliteration import (
    AttentionRequest,
    AttentionResponse,
    BatchTransliterateRequest,
    BatchTransliterateResponse,
    EvaluationResponse,
    HealthResponse,
    LanguageInfo,
    LanguagesResponse,
    ModelInfoResponse,
    TransliterateRequest,
    TransliterateResponse,
)
from app.services.language_registry import LANGUAGE_CATALOG
from app.services.model_registry import ModelRegistry
from app.services.transliteration_service import (
    InputValidationError,
    ModelUnavailableError,
    TransliterationService,
    UnsupportedLanguageError,
)

router = APIRouter(prefix="/api", tags=["TranslitAI"])


def _get_registry(request: Request) -> ModelRegistry:
    return request.app.state.model_registry


def _get_service(request: Request) -> TransliterationService:
    return request.app.state.transliteration_service


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    registry = _get_registry(request)
    operational = registry.operational_languages()
    model_loaded = len(operational) > 0
    if model_loaded:
        message = f"TranslitAI API is running with loaded model(s): {', '.join(operational)}."
    else:
        message = (
            "TranslitAI API is running, but no trained model artifacts are currently loaded. "
            "Train the Tamil Transformer in Google Colab and place the exported artifacts in models/."
        )
    return HealthResponse(
        status="ok",
        app_name=request.app.state.settings.app_name,
        model_loaded=model_loaded,
        operational_languages=operational,
        device=str(registry.device),
        message=message,
    )


@router.get("/languages", response_model=LanguagesResponse)
def list_languages(request: Request) -> LanguagesResponse:
    registry = _get_registry(request)
    items: list[LanguageInfo] = []
    operational_count = 0

    for spec in LANGUAGE_CATALOG:
        is_op = registry.is_operational(spec.code)
        if is_op:
            lang_status = "operational"
            operational_count += 1
        elif spec.code == "ta":
            lang_status = "awaiting_model"
        else:
            lang_status = "coming_soon"

        items.append(
            LanguageInfo(
                code=spec.code,
                name=spec.name,
                native_name=spec.native_name,
                script=spec.script,
                operational=is_op,
                status=lang_status,
                description=spec.description,
            )
        )

    return LanguagesResponse(languages=items, operational_count=operational_count)


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info(request: Request) -> ModelInfoResponse:
    registry = _get_registry(request)
    operational = registry.operational_languages()
    bundle = registry.get_bundle("ta") or (
        registry.get_bundle(operational[0]) if operational else None
    )
    if bundle is None:
        return ModelInfoResponse(
            available=False,
            language="ta",
            architecture="Custom PyTorch Character-Level Encoder–Decoder Transformer",
            message=registry.get_load_error("ta")
            or "Model artifacts are not yet loaded.",
            device=str(registry.device),
            missing_artifacts=registry.get_missing_artifacts("ta"),
        )

    training_info = None
    if bundle.evaluation and isinstance(bundle.evaluation, dict):
        training_info = bundle.evaluation.get("training_info")

    arch_label = (
        "Custom PyTorch Multilingual Character-Level Encoder–Decoder Transformer"
        if registry.is_multilingual()
        else "Custom PyTorch Character-Level Encoder–Decoder Transformer"
    )
    lang_label = "multilingual" if registry.is_multilingual() else bundle.language

    return ModelInfoResponse(
        available=True,
        language=lang_label,
        architecture=arch_label,
        message=(
            f"Loaded multilingual Transformer covering {len(operational)} language(s): "
            f"{', '.join(operational)}."
            if registry.is_multilingual()
            else "Trained Tamil Transformer model is loaded and ready for inference."
        ),
        total_parameters=bundle.total_parameters,
        trainable_parameters=bundle.trainable_parameters,
        d_model=bundle.config.d_model,
        n_heads=bundle.config.n_heads,
        num_encoder_layers=bundle.config.num_encoder_layers,
        num_decoder_layers=bundle.config.num_decoder_layers,
        d_ff=bundle.config.d_ff,
        dropout=bundle.config.dropout,
        max_seq_len=bundle.config.max_seq_len,
        src_vocab_size=bundle.config.src_vocab_size,
        tgt_vocab_size=bundle.config.tgt_vocab_size,
        device=str(bundle.device),
        training_info=training_info,
        missing_artifacts=[],
    )


@router.get("/evaluation", response_model=EvaluationResponse)
def get_evaluation(request: Request) -> EvaluationResponse:
    registry = _get_registry(request)
    evaluation = registry.get_evaluation("ta")
    history = registry.get_training_history("ta")

    if evaluation is None:
        return EvaluationResponse(
            available=False,
            language="ta",
            message=(
                "No evaluation results found. Train and evaluate the Tamil Transformer "
                "in Google Colab, then place evaluation.json (and optional training_history.json) "
                "inside models/."
            ),
            metrics=None,
            training_history=history,
        )

    return EvaluationResponse(
        available=True,
        language="ta",
        message="Loaded held-out test evaluation metrics from models/evaluation.json.",
        metrics=evaluation,
        training_history=history,
    )


@router.post("/transliterate", response_model=TransliterateResponse)
def transliterate(payload: TransliterateRequest, request: Request) -> TransliterateResponse:
    service = _get_service(request)
    try:
        return service.transliterate(
            text=payload.text,
            target_language=payload.target_language,
            decoding_method=payload.decoding_method,
            beam_size=payload.beam_size,
        )
    except InputValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except UnsupportedLanguageError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.post("/transliterate/batch", response_model=BatchTransliterateResponse)
def transliterate_batch(
    payload: BatchTransliterateRequest, request: Request
) -> BatchTransliterateResponse:
    service = _get_service(request)
    try:
        results, lang_code, total_ms = service.transliterate_batch(
            texts=payload.texts,
            target_language=payload.target_language,
            decoding_method=payload.decoding_method,
            beam_size=payload.beam_size,
        )
        return BatchTransliterateResponse(
            results=results,
            target_language=lang_code,
            decoding_method=payload.decoding_method,
            total_inference_time_ms=total_ms,
        )
    except InputValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except UnsupportedLanguageError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get("/attention", response_model=AttentionResponse)
def get_attention(
    request: Request,
    text: str = Query(..., min_length=1, max_length=120, description="Romanized text to inspect."),
    target_language: str = Query(default="ta", min_length=2, max_length=20),
) -> AttentionResponse:
    service = _get_service(request)
    try:
        return service.extract_attention(text=text, target_language=target_language)
    except InputValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except UnsupportedLanguageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc


@router.post("/attention", response_model=AttentionResponse)
def post_attention(payload: AttentionRequest, request: Request) -> AttentionResponse:
    service = _get_service(request)
    try:
        return service.extract_attention(
            text=payload.text, target_language=payload.target_language
        )
    except InputValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except UnsupportedLanguageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
