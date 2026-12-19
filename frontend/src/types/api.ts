export type DecodingMethod = "greedy" | "beam";

export interface HealthResponse {
  status: "ok";
  app_name: string;
  model_loaded: boolean;
  operational_languages: string[];
  device: string | null;
  message: string;
}

export interface LanguageInfo {
  code: string;
  name: string;
  native_name: string;
  script: string;
  operational: boolean;
  status: "operational" | "awaiting_model" | "coming_soon";
  description: string;
}

export interface LanguagesResponse {
  languages: LanguageInfo[];
  operational_count: number;
}

export interface TransliterateRequest {
  text: string;
  target_language: string;
  decoding_method: DecodingMethod;
  beam_size?: number;
}

export interface TransliterateResponse {
  original_text: string;
  transliterated_text: string;
  target_language: string;
  decoding_method: DecodingMethod;
  beam_size: number | null;
  inference_time_ms: number;
}

export interface BatchTransliterateResponse {
  results: TransliterateResponse[];
  target_language: string;
  decoding_method: DecodingMethod;
  total_inference_time_ms: number;
}

export interface ModelInfoResponse {
  available: boolean;
  language: string;
  architecture: string;
  message: string;
  total_parameters: number | null;
  trainable_parameters: number | null;
  d_model: number | null;
  n_heads: number | null;
  num_encoder_layers: number | null;
  num_decoder_layers: number | null;
  d_ff: number | null;
  dropout: number | null;
  max_seq_len: number | null;
  src_vocab_size: number | null;
  tgt_vocab_size: number | null;
  device: string | null;
  training_info: Record<string, unknown> | null;
  missing_artifacts: string[];
}

export interface EvaluationMetricsPayload {
  num_samples?: number;
  cer?: number;
  word_accuracy?: number;
  exact_match_accuracy?: number;
  avg_inference_time_ms?: number | null;
  decoding_method?: string;
  dataset_split?: string;
  evaluated_at?: string;
  [key: string]: unknown;
}

export interface TrainingHistoryPayload {
  epochs?: number[];
  train_loss?: number[];
  val_loss?: number[];
  learning_rates?: number[];
  [key: string]: unknown;
}

export interface EvaluationResponse {
  available: boolean;
  language: string;
  message: string;
  metrics: EvaluationMetricsPayload | null;
  training_history: TrainingHistoryPayload | null;
}

export interface AttentionResponse {
  original_text: string;
  transliterated_text: string;
  target_language: string;
  source_tokens: string[];
  target_tokens: string[];
  num_encoder_layers: number;
  num_decoder_layers: number;
  num_heads: number;
  d_model: number;
  encoder_self_attention: number[][][][];
  decoder_self_attention: number[][][][];
  cross_attention: number[][][][];
  causal_mask: number[][];
  positional_encoding: number[][];
  inference_time_ms: number;
}
