import type {
  AttentionResponse,
  BatchTransliterateResponse,
  DecodingMethod,
  EvaluationResponse,
  HealthResponse,
  LanguagesResponse,
  ModelInfoResponse,
  TransliterateRequest,
  TransliterateResponse,
} from "../types/api";

const ENV_BASE_URL = import.meta.env.VITE_API_BASE_URL?.trim();
const RAW_BASE_URL =
  ENV_BASE_URL !== undefined && ENV_BASE_URL !== ""
    ? ENV_BASE_URL
    : import.meta.env.PROD
      ? ""
      : "http://localhost:8000";

export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, "");

export class ApiError extends Error {
  status: number;
  kind: "network" | "model_unavailable" | "validation" | "server";

  constructor(
    message: string,
    status: number,
    kind: "network" | "model_unavailable" | "validation" | "server"
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.kind = kind;
  }
}

async function requestJson<T>(
  path: string,
  options?: RequestInit
): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;

  try {
    response = await fetch(url, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        ...(options?.headers ?? {}),
      },
    });
  } catch {
    throw new ApiError(
      `Unable to connect to the TranslitAI backend at ${API_BASE_URL}. Make sure FastAPI is running.`,
      0,
      "network"
    );
  }

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`;
    try {
      const payload = (await response.json()) as { detail?: unknown };
      if (typeof payload?.detail === "string") {
        detail = payload.detail;
      } else if (Array.isArray(payload?.detail) && payload.detail.length > 0) {
        const first = payload.detail[0] as { msg?: string };
        if (first?.msg) {
          detail = first.msg;
        }
      }
    } catch {
      // Keep fallback message
    }

    const kind =
      response.status === 503
        ? "model_unavailable"
        : response.status === 400 || response.status === 422
          ? "validation"
          : "server";

    throw new ApiError(detail, response.status, kind);
  }

  return (await response.json()) as T;
}

export const translitApi = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/api/health");
  },

  getLanguages(): Promise<LanguagesResponse> {
    return requestJson<LanguagesResponse>("/api/languages");
  },

  getModelInfo(): Promise<ModelInfoResponse> {
    return requestJson<ModelInfoResponse>("/api/model-info");
  },

  getEvaluation(): Promise<EvaluationResponse> {
    return requestJson<EvaluationResponse>("/api/evaluation");
  },

  transliterate(payload: TransliterateRequest): Promise<TransliterateResponse> {
    return requestJson<TransliterateResponse>("/api/transliterate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  transliterateBatch(
    texts: string[],
    target_language: string,
    decoding_method: DecodingMethod,
    beam_size?: number
  ): Promise<BatchTransliterateResponse> {
    return requestJson<BatchTransliterateResponse>("/api/transliterate/batch", {
      method: "POST",
      body: JSON.stringify({
        texts,
        target_language,
        decoding_method,
        beam_size,
      }),
    });
  },

  getAttention(
    text: string,
    target_language: string = "ta"
  ): Promise<AttentionResponse> {
    const params = new URLSearchParams({ text, target_language });
    return requestJson<AttentionResponse>(`/api/attention?${params.toString()}`);
  },
};
