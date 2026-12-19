import { useCallback, useEffect, useState } from "react";
import { ApiError, translitApi } from "../services/api";
import type { HealthResponse } from "../types/api";

export function useSystemStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await translitApi.getHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setError(
        err instanceof ApiError
          ? err.message
          : "Unable to reach backend status endpoint."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return { health, loading, error, refresh };
}
