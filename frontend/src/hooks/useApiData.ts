import { useCallback, useEffect, useState } from "react";
import type { DependencyList } from "react";

export function useApiData<T>(
  load: () => Promise<T>,
  dependencies: DependencyList,
) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [reloadKey, setReloadKey] = useState(0);
  const loader = useCallback(load, dependencies);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    void loader()
      .then((result) => {
        if (active) setData(result);
      })
      .catch((reason: unknown) => {
        if (active) {
          setError(
            reason instanceof Error ? reason.message : "Unable to load data.",
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [loader, reloadKey]);

  const refresh = useCallback(() => setReloadKey((key) => key + 1), []);
  return { data, error, loading, refresh, setData };
}
