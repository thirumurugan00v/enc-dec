import { useEffect, useState } from "react";

export function useTheme() {
  const [dark, setDark] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    const saved = window.localStorage.getItem("translitai-theme");
    return saved === "dark";
  });

  useEffect(() => {
    const root = document.documentElement;
    if (dark) {
      root.classList.add("dark");
      window.localStorage.setItem("translitai-theme", "dark");
    } else {
      root.classList.remove("dark");
      window.localStorage.setItem("translitai-theme", "light");
    }
  }, [dark]);

  return {
    dark,
    toggle: () => setDark((prev) => !prev),
  };
}
