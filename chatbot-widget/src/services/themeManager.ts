/**
 * Theme preference management supporting explicit Light, Dark, and OS System detection
 * with persistent localStorage state and SSR/headless safety.
 */

export type ThemePreference = "light" | "dark" | "system";
export type ResolvedTheme = "light" | "dark";

export const THEME_STORAGE_KEY = "erp_theme_mode";

/** Validates arbitrary storage strings into a canonical ThemePreference (defaults to system). */
export function parseThemePreference(raw: string | null | undefined): ThemePreference {
  const cleaned = (raw ?? "").trim().toLowerCase();
  if (cleaned === "light" || cleaned === "dark" || cleaned === "system") {
    return cleaned;
  }
  return "system";
}

/** Detects active OS/browser color scheme when matchMedia is available. */
export function detectSystemTheme(
  win: { matchMedia?: (query: string) => { matches: boolean } } | undefined =
    typeof window !== "undefined" ? window : undefined
): ResolvedTheme {
  try {
    if (win && typeof win.matchMedia === "function") {
      return win.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
  } catch {
    // Ignore restricted environment access errors
  }
  return "light";
}

/** Resolves effective visual theme from user preference and current system theme. */
export function resolveEffectiveTheme(
  preference: ThemePreference,
  systemTheme: ResolvedTheme
): ResolvedTheme {
  return preference === "system" ? systemTheme : preference;
}

/** Computes the immediate opposite theme for one-click header toggle buttons. */
export function getNextToggledTheme(resolved: ResolvedTheme): "light" | "dark" {
  return resolved === "dark" ? "light" : "dark";
}

/** Loads persisted theme preference from localStorage safely. */
export function loadThemePreference(): ThemePreference {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      return parseThemePreference(window.localStorage.getItem(THEME_STORAGE_KEY));
    }
  } catch {
    // Storage disabled / sandboxed iframe
  }
  return "system";
}

/** Persists theme preference into localStorage safely. */
export function saveThemePreference(preference: ThemePreference): void {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      window.localStorage.setItem(THEME_STORAGE_KEY, preference);
    }
  } catch {
    // Storage disabled / sandboxed iframe
  }
}

/** Applies data-theme attributes and native color-scheme onto document root cleanly. */
export function applyDocumentTheme(
  preference: ThemePreference,
  resolved: ResolvedTheme
): void {
  if (typeof document === "undefined" || !document.documentElement) {
    return;
  }
  const root = document.documentElement;
  root.setAttribute("data-theme", resolved);
  root.setAttribute("data-theme-preference", preference);
  root.style.colorScheme = resolved;
}

/** Subscribes to live OS dark/light mode changes and returns cleanup callback. */
export function subscribeToSystemTheme(
  onChange: (systemTheme: ResolvedTheme) => void
): () => void {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return () => {};
  }
  const media = window.matchMedia("(prefers-color-scheme: dark)");
  const handler = (ev: { matches: boolean }) => {
    onChange(ev.matches ? "dark" : "light");
  };
  if (typeof media.addEventListener === "function") {
    media.addEventListener("change", handler);
    return () => media.removeEventListener("change", handler);
  }
  if (typeof media.addListener === "function") {
    media.addListener(handler);
    return () => media.removeListener(handler);
  }
  return () => {};
}
