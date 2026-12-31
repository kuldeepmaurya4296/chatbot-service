/**
 * Theme preference resolution, DOM application, and safe localStorage persistence.
 */

export type ThemeMode = "light" | "dark";

export const THEME_STORAGE_KEY = "fkh_theme";

interface AttributeTarget {
  setAttribute: (name: string, value: string) => void;
  style?: { colorScheme?: string };
}

interface StorageReader {
  getItem: (key: string) => string | null;
}

interface StorageWriter {
  setItem: (key: string, value: string) => void;
}

/** Normalize a raw string value into a valid ThemeMode or null. */
export function parseThemeMode(raw: string | null | undefined): ThemeMode | null {
  if (raw === "dark" || raw === "light") {
    return raw;
  }
  return null;
}

/** Safely read stored theme preference from browser storage or return null. */
export function readStoredTheme(storage?: StorageReader | null): ThemeMode | null {
  try {
    const target =
      storage !== undefined
        ? storage
        : typeof window !== "undefined"
        ? window.localStorage
        : null;
    if (!target) {
      return null;
    }
    return parseThemeMode(target.getItem(THEME_STORAGE_KEY));
  } catch {
    return null;
  }
}

/** Detect whether the host OS currently prefers dark color scheme. */
export function detectSystemPrefersDark(): boolean {
  try {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return false;
    }
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  } catch {
    return false;
  }
}

/** Resolve initial theme from explicit storage override, saved preference, or OS setting. */
export function resolveInitialTheme(
  storageValue?: string | null,
  prefersDark?: boolean
): ThemeMode {
  const stored =
    storageValue === undefined ? readStoredTheme() : parseThemeMode(storageValue);
  if (stored) {
    return stored;
  }
  const useDark = prefersDark === undefined ? detectSystemPrefersDark() : prefersDark;
  return useDark ? "dark" : "light";
}

/** Toggle between light and dark theme modes. */
export function toggleTheme(current: ThemeMode): ThemeMode {
  return current === "dark" ? "light" : "dark";
}

/** Apply active theme to the root element and persist it in local storage when available. */
export function applyTheme(
  theme: ThemeMode,
  rootEl?: AttributeTarget | null,
  storage?: StorageWriter | null,
  persist: boolean = true
): void {
  const docTarget: AttributeTarget | null =
    rootEl !== undefined
      ? rootEl
      : typeof document !== "undefined"
      ? document.documentElement
      : null;

  if (docTarget) {
    docTarget.setAttribute("data-theme", theme);
    if (docTarget.style) {
      docTarget.style.colorScheme = theme;
    }
  }

  if (!persist) {
    return;
  }

  try {
    const storeTarget =
      storage !== undefined
        ? storage
        : typeof window !== "undefined"
        ? window.localStorage
        : null;
    storeTarget?.setItem(THEME_STORAGE_KEY, theme);
  } catch {
    // Ignore storage quota or sandboxed iframe access failures.
  }
}
