/**
 * Production security and feature-gating helpers for developer JWT tools and persistence-backed UI controls.
 */

export const DEV_TOKENS_STORAGE_KEY = "fakhri_dev_tokens_v1";
export const DEV_ACTIVE_ROLE_STORAGE_KEY = "fakhri_dev_active_role_v1";

export interface JwtClaimsPayload {
  role?: string;
  sub?: string;
  exp?: number;
  company_id?: string | null;
  client_id?: string | null;
}

export function resolveDevAuthEnabled(isDevEnv: boolean, optInFlag?: string): boolean {
  return Boolean(isDevEnv || optInFlag === "true");
}

export function canOpenAdminWorkspaceSettings(enableDevAuth: boolean, activeRole: string): boolean {
  return enableDevAuth || activeRole === "super-admin" || activeRole === "founder";
}

export function shouldRenderFeedbackControls(onPersistFeedback?: unknown): boolean {
  return typeof onPersistFeedback === "function";
}

export function decodeJwtClaims(token: string): JwtClaimsPayload | null {
  try {
    const parts = token.trim().split(".");
    if (parts.length !== 3) return null;
    const base64 = parts[1].replace(/-/g, "+").replace(/_/g, "/");
    const padded = base64.padEnd(base64.length + ((4 - (base64.length % 4)) % 4), "=");
    const binary = atob(padded);
    const bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0));
    const jsonStr = new TextDecoder().decode(bytes);
    const parsed = JSON.parse(jsonStr);
    if (!parsed || typeof parsed !== "object") return null;
    return parsed as JwtClaimsPayload;
  } catch {
    return null;
  }
}

export function isJwtExpired(token: string, nowMs: number = Date.now()): boolean {
  const claims = decodeJwtClaims(token);
  if (!claims) return true;
  if (typeof claims.exp === "number" && claims.exp * 1000 <= nowMs) {
    return true;
  }
  return false;
}

export function clearDevAuthState(
  storage?: Pick<Storage, "removeItem"> | null
): void {
  const store = storage === undefined ? (typeof window !== "undefined" ? window.localStorage : null) : storage;
  if (!store) return;
  try {
    store.removeItem(DEV_TOKENS_STORAGE_KEY);
    store.removeItem(DEV_ACTIVE_ROLE_STORAGE_KEY);
  } catch {
    // Ignore storage restriction failures safely
  }
}

export function loadDevAuthState<T extends string>(
  enableDevAuth: boolean,
  validRoles: readonly T[],
  storage?: Pick<Storage, "getItem" | "removeItem"> | null,
  nowMs: number = Date.now()
): { tokens: Record<T, string>; activeRole: T | "none" } {
  const emptyTokens = validRoles.reduce((acc, role) => {
    acc[role] = "";
    return acc;
  }, {} as Record<T, string>);

  const store = storage === undefined ? (typeof window !== "undefined" ? window.localStorage : null) : storage;
  if (!enableDevAuth) {
    clearDevAuthState(store);
    return { tokens: emptyTokens, activeRole: "none" };
  }
  if (!store) {
    return { tokens: emptyTokens, activeRole: "none" };
  }

  try {
    const rawTokens = store.getItem(DEV_TOKENS_STORAGE_KEY);
    if (rawTokens) {
      const parsed = JSON.parse(rawTokens) as Record<string, unknown>;
      for (const role of validRoles) {
        const candidate = typeof parsed?.[role] === "string" ? parsed[role] : "";
        if (candidate && !isJwtExpired(candidate, nowMs)) {
          emptyTokens[role] = candidate;
        }
      }
    }
    const savedRole = store.getItem(DEV_ACTIVE_ROLE_STORAGE_KEY);
    const activeRole =
      savedRole && (validRoles as readonly string[]).includes(savedRole) && emptyTokens[savedRole as T]
        ? (savedRole as T)
        : "none";
    return { tokens: emptyTokens, activeRole };
  } catch {
    return { tokens: emptyTokens, activeRole: "none" };
  }
}

export function saveDevAuthState(
  enableDevAuth: boolean,
  tokens: Record<string, string>,
  activeRole: string,
  storage?: Pick<Storage, "setItem" | "removeItem"> | null
): void {
  const store = storage === undefined ? (typeof window !== "undefined" ? window.localStorage : null) : storage;
  if (!enableDevAuth) {
    clearDevAuthState(store);
    return;
  }
  if (!store) return;
  try {
    store.setItem(DEV_TOKENS_STORAGE_KEY, JSON.stringify(tokens));
    store.setItem(DEV_ACTIVE_ROLE_STORAGE_KEY, activeRole);
  } catch {
    // Ignore storage quota or sandbox errors cleanly
  }
}

export function parseDevTokenBundle<T extends string>(
  rawInput: string,
  validRoles: readonly T[]
): Partial<Record<T, string>> | null {
  const trimmed = rawInput.trim();
  if (!trimmed.startsWith("{")) return null;
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const result: Partial<Record<T, string>> = {};
    let count = 0;
    for (const role of validRoles) {
      const candidate = parsed[role];
      if (typeof candidate === "string" && candidate.trim() && decodeJwtClaims(candidate)) {
        result[role] = candidate.trim();
        count += 1;
      }
    }
    return count > 0 ? result : null;
  } catch {
    return null;
  }
}
