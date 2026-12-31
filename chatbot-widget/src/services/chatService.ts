/**
 * Service to execute streaming POST /chat requests and parse SSE token events.
 */
import type { BackendChatMessage, SSETokenEvent } from "../types/chat.ts";

export interface StreamCallbacks {
  onToken: (token: string) => void;
  onDone: (sources: string[], meta?: { continuationAvailable?: boolean; truncated?: boolean }) => void;
  onError: (errorMessage: string) => void;
  onSessionId?: (sessionId: string) => void;
  onSessionReset?: () => void;
}

/**
 * Determines whether a failed chat request should detach a stale/cross-tenant backend session_id and retry once cleanly.
 */
export function shouldRetryDetachedSession(
  statusCode: number,
  sentSessionId: string | null | undefined,
  errorDetail: string,
  temporary: boolean
): boolean {
  if (temporary || !sentSessionId) {
    return false;
  }
  if (statusCode === 404) {
    return true;
  }
  return statusCode === 403 && /session belongs to another/i.test(errorDetail);
}

/**
 * Returns user-friendly message corresponding to HTTP status code.
 */
export function getFriendlyErrorMessage(statusCode: number): string {
  switch (statusCode) {
    case 400:
    case 422:
      return "Message is too long or invalid.";
    case 401:
      return "Session expired. Please re-authenticate.";
    case 403:
      return "You do not have permission to access this resource.";
    case 429:
      return "Too many requests. Please try again later.";
    default:
      return "An unexpected error occurred while communicating with the assistant.";
  }
}

/**
 * Parses a single SSE data line into a structured token or done payload.
 */
export function parseSSELine(line: string): SSETokenEvent | null {
  const trimmed = line.trim();
  if (!trimmed.startsWith("data:")) {
    return null;
  }
  const jsonStr = trimmed.slice(5).trim();
  if (!jsonStr) {
    return null;
  }
  try {
    return JSON.parse(jsonStr) as SSETokenEvent;
  } catch {
    return null;
  }
}

async function extractErrorDetail(response: Response): Promise<string> {
  try {
    const raw = await response.text();
    if (!raw) return "";
    const parsed = JSON.parse(raw) as { detail?: unknown; message?: unknown };
    if (typeof parsed?.detail === "string") return parsed.detail;
    if (typeof parsed?.message === "string") return parsed.message;
    return raw;
  } catch {
    return "";
  }
}

/**
 * Streams chat completion tokens via POST /chat and dispatches parsed SSE events.
 */
export async function streamChatResponse(
  apiUrl: string,
  getToken: () => string | Promise<string>,
  message: string,
  history: BackendChatMessage[],
  callbacks: StreamCallbacks,
  signal: AbortSignal,
  sessionId?: string | null,
  temporary = false
): Promise<void> {
  const token = await getToken();
  if (!token || !token.trim()) {
    callbacks.onError("Authentication token missing. Please provide a valid JWT.");
    return;
  }

  const cleanBaseUrl = apiUrl.replace(/\/+$/, "");
  const endpoint = `${cleanBaseUrl}/chat`;

  const executeFetch = async (activeSid?: string | null): Promise<Response | null> => {
    const requestBody: Record<string, unknown> = { message, history };
    if (temporary) {
      requestBody.temporary = true;
    } else if (activeSid) {
      requestBody.session_id = activeSid;
    }
    try {
      return await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token.trim()}`,
        },
        body: JSON.stringify(requestBody),
        signal,
      });
    } catch {
      if (!signal.aborted) {
        callbacks.onError("Unable to connect to the server. Please check your network and try again.");
      }
      return null;
    }
  };

  let response = await executeFetch(sessionId);
  if (!response) return;

  if (!response.ok) {
    const detail = await extractErrorDetail(response);
    if (shouldRetryDetachedSession(response.status, sessionId, detail, temporary)) {
      callbacks.onSessionReset?.();
      response = await executeFetch(undefined);
      if (!response) return;
    }
  }

  if (!response.ok) {
    callbacks.onError(getFriendlyErrorMessage(response.status));
    return;
  }

  const headerSid = response.headers.get("X-Session-ID");
  if (headerSid && callbacks.onSessionId) {
    callbacks.onSessionId(headerSid);
  }

  if (!response.body) {
    callbacks.onError("No response stream received from the server.");
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let receivedTerminalEvent = false;

  const processPart = (part: string): boolean => {
    const lines = part.split(/\r?\n/);
    for (const line of lines) {
      const event = parseSSELine(line);
      if (event) {
        if (event.session_id && callbacks.onSessionId) {
          callbacks.onSessionId(event.session_id);
        }
        if (event.error) {
          receivedTerminalEvent = true;
          callbacks.onError(event.message || "An error occurred while streaming the response.");
          return true;
        }
        if (event.token) {
          callbacks.onToken(event.token);
        }
        if (event.done) {
          receivedTerminalEvent = true;
          callbacks.onDone(event.sources ?? [], {
            continuationAvailable: Boolean(event.continuation_available),
            truncated: Boolean(event.truncated),
          });
        }
      }
    }
    return false;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        if (buffer.trim()) {
          if (processPart(buffer)) {
            return;
          }
        }
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? "";

      for (const part of parts) {
        if (processPart(part)) {
          return;
        }
      }
    }

    if (!receivedTerminalEvent && !signal.aborted) {
      callbacks.onError("Response stream ended unexpectedly. Please try again.");
    }
  } catch (err: unknown) {
    if (signal.aborted) {
      return;
    }
    callbacks.onError("An error occurred while streaming the response.");
  }
}
