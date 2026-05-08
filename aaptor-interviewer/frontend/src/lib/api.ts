import type {
  ChatResponse,
  InterviewConfig,
  ScoresResponse,
  SetupResponse,
} from "@/types/interview";

const configuredApiRoot = process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "");
const isLocalFrontend =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" ||
    window.location.hostname === "127.0.0.1");

export const API_ROOT = isLocalFrontend
  ? "http://localhost:8000"
  : configuredApiRoot || "http://localhost:8000";

export const API_BASE = `${API_ROOT}/api/interview`;

async function fetchWithTimeout(
  input: RequestInfo | URL,
  init: RequestInit = {},
  timeoutMs = 15000
): Promise<Response> {
  const controller = new AbortController();
  const timeoutId = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, {
      ...init,
      signal: controller.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error(
        `Request timed out after ${Math.round(timeoutMs / 1000)} seconds`
      );
    }
    throw error;
  } finally {
    window.clearTimeout(timeoutId);
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  let data: unknown = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }

  if (!response.ok) {
    const message =
      (data as { detail?: string } | null)?.detail || "Request failed";
    throw new Error(message);
  }

  return data as T;
}

export async function setupInterview(
  config: InterviewConfig
): Promise<SetupResponse> {
  const response = await fetchWithTimeout(`${API_BASE}/setup`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  }, 300000);
  return handleResponse<SetupResponse>(response);
}

export async function sendMessage(
  session_id: string,
  message: string
): Promise<ChatResponse> {
  const response = await fetchWithTimeout(`${API_BASE}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id, message }),
  }, 90000);
  return handleResponse<ChatResponse>(response);
}

export async function scoreInterview(
  session_id: string
): Promise<ScoresResponse> {
  const response = await fetchWithTimeout(`${API_BASE}/score`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id }),
  }, 90000);
  return handleResponse<ScoresResponse>(response);
}

export async function transcribeAudio(
  session_id: string,
  audio: Blob
): Promise<string> {
  const formData = new FormData();
  formData.append("audio", audio, "speech.wav");

  const response = await fetchWithTimeout(`${API_BASE}/transcribe?session_id=${session_id}`, {
    method: "POST",
    body: formData,
  }, 45000);
  const data = await handleResponse<{ text: string }>(response);
  return data.text;
}

export async function synthesizeSpeech(
  session_id: string,
  text: string
): Promise<Blob | null> {
  const response = await fetchWithTimeout(`${API_BASE}/speak`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id, text }),
  }, 20000);

  if (response.status === 204) {
    return null;
  }

  if (!response.ok) {
    let message = "Speech synthesis failed";
    try {
      const data = (await response.json()) as { detail?: string };
      message = data.detail || message;
    } catch {
      // Keep the generic message when the backend returns non-JSON.
    }
    throw new Error(message);
  }

  return response.blob();
}
