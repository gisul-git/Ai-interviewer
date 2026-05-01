"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { API_BASE, scoreInterview, sendMessage } from "@/lib/api";
import type {
  InterviewConfig,
  ScoresResponse,
  SetupResponse,
  Turn,
} from "@/types/interview";
import ChatWindow from "@/components/ChatWindow";

const USE_PRODUCTION_VOICE = true;

type PanelSpeechRecognitionResult = {
  readonly 0: {
    transcript: string;
  };
  isFinal: boolean;
};

type PanelSpeechRecognitionEvent = {
  resultIndex: number;
  results: {
    length: number;
    [index: number]: PanelSpeechRecognitionResult;
  };
};

type PanelSpeechRecognition = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onend: (() => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onresult: ((event: PanelSpeechRecognitionEvent) => void) | null;
  abort: () => void;
  start: () => void;
  stop: () => void;
};

type PanelSpeechRecognitionConstructor = new () => PanelSpeechRecognition;

const getBrowserSpeechRecognition = () => {
  if (typeof window === "undefined") return null;
  const browserWindow = window as Window & {
    SpeechRecognition?: PanelSpeechRecognitionConstructor;
    webkitSpeechRecognition?: PanelSpeechRecognitionConstructor;
  };
  return browserWindow.SpeechRecognition || browserWindow.webkitSpeechRecognition || null;
};

type Props = {
  sessionId: string;
  config: InterviewConfig;
  setupResponse: SetupResponse;
  onComplete: (scores: ScoresResponse) => void;
};

const nowIso = () => new Date().toISOString();

export default function InterviewPanel({
  sessionId,
  config,
  setupResponse,
  onComplete,
}: Props) {
  const initialTurn: Turn = useMemo(
    () => ({
      role: "interviewer",
      text: `Hi ${config.candidate_name}, I'm Alex. I'll be conducting your interview for ${config.role} today. Let's get started whenever you're ready. Could you begin by telling me a little about yourself?`,
      timestamp: nowIso(),
    }),
    [config.candidate_name, config.role]
  );

  const [turns, setTurns] = useState<Turn[]>([initialTurn]);
  const [inputText, setInputText] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [isComplete, setIsComplete] = useState(false);
  const [error, setError] = useState("");
  const [isScoring, setIsScoring] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [voiceSupported, setVoiceSupported] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState("");

  const recognitionRef = useRef<PanelSpeechRecognition | null>(null);
  const transcriptRef = useRef("");
  const audioContextRef = useRef<AudioContext | null>(null);
  const playbackCursorRef = useRef(0);
  const isCompleteRef = useRef(false);

  useEffect(() => {
    isCompleteRef.current = isComplete;
  }, [isComplete]);

  const submitVoiceAnswer = (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setLiveTranscript("");
    void send(trimmed);
  };

  const stopListening = () => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;
      recognitionRef.current.abort();
      recognitionRef.current = null;
    }
    setIsListening(false);
  };

  const startListening = async () => {
    if (isLoading || isSpeaking || isCompleteRef.current) {
      return;
    }

    try {
      stopListening();
      setError("");
      setLiveTranscript("");
      transcriptRef.current = "";

      const SpeechRecognition = getBrowserSpeechRecognition();
      if (!SpeechRecognition) {
        setError("This browser does not support lightweight speech recognition. Please use Chrome or Edge.");
        return;
      }

      const recognition = new SpeechRecognition();
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.lang = "en-IN";
      recognition.onresult = (event) => {
        const parts: string[] = [];
        for (let index = 0; index < event.results.length; index += 1) {
          const transcript = event.results[index]?.[0]?.transcript;
          if (transcript) parts.push(transcript);
        }
        const transcript = parts.join(" ").replace(/\s+/g, " ").trim();
        transcriptRef.current = transcript;
        setLiveTranscript(transcript);
      };
      recognition.onerror = (event) => {
        if (event.error && event.error !== "no-speech") {
          setError(`Speech recognition failed: ${event.error}`);
        }
      };
      recognition.onend = () => {
        recognitionRef.current = null;
        setIsListening(false);
      };

      recognitionRef.current = recognition;
      recognition.start();
      setIsListening(true);
    } catch {
      setError("Unable to start listening");
    }
  };

  const stopAndTranscribe = async () => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }
    setIsListening(false);

    try {
      const text = transcriptRef.current;
      if (text.trim().length > 3) {
        setLiveTranscript(text);
        submitVoiceAnswer(text);
      } else {
        setLiveTranscript("");
      }
    } catch {
      setError("Speech recognition failed");
    } finally {
      transcriptRef.current = "";
    }
  };

  const stopSpeaking = () => {
    window.speechSynthesis.cancel();
    setIsSpeaking(false);
  };

  const speakWithBrowserTTS = (text: string, shouldContinueLoop: boolean) => {
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      const voices = window.speechSynthesis.getVoices();
      const preferred =
        voices.find((v) => v.name.includes("Google UK English Female")) ||
        voices.find((v) => v.name.includes("Microsoft"));
      if (preferred) utterance.voice = preferred;
      utterance.rate = 0.95;
      utterance.pitch = 1.0;
      utterance.volume = 1.0;

      utterance.onstart = () => setIsSpeaking(true);
      utterance.onend = () => {
        setIsSpeaking(false);
        if (shouldContinueLoop && !isCompleteRef.current) {
          void startListening();
        }
      };
      utterance.onerror = () => {
        setIsSpeaking(false);
        if (shouldContinueLoop && !isCompleteRef.current) {
          void startListening();
        }
      };
      window.speechSynthesis.speak(utterance);
    } catch {
      setIsSpeaking(false);
      if (shouldContinueLoop && !isCompleteRef.current) {
        void startListening();
      }
    }
  };

  const playAudioStreamFromBackend = async (
    text: string,
    shouldContinueLoop: boolean
  ) => {
    try {
      const response = await fetch(`${API_BASE}/speak`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, session_id: sessionId }),
      });
      if (!response.ok || !response.body) {
        throw new Error("Backend TTS failed");
      }

      setIsSpeaking(true);
      if (!audioContextRef.current) {
        audioContextRef.current = new AudioContext();
      }
      const audioCtx = audioContextRef.current;
      const reader = response.body.getReader();
      const chunks: Uint8Array[] = [];

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value) chunks.push(value);
      }

      const totalLength = chunks.reduce((acc, cur) => acc + cur.byteLength, 0);
      const merged = new Uint8Array(totalLength);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.byteLength;
      }

      const buffer = await audioCtx.decodeAudioData(merged.buffer);
      const source = audioCtx.createBufferSource();
      source.buffer = buffer;
      source.connect(audioCtx.destination);

      const startAt = Math.max(playbackCursorRef.current, audioCtx.currentTime);
      source.start(startAt);
      playbackCursorRef.current = startAt + buffer.duration;

      source.onended = () => {
        setIsSpeaking(false);
        if (shouldContinueLoop && !isCompleteRef.current) {
          void startListening();
        }
      };
    } catch {
      setIsSpeaking(false);
      speakWithBrowserTTS(text, shouldContinueLoop);
    }
  };

  const speakReply = (text: string, shouldContinueLoop: boolean) => {
    if (USE_PRODUCTION_VOICE) {
      void playAudioStreamFromBackend(text, shouldContinueLoop);
      return;
    }
    speakWithBrowserTTS(text, shouldContinueLoop);
  };

  const send = async (message?: string) => {
    const trimmed = (message ?? inputText).trim();
    if (!trimmed || isLoading || isComplete) return;

    setError("");
    setIsLoading(true);
    setInputText("");
    setLiveTranscript("");
    stopListening();

    const candidateTurn: Turn = {
      role: "candidate",
      text: trimmed,
      timestamp: nowIso(),
    };
    setTurns((prev) => [...prev, candidateTurn]);

    try {
      const response = await sendMessage(sessionId, trimmed);
      const interviewerTurn: Turn = {
        role: "interviewer",
        text: response.reply,
        timestamp: nowIso(),
      };
      setTurns((prev) => [...prev, interviewerTurn]);
      setIsComplete(response.is_complete);
      speakReply(response.reply, !response.is_complete);
      if (response.is_complete) {
        stopListening();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to send message");
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    const supported =
      typeof window !== "undefined" &&
      "WebSocket" in window &&
      Boolean(getBrowserSpeechRecognition());
    setVoiceSupported(supported);

    return () => {
      stopListening();
      window.speechSynthesis.cancel();
      audioContextRef.current?.close();
    };
  }, []);

  useEffect(() => {
    if (!voiceSupported) {
      stopListening();
      stopSpeaking();
      return;
    }
    if (!isLoading && !isComplete && !isSpeaking) {
      void startListening();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voiceSupported, isLoading, isComplete, isSpeaking]);

  const handleGetResults = async () => {
    setError("");
    setIsScoring(true);
    try {
      const results = await scoreInterview(sessionId);
      onComplete(results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to score interview");
    } finally {
      setIsScoring(false);
    }
  };

  return (
    <div className="mx-auto w-full max-w-4xl space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex items-center justify-between">
        <h2 className="text-xl font-semibold text-slate-900">
          Interview - {config.role}
        </h2>
        <div className="flex items-center gap-3">
          <p className="text-sm text-slate-600">Progress: {turns.length} turns</p>
        </div>
      </div>

      <ChatWindow turns={turns} candidateName={config.candidate_name} />

      {isLoading && (
        <p className="text-sm text-slate-500">Alex is typing...</p>
      )}

      <div className="space-y-3 rounded-lg border border-slate-200 bg-slate-50 p-4">
        <p className="text-center text-sm text-slate-600">
          {isSpeaking
            ? "Alex is speaking..."
            : isListening
            ? "Listening... tap again to stop"
            : "Tap mic to speak"}
        </p>
        {isListening && (
          <div className="mx-auto max-w-xl rounded-md border border-blue-200 bg-blue-50 px-3 py-2 text-sm">
            <p className="mb-1 text-xs font-medium text-blue-700">Capturing your answer</p>
            <p className="text-slate-700">{liveTranscript || "Recording audio..."}</p>
          </div>
        )}
        <div className="flex items-center justify-center gap-3">
          <button
            type="button"
            onClick={() => {
              if (isListening) {
                void stopAndTranscribe();
              } else {
                void startListening();
              }
            }}
            disabled={isSpeaking || isComplete}
            className={`h-16 w-16 rounded-full text-white transition ${
              isListening
                ? "animate-pulse bg-emerald-500 hover:bg-emerald-600"
                : "bg-slate-500 hover:bg-slate-600"
            } disabled:cursor-not-allowed disabled:bg-slate-300`}
            aria-label="Microphone"
          >
            Mic
          </button>
          {isSpeaking && (
            <button
              type="button"
              onClick={stopSpeaking}
              className="rounded-lg bg-red-600 px-4 py-2 text-sm font-medium text-white hover:bg-red-700"
            >
              Stop
            </button>
          )}
        </div>
      </div>

      {isComplete && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4">
          <p className="font-medium text-emerald-800">Interview Complete</p>
          <button
            type="button"
            onClick={() => void handleGetResults()}
            disabled={isScoring}
            className="mt-3 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-emerald-400"
          >
            {isScoring ? "Calculating..." : "Get Results"}
          </button>
        </div>
      )}

      {error && (
        <p className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">
          {error}
        </p>
      )}
      <p className="text-xs text-slate-400">
        Session: {sessionId} | Questions: {setupResponse.questions_count}
      </p>
    </div>
  );
}
