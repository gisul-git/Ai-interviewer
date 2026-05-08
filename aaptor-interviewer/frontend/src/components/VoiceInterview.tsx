"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  BarVisualizer,
  LiveKitRoom,
  RoomAudioRenderer,
  useVoiceAssistant,
} from "@livekit/components-react";
import "@livekit/components-styles";

import { API_BASE, sendMessage, synthesizeSpeech, transcribeAudio } from "@/lib/api";

type Props = {
  livekitUrl: string;
  livekitToken: string;
  sessionId: string;
  candidateName: string;
  role: string;
  initialQuestion?: string;
  voiceMode?: "manual" | "realtime";
  onComplete: (sessionId: string) => void;
};

type WavRecorder = {
  audioContext: AudioContext;
  processor: ScriptProcessorNode;
  source: MediaStreamAudioSourceNode;
  stream: MediaStream;
  chunks: Float32Array[];
};

type AudioPlayback = {
  audio: HTMLAudioElement;
  url: string;
};

type BrowserSpeechRecognitionResult = {
  readonly 0: {
    transcript: string;
  };
};

type BrowserSpeechRecognitionEvent = {
  results: {
    length: number;
    [index: number]: BrowserSpeechRecognitionResult;
  };
};

type BrowserSpeechRecognition = {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onend: (() => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null;
  abort: () => void;
  start: () => void;
  stop: () => void;
};

type BrowserSpeechRecognitionConstructor = new () => BrowserSpeechRecognition;

declare global {
  interface Window {
    webkitAudioContext?: typeof AudioContext;
    SpeechRecognition?: BrowserSpeechRecognitionConstructor;
    webkitSpeechRecognition?: BrowserSpeechRecognitionConstructor;
  }
}

const getBrowserSpeechRecognition = () => {
  if (typeof window === "undefined") return null;
  return window.SpeechRecognition || window.webkitSpeechRecognition || null;
};

const downsampleBuffer = (buffer: Float32Array, inputRate: number, outputRate: number) => {
  if (outputRate === inputRate) return buffer;
  const ratio = inputRate / outputRate;
  const outputLength = Math.round(buffer.length / ratio);
  const output = new Float32Array(outputLength);
  let inputOffset = 0;
  for (let outputOffset = 0; outputOffset < outputLength; outputOffset += 1) {
    const nextInputOffset = Math.round((outputOffset + 1) * ratio);
    let sum = 0;
    let count = 0;
    for (let i = inputOffset; i < nextInputOffset && i < buffer.length; i += 1) {
      sum += buffer[i];
      count += 1;
    }
    output[outputOffset] = count ? sum / count : 0;
    inputOffset = nextInputOffset;
  }
  return output;
};

const encodeWav = (chunks: Float32Array[], inputRate: number, outputRate = 16000) => {
  const totalLength = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const merged = new Float32Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  const samples = downsampleBuffer(merged, inputRate, outputRate);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (position: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(position + i, value.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, outputRate, true);
  view.setUint32(28, outputRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let sampleOffset = 44;
  for (let i = 0; i < samples.length; i += 1, sampleOffset += 2) {
    const sample = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(sampleOffset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
  }

  return new Blob([buffer], { type: "audio/wav" });
};

function InterviewRoom({
  sessionId,
  candidateName,
  role,
  initialQuestion,
  onComplete,
}: Omit<Props, "livekitUrl" | "livekitToken">) {
  const [isComplete, setIsComplete] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [isPreparingSpeech, setIsPreparingSpeech] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [hasPlayedOpening, setHasPlayedOpening] = useState(false);
  const [micError, setMicError] = useState("");
  const [liveTranscript, setLiveTranscript] = useState("");
  const [displayedPrompt, setDisplayedPrompt] = useState(
    initialQuestion || "Could you begin by briefly introducing yourself?"
  );
  const [interviewerGuidance, setInterviewerGuidance] = useState("");
  const completeTimerRef = useRef<number | null>(null);
  const recorderRef = useRef<WavRecorder | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognition | null>(null);
  const browserTranscriptRef = useRef("");
  const spokenTurnsRef = useRef<Set<string>>(new Set());
  const preferredVoiceRef = useRef<SpeechSynthesisVoice | null>(null);
  const openingPromptKeyRef = useRef("");
  const currentAudioRef = useRef<AudioPlayback | null>(null);
  const playbackIdRef = useRef(0);
  const useBrowserTts = process.env.NEXT_PUBLIC_VOICE_TTS_PROVIDER === "browser";
  const openingPrompt =
    `Hi ${candidateName}, I'm Alex. I'll be conducting your interview for the ${role} position today. ` +
    displayedPrompt;

  useEffect(() => {
    setDisplayedPrompt(
      initialQuestion || "Could you begin by briefly introducing yourself?"
    );
    setInterviewerGuidance("");
    setHasPlayedOpening(false);
    openingPromptKeyRef.current = "";
  }, [initialQuestion, sessionId]);

  useEffect(() => {
    const pickPreferredVoice = () => {
      const voices = window.speechSynthesis.getVoices();
      preferredVoiceRef.current =
        voices.find((voice) => voice.lang.toLowerCase() === "en-in") ||
        voices.find((voice) => /india|indian|heera|ravi/i.test(voice.name)) ||
        voices.find((voice) => voice.lang.toLowerCase().startsWith("en-")) ||
        null;
    };

    pickPreferredVoice();
    window.speechSynthesis.addEventListener("voiceschanged", pickPreferredVoice);
    return () => {
      window.speechSynthesis.removeEventListener("voiceschanged", pickPreferredVoice);
    };
  }, []);

  const cancelCurrentSpeechPlayback = useCallback(() => {
    playbackIdRef.current += 1;
    window.speechSynthesis.cancel();

    const playback = currentAudioRef.current;
    if (playback) {
      playback.audio.pause();
      playback.audio.src = "";
      URL.revokeObjectURL(playback.url);
      currentAudioRef.current = null;
    }
  }, []);

  const stopCurrentSpeech = useCallback(() => {
    cancelCurrentSpeechPlayback();
    setIsPreparingSpeech(false);
    setIsSpeaking(false);
  }, [cancelCurrentSpeechPlayback]);

  const canRecord =
    !isComplete &&
    !isSubmitting &&
    !isPreparingSpeech &&
    !isSpeaking &&
    hasPlayedOpening;
  const statusMessage = isSubmitting
    ? "Alex is analyzing your answer..."
    : isPreparingSpeech
    ? "Preparing Alex's voice..."
    : isSpeaking
    ? "Alex is speaking..."
    : isRecording
    ? "Recording your answer..."
    : hasPlayedOpening
    ? "Ready for your answer"
    : "Press play to hear the question";

  const speakInBrowser = useCallback((text: string) => {
    if (!text.trim()) return Promise.resolve();
    window.speechSynthesis.cancel();
    return new Promise<void>((resolve) => {
      const utterance = new SpeechSynthesisUtterance(text);
      if (preferredVoiceRef.current) {
        utterance.voice = preferredVoiceRef.current;
        utterance.lang = preferredVoiceRef.current.lang;
      } else {
        utterance.lang = "en-IN";
      }
      utterance.rate = 0.92;
      utterance.pitch = 1.02;
      utterance.onend = () => resolve();
      utterance.onerror = () => resolve();
      window.speechSynthesis.speak(utterance);
    });
  }, []);

  const speakReply = useCallback(async (text: string) => {
    if (!text.trim()) return;
    stopCurrentSpeech();
    const playbackId = playbackIdRef.current;
    setIsPreparingSpeech(true);
    if (useBrowserTts) {
      setIsPreparingSpeech(false);
      setIsSpeaking(true);
      await speakInBrowser(text);
      if (playbackIdRef.current === playbackId) setIsSpeaking(false);
      return;
    }

    try {
      const audioBlob = await synthesizeSpeech(sessionId, text);
      if (!audioBlob) {
        if (playbackIdRef.current !== playbackId) return;
        setIsPreparingSpeech(false);
        setIsSpeaking(true);
        await speakInBrowser(text);
        return;
      }
      if (playbackIdRef.current !== playbackId) return;
      const audioUrl = URL.createObjectURL(audioBlob);
      const audio = new Audio(audioUrl);
      currentAudioRef.current = { audio, url: audioUrl };
      await new Promise<void>((resolve, reject) => {
        audio.onplaying = () => {
          if (playbackIdRef.current !== playbackId) return;
          setIsPreparingSpeech(false);
          setIsSpeaking(true);
        };
        audio.onended = () => {
          if (currentAudioRef.current?.url === audioUrl) {
            currentAudioRef.current = null;
            URL.revokeObjectURL(audioUrl);
          }
          resolve();
        };
        audio.onerror = () => {
          if (currentAudioRef.current?.url === audioUrl) {
            currentAudioRef.current = null;
            URL.revokeObjectURL(audioUrl);
          }
          reject(new Error("Audio playback failed"));
        };
        void audio.play().catch(reject);
      });
    } catch (error) {
      if (playbackIdRef.current !== playbackId) return;
      console.warn("Server TTS playback failed; falling back to browser TTS", error);
      setIsPreparingSpeech(false);
      setIsSpeaking(true);
      await speakInBrowser(text);
    } finally {
      if (playbackIdRef.current === playbackId) {
        setIsPreparingSpeech(false);
        setIsSpeaking(false);
      }
    }
  }, [sessionId, speakInBrowser, stopCurrentSpeech, useBrowserTts]);

  const playOpeningPrompt = useCallback(async () => {
    const openingPromptKey = `${sessionId}:${openingPrompt}`;
    if (openingPromptKeyRef.current === openingPromptKey) return;
    openingPromptKeyRef.current = openingPromptKey;
    setMicError("");
    await speakReply(openingPrompt);
    setHasPlayedOpening(true);
  }, [openingPrompt, sessionId, speakReply]);

  const cleanupRecorder = useCallback(() => {
    const recorder = recorderRef.current;
    if (recorder) {
      recorder.processor.disconnect();
      recorder.source.disconnect();
      recorder.stream.getTracks().forEach((track) => track.stop());
      void recorder.audioContext.close();
      recorderRef.current = null;
    }
    setIsRecording(false);
  }, []);

  const cleanupBrowserRecognition = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;
      recognitionRef.current.abort();
      recognitionRef.current = null;
    }
  }, []);

  const stopBrowserRecognition = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.onend = null;
      recognitionRef.current.onerror = null;
      recognitionRef.current.onresult = null;
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }
  }, []);

  const transcribeWithBrowser = useCallback(() => {
    const SpeechRecognition = getBrowserSpeechRecognition();
    if (!SpeechRecognition) return false;

    cleanupBrowserRecognition();
    browserTranscriptRef.current = "";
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
      browserTranscriptRef.current = parts.join(" ").replace(/\s+/g, " ").trim();
    };
    recognition.onerror = () => {
      browserTranscriptRef.current = "";
    };
    recognitionRef.current = recognition;
    recognition.start();
    return true;
  }, [cleanupBrowserRecognition]);

  const submitAnswerText = useCallback(async (answerText: string) => {
    const trimmed = answerText.trim();
    if (!trimmed) {
      setMicError("I could not hear a clear answer. Please try again.");
      return;
    }

    setMicError("");
    setLiveTranscript(trimmed);
    const response = await sendMessage(sessionId, trimmed);
    if (response.next_question?.trim()) {
      setDisplayedPrompt(response.next_question.trim());
      setInterviewerGuidance(response.message?.trim() || "");
    } else if (response.active_prompt?.trim()) {
      setDisplayedPrompt(response.active_prompt.trim());
      setInterviewerGuidance(response.message?.trim() || response.reply?.trim() || "");
    } else if (response.current_question?.trim()) {
      setDisplayedPrompt(response.current_question.trim());
      setInterviewerGuidance(response.message?.trim() || response.reply?.trim() || "");
    } else if (response.message?.trim()) {
      setInterviewerGuidance(response.message.trim());
    } else if (response.reply?.trim()) {
      setInterviewerGuidance(response.reply.trim());
    }
    if (response.reply) {
      spokenTurnsRef.current.add(response.reply);
      void speakReply(response.reply);
    }
    if (response.is_complete) {
      setIsComplete(true);
      completeTimerRef.current = window.setTimeout(() => onComplete(sessionId), 3000);
    }
  }, [onComplete, sessionId, speakReply]);

  const submitRecordedAnswer = useCallback(async (audioBlob: Blob, browserTranscript: string) => {
    if (!audioBlob.size && !browserTranscript.trim()) {
      setMicError("I did not catch any audio. Please try again.");
      return;
    }

    setIsSubmitting(true);
    setMicError("");
    try {
      if (browserTranscript.trim()) {
        await submitAnswerText(browserTranscript);
        return;
      }

      const transcript = await transcribeAudio(sessionId, audioBlob);
      await submitAnswerText(transcript);
    } catch (error) {
      console.error("Failed to submit recorded answer", error);
      const fallbackText = browserTranscript.trim() || browserTranscriptRef.current.trim();
      if (fallbackText) {
        await submitAnswerText(fallbackText);
      } else {
        setMicError(error instanceof Error ? error.message : "Failed to submit answer.");
      }
    } finally {
      setIsSubmitting(false);
      browserTranscriptRef.current = "";
    }
  }, [sessionId, submitAnswerText]);

  const stopRecording = useCallback(async () => {
    const recorder = recorderRef.current;
    if (!recorder) {
      cleanupRecorder();
      return;
    }

    const audioBlob = encodeWav(recorder.chunks, recorder.audioContext.sampleRate);
    stopBrowserRecognition();
    const browserTranscript = browserTranscriptRef.current.trim();
    cleanupRecorder();
    await submitRecordedAnswer(audioBlob, browserTranscript);
  }, [cleanupRecorder, stopBrowserRecognition, submitRecordedAnswer]);

  const startRecording = useCallback(async () => {
    if (!canRecord || isRecording) return;
    setMicError("");
    setLiveTranscript("");

    try {
      transcribeWithBrowser();
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          autoGainControl: true,
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
        },
      });
      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      const audioContext = new AudioContextClass();
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(4096, 1, 1);
      const chunks: Float32Array[] = [];

      processor.onaudioprocess = (event) => {
        chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
      };
      source.connect(processor);
      processor.connect(audioContext.destination);
      recorderRef.current = { audioContext, processor, source, stream, chunks };
      setIsRecording(true);
    } catch (error) {
      console.error("Unable to enable microphone", error);
      setMicError("Microphone permission failed. Please allow mic access and try again.");
      cleanupRecorder();
    }
  }, [canRecord, cleanupRecorder, isRecording, transcribeWithBrowser]);

  useEffect(() => {
    return () => {
      cancelCurrentSpeechPlayback();
      setIsPreparingSpeech(false);
      cleanupRecorder();
      cleanupBrowserRecognition();
      if (completeTimerRef.current) window.clearTimeout(completeTimerRef.current);
    };
  }, [cancelCurrentSpeechPlayback, cleanupBrowserRecognition, cleanupRecorder]);

  return (
    <div style={{ minHeight: "100vh", background: "#0f0f0f", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", fontFamily: "sans-serif", color: "white", padding: "2rem" }}>
      <div style={{ textAlign: "center", marginBottom: "2rem" }}>
        <h1 style={{ fontSize: "1.5rem", fontWeight: 500, margin: 0 }}>Interview - {role}</h1>
        <p style={{ color: "#888", margin: "0.5rem 0 0" }}>Candidate: {candidateName}</p>
      </div>

      <div style={{ width: 120, height: 120, borderRadius: "50%", background: "#1a1a2e", border: "2px solid #333", display: "flex", alignItems: "center", justifyContent: "center", marginBottom: "1.5rem", fontSize: "2.5rem" }}>
        A
      </div>

      <p style={{ color: isRecording || isSpeaking ? "#bfdbfe" : "#22c55e", fontSize: "1.1rem", marginBottom: "1rem" }}>
        {statusMessage}
      </p>

      <p style={{ color: "#cbd5e1", fontSize: "0.95rem", margin: "0 0 1.5rem", maxWidth: 560, textAlign: "center" }}>
        {displayedPrompt}
      </p>

      {interviewerGuidance && (
        <p style={{ color: "#93c5fd", fontSize: "0.92rem", margin: "0 0 1.5rem", maxWidth: 560, textAlign: "center" }}>
          {interviewerGuidance}
        </p>
      )}

      <button
        type="button"
        onClick={() => {
          if (!hasPlayedOpening) {
            void playOpeningPrompt();
          } else if (isRecording) {
            void stopRecording();
          } else {
            void startRecording();
          }
        }}
        disabled={
          isPreparingSpeech ||
          isSpeaking ||
          isSubmitting ||
          (!hasPlayedOpening ? false : !canRecord && !isRecording)
        }
        style={{
          border: "1px solid #3b82f6",
          borderRadius: 8,
          background: isRecording ? "#dc2626" : !hasPlayedOpening || canRecord ? "#2563eb" : "#374151",
          color: "white",
          cursor:
            isPreparingSpeech ||
            isSpeaking ||
            isSubmitting ||
            (!hasPlayedOpening ? false : !canRecord && !isRecording)
              ? "not-allowed"
              : "pointer",
          fontSize: "1rem",
          fontWeight: 600,
          marginBottom: "1rem",
          minWidth: 180,
          padding: "0.75rem 1rem",
        }}
      >
        {isPreparingSpeech
          ? "Preparing..."
          : isSubmitting
          ? "Analyzing..."
          : isRecording
          ? "Submit answer"
          : hasPlayedOpening
          ? "Start answer"
          : "Play question"}
      </button>

      {liveTranscript && (
        <p style={{ color: "#cbd5e1", fontSize: "0.95rem", margin: "0 0 1rem", maxWidth: 520, textAlign: "center" }}>
          {liveTranscript}
        </p>
      )}

      {micError && (
        <p style={{ color: "#fca5a5", fontSize: "0.9rem", margin: 0 }}>{micError}</p>
      )}

      {isComplete && (
        <div style={{ position: "absolute", inset: 0, background: "rgba(0,0,0,0.85)", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "1rem" }}>
          <div style={{ fontSize: "3rem" }}>✓</div>
          <h2 style={{ fontSize: "1.5rem", margin: 0 }}>Interview Complete</h2>
          <p style={{ color: "#888" }}>Loading your results...</p>
        </div>
      )}
    </div>
  );
}

function RealtimeInterviewRoom({
  sessionId,
  candidateName,
  role,
  onComplete,
}: Omit<Props, "livekitUrl" | "livekitToken" | "initialQuestion" | "voiceMode">) {
  const { state, audioTrack } = useVoiceAssistant();
  const [isComplete, setIsComplete] = useState(false);
  const [statusError, setStatusError] = useState("");
  const completeTimerRef = useRef<number | null>(null);

  useEffect(() => {
    const pollSession = async () => {
      try {
        const response = await fetch(`${API_BASE}/session/${sessionId}`);
        if (!response.ok) return;
        const data = (await response.json()) as { status?: string };
        if (data.status === "completed") {
          setIsComplete(true);
          completeTimerRef.current = window.setTimeout(() => onComplete(sessionId), 3000);
        }
      } catch {
        setStatusError("Unable to check interview status.");
      }
    };

    const interval = window.setInterval(() => void pollSession(), 5000);
    void pollSession();
    return () => {
      window.clearInterval(interval);
      if (completeTimerRef.current) window.clearTimeout(completeTimerRef.current);
    };
  }, [onComplete, sessionId]);

  const stateKey = String(state ?? "connecting").toLowerCase();
  const statusMessage =
    stateKey === "speaking"
      ? "Alex is speaking..."
      : stateKey === "listening"
      ? "Alex is listening..."
      : stateKey === "thinking"
      ? "Alex is thinking..."
      : "Connecting to Alex...";

  return (
    <div style={{ minHeight: "100vh", background: "#0f0f0f", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", fontFamily: "sans-serif", color: "white", padding: "2rem" }}>
      <RoomAudioRenderer />

      <div style={{ textAlign: "center", marginBottom: "2rem" }}>
        <h1 style={{ fontSize: "1.5rem", fontWeight: 500, margin: 0 }}>Interview - {role}</h1>
        <p style={{ color: "#888", margin: "0.5rem 0 0" }}>Candidate: {candidateName}</p>
      </div>

      <div style={{ width: 120, height: 120, borderRadius: "50%", background: "#1a1a2e", border: "2px solid #333", display: "flex", alignItems: "center", justifyContent: "center", marginBottom: "1.5rem", fontSize: "2.5rem" }}>
        A
      </div>

      {stateKey === "speaking" && audioTrack && (
        <div style={{ marginBottom: "1.5rem", width: 200 }}>
          <BarVisualizer state={state} barCount={7} trackRef={audioTrack} style={{ height: 48 }} />
        </div>
      )}

      <p style={{ color: stateKey === "listening" ? "#22c55e" : "#bfdbfe", fontSize: "1.1rem", marginBottom: "1rem" }}>
        {statusMessage}
      </p>

      {statusError && (
        <p style={{ color: "#fca5a5", fontSize: "0.9rem", margin: 0 }}>{statusError}</p>
      )}

      {isComplete && (
        <div style={{ position: "absolute", inset: 0, background: "rgba(0,0,0,0.85)", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: "1rem" }}>
          <div style={{ fontSize: "3rem" }}>✓</div>
          <h2 style={{ fontSize: "1.5rem", margin: 0 }}>Interview Complete</h2>
          <p style={{ color: "#888" }}>Loading your results...</p>
        </div>
      )}
    </div>
  );
}

export default function VoiceInterview({
  livekitUrl,
  livekitToken,
  sessionId,
  candidateName,
  role,
  initialQuestion,
  voiceMode = "manual",
  onComplete,
}: Props) {
  const livekitConnectionKey = `${sessionId}:${livekitUrl}:${livekitToken}`;
  const [failedLivekitConnectionKey, setFailedLivekitConnectionKey] = useState<
    string | null
  >(null);
  const livekitFailed = failedLivekitConnectionKey === livekitConnectionKey;

  if (voiceMode === "realtime" && livekitUrl && livekitToken && !livekitFailed) {
    return (
      <LiveKitRoom
        serverUrl={livekitUrl}
        token={livekitToken}
        connect={true}
        audio={true}
        video={false}
        onError={(error) => {
          console.error("LiveKit connection error", error);
          setFailedLivekitConnectionKey(livekitConnectionKey);
        }}
      >
        <RealtimeInterviewRoom
          sessionId={sessionId}
          candidateName={candidateName}
          role={role}
          onComplete={onComplete}
        />
      </LiveKitRoom>
    );
  }

  return (
    <InterviewRoom
      sessionId={sessionId}
      candidateName={candidateName}
      role={role}
      initialQuestion={initialQuestion}
      onComplete={onComplete}
    />
  );
}
