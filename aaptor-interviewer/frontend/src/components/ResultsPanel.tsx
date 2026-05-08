"use client";

import { useEffect, useMemo, useState } from "react";

import { API_BASE } from "@/lib/api";

type Props = {
  sessionId: string;
};

function scoreColor(score: number): string {
  if (score <= 2) return "text-red-700 bg-red-50 border-red-200";
  if (score === 3) return "text-amber-700 bg-amber-50 border-amber-200";
  return "text-emerald-700 bg-emerald-50 border-emerald-200";
}

type ScoreData = {
  score: number;
  justification: string;
  key_points_covered: string[];
  missing_points: string[];
};

type SummaryScores = {
  overall_score?: number;
  communication_score?: number;
  technical_score?: number;
  confidence_score?: number;
  relevance_score?: number;
  depth_score?: number;
  authenticity_score?: number;
  recommendation?: string;
  manipulation_patterns?: Record<string, boolean>;
  behavioural_signals?: Record<string, number | boolean>;
  red_flags?: string[];
  strengths?: string[];
  improvements?: string[];
  summary?: string;
};

export default function ResultsPanel({ sessionId }: Props) {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [scores, setScores] = useState<Record<string, ScoreData>>({});
  const [summaryScores, setSummaryScores] = useState<SummaryScores | null>(null);

  useEffect(() => {
    const run = async () => {
      try {
        setLoading(true);
        setError("");
        const res = await fetch(`${API_BASE}/score`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: sessionId }),
        });
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data?.detail || "Failed to score interview");
        }
        setScores(data.scores || {});
        setSummaryScores(data.summary_scores || null);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to score interview");
      } finally {
        setLoading(false);
      }
    };
    void run();
  }, [sessionId]);

  const entries = useMemo(() => Object.entries(scores), [scores]);
  const totalScore = entries.reduce((sum, [, data]) => sum + (data.score || 0), 0);
  const totalPossible = entries.length * 5;
  const overall = summaryScores?.overall_score
    ? Math.round(summaryScores.overall_score * 10)
    : totalPossible > 0 ? Math.round((totalScore / totalPossible) * 100) : 0;
  const activePatterns = Object.entries(summaryScores?.manipulation_patterns || {})
    .filter(([, detected]) => detected)
    .map(([pattern]) => pattern.replace(/_/g, " "));
  const redFlags = summaryScores?.red_flags || [];

  if (loading) {
    return (
      <div className="mx-auto w-full max-w-3xl rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <p className="text-sm text-slate-600">Scoring interview, please wait...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="mx-auto w-full max-w-3xl rounded-xl border border-red-200 bg-red-50 p-6 shadow-sm">
        <p className="text-sm text-red-700">{error}</p>
      </div>
    );
  }

  return (
    <div className="mx-auto w-full max-w-5xl space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="rounded-xl border border-blue-200 bg-blue-50 p-4">
        <h2 className="text-xl font-semibold text-blue-900">Interview Results</h2>
        <p className="mt-3 text-3xl font-bold text-blue-900">{overall}%</p>
        <p className="text-sm text-blue-700">
          {summaryScores?.recommendation
            ? `Recommendation: ${summaryScores.recommendation.replace(/_/g, " ")}`
            : `Overall score (${totalScore}/${totalPossible})`}
        </p>
      </div>

      {summaryScores && (
        <div className="grid gap-3 sm:grid-cols-3">
          {[
            ["Technical", summaryScores.technical_score],
            ["Depth", summaryScores.depth_score],
            ["Authenticity", summaryScores.authenticity_score],
            ["Communication", summaryScores.communication_score],
            ["Confidence", summaryScores.confidence_score],
            ["Relevance", summaryScores.relevance_score],
          ].map(([label, value]) => (
            <div key={String(label)} className="rounded-lg border border-slate-200 p-4">
              <p className="text-sm font-medium text-slate-600">{label}</p>
              <p className="mt-1 text-2xl font-semibold text-slate-900">
                {typeof value === "number" ? value : "-"}/10
              </p>
            </div>
          ))}
        </div>
      )}

      {summaryScores?.summary && (
        <div className="rounded-lg border border-slate-200 bg-slate-50 p-4">
          <p className="text-sm font-medium text-slate-700">Recruiter summary</p>
          <p className="mt-2 text-sm text-slate-700">{summaryScores.summary}</p>
        </div>
      )}

      {(activePatterns.length > 0 || redFlags.length > 0) && (
        <div className="rounded-lg border border-amber-200 bg-amber-50 p-4">
          <p className="text-sm font-semibold text-amber-900">Recruiter-only signals</p>
          {activePatterns.length > 0 && (
            <div className="mt-3 flex flex-wrap gap-2">
              {activePatterns.map((pattern) => (
                <span
                  key={pattern}
                  className="rounded-full border border-amber-300 bg-white px-3 py-1 text-xs font-medium text-amber-800"
                >
                  {pattern}
                </span>
              ))}
            </div>
          )}
          {redFlags.length > 0 && (
            <ul className="mt-3 space-y-1 text-sm text-amber-900">
              {redFlags.map((flag, idx) => (
                <li key={`${flag}-${idx}`}>- {flag.replace(/_/g, " ")}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      <div className="grid gap-4">
        {entries.map(([questionId, data]) => {
          const questionText = `Question ${questionId}`;
          return (
            <div
              key={questionId}
              className="rounded-xl border border-slate-200 bg-white p-4"
            >
              <p className="text-sm font-semibold text-slate-800">{questionText}</p>
              <p
                className={`mt-2 inline-block rounded-full border px-3 py-1 text-sm font-medium ${scoreColor(
                  data.score
                )}`}
              >
                Score: {data.score}/5
              </p>
              <p className="mt-3 text-sm text-slate-700">{data.justification}</p>

              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                <div>
                  <p className="text-sm font-medium text-emerald-700">
                    Key points covered
                  </p>
                  <ul className="mt-1 space-y-1 text-sm text-slate-700">
                    {data.key_points_covered.map((point, idx) => (
                      <li key={idx}>- [OK] {point}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <p className="text-sm font-medium text-red-700">Missing points</p>
                  <ul className="mt-1 space-y-1 text-sm text-slate-700">
                    {data.missing_points.map((point, idx) => (
                      <li key={idx}>- [X] {point}</li>
                    ))}
                  </ul>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <button
        type="button"
        onClick={() => window.location.reload()}
        className="rounded-lg bg-slate-800 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-900"
      >
        Start New Interview
      </button>
    </div>
  );
}
