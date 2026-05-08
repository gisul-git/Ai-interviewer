export interface InterviewConfig {
  role: string;
  jd: string;
  experience_min: number;
  experience_max: number;
  domain: string;
  interview_type: "technical" | "behavioural" | "mixed";
  difficulty: "easy" | "medium" | "hard";
  num_questions: number;
  candidate_name: string;
}

export interface Question {
  id: number;
  text: string;
  difficulty_tag: "warm_up" | "core" | "stretch";
  weight: number;
}

export interface Turn {
  role: "interviewer" | "candidate";
  text: string;
  timestamp: string;
}

export interface SetupResponse {
  session_id: string;
  candidate_name: string;
  role: string;
  questions_count: number;
  questions?: Question[];
  livekit_url?: string;
  livekit_token?: string;
  room_name?: string;
  voice_mode?: "manual" | "realtime";
}

export interface ChatResponse {
  reply: string;
  is_complete: boolean;
  turn_count: number;
  analysis?: string;
  decision?: "STRONG" | "PARTIAL" | "WEAK" | "NO_ANSWER" | "CLARIFICATION_REQUEST";
  action?: "FOLLOW_UP" | "REASK" | "NEXT_QUESTION" | "CLARIFY";
  message?: string;
  current_question?: string;
  active_prompt?: string;
  base_question?: string;
  key_points_from_answer?: string[];
  follow_up_count?: number;
  next_question?: string;
}

export interface ScoreData {
  score: number;
  justification: string;
  key_points_covered: string[];
  missing_points: string[];
}

export interface ScoresResponse {
  session_id: string;
  scores: Record<string, ScoreData>;
  summary_scores?: {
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
}
