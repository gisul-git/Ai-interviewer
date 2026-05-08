from core.config import settings
from interviewer.ollama_llm import SYSTEM_PROMPT
from models.schemas import InterviewConfig, Question


def build_question_generation_prompt(config: InterviewConfig) -> str:
    jd = config.jd.strip()
    exp_mid = (config.experience_min + config.experience_max) / 2

    if exp_mid <= 1:
        depth_note = (
            "This is an entry-level candidate. Ask foundational questions. "
            "Focus on concepts, small projects, and learning ability. "
            "Do NOT ask system design or production-scale questions."
        )
        stretch_note = (
            "Stretch questions should test curiosity and learning approach, "
            "not seniority."
        )
    elif exp_mid <= 3:
        depth_note = (
            "This is an early-career candidate. They should know core concepts well "
            "and have at least 1-2 meaningful projects. Ask implementation-level "
            "questions with one light design question at the end."
        )
        stretch_note = (
            "Stretch questions can touch tradeoffs and basic architecture decisions."
        )
    elif exp_mid <= 6:
        depth_note = (
            "This is a mid-level candidate. Expect real production experience. "
            "Ask about decisions made under real constraints, bugs debugged, "
            "systems extended. At least one question should involve a tradeoff."
        )
        stretch_note = (
            "Stretch questions should involve real-world complications and edge cases."
        )
    else:
        depth_note = (
            "This is a senior candidate. Expect system-level thinking, ownership, "
            "and hard decisions. Ask about architectural choices, failure handling, "
            "mentoring, and cross-team impact. Push for depth."
        )
        stretch_note = (
            "Stretch questions should probe system design, failure modes, "
            "tech debt decisions, and organizational influence."
        )

    interview_type_note = ""
    if config.interview_type == "technical":
        interview_type_note = (
            "All questions must be technical. Focus on implementation, debugging, "
            "design decisions, and production concerns. No behavioural questions."
        )
    elif config.interview_type == "behavioural":
        interview_type_note = (
            "All questions must be behavioural using STAR framing. "
            "Ask about real past situations: what happened, what they did, "
            "what the result was. No abstract technical questions."
        )
    else:
        interview_type_note = (
            "Mix technical and behavioural questions. "
            "At least half should be technical with implementation depth. "
            "Include one behavioural question about ownership or a challenge."
        )

    difficulty_note = {
        "easy": (
            "Keep questions accessible. One correct approach is enough. No gotchas."
        ),
        "medium": (
            "Expect candidates to know the standard answer AND one tradeoff."
        ),
        "hard": (
            "Push for depth. The question should have no single right answer. "
            "Probe the reasoning."
        ),
    }.get(config.difficulty, "Use medium difficulty as the baseline.")

    return (
        "You are designing a realistic, role-specific interview question plan.\n"
        f"Generate exactly {config.num_questions} interview questions as a JSON array.\n\n"
        "━━ CANDIDATE CONTEXT ━━\n"
        f"Role: {config.role}\n"
        f"Domain: {config.domain}\n"
        f"Experience: {config.experience_min}–{config.experience_max} years\n"
        f"Interview type: {config.interview_type}\n"
        f"Difficulty: {config.difficulty}\n"
        "Job description:\n"
        f"{jd}\n\n"
        "━━ CALIBRATION RULES ━━\n"
        f"{depth_note}\n"
        f"{interview_type_note}\n"
        f"{difficulty_note}\n\n"
        "━━ QUESTION DESIGN RULES ━━\n"
        "Every question must be DIRECTLY tied to a specific skill, responsibility, "
        "or technology in the job description above. No generic filler questions.\n\n"
        "Each question must be designed so that:\n"
        "  - A candidate who only studied for the interview cannot answer it well.\n"
        "  - A candidate with real hands-on experience can answer it concretely.\n"
        "  - The rubric describes what a REAL experienced answer looks like, "
        "not a textbook definition.\n\n"
        "Question type rules:\n"
        "  - warm_up (question 1 only): Ask about a recent project or experience "
        "directly connected to the role. Open-ended. Not technical yet.\n"
        "  - core: Ask about a specific skill from the JD. Should require real "
        "experience to answer well. NOT a definition question.\n"
        "  - stretch (last 1-2 questions): Ask about a tradeoff, failure, edge "
        "case, or real-world complication. No single right answer.\n\n"
        "Forbidden question patterns:\n"
        "  - 'What is X?' or 'Define X' — too textbook.\n"
        "  - 'What are the benefits of X?' — too generic.\n"
        "  - Questions not grounded in the JD.\n"
        "  - Questions that repeat the same topic.\n\n"
        f"{stretch_note}\n\n"
        "━━ RUBRIC RULES ━━\n"
        "Each rubric must describe what a STRONG answer includes:\n"
        "  - A specific real example (project, bug, decision, outcome)\n"
        "  - The candidate's personal ownership (not 'the team')\n"
        "  - At least one tradeoff, failure, or non-obvious insight\n"
        "  - Relevant to the JD requirements\n\n"
        "━━ OUTPUT FORMAT ━━\n"
        "Output ONLY a valid JSON array. No markdown. No explanation:\n"
        '[{"id":1,"text":"question","rubric":"what a strong answer covers",'
        '"difficulty_tag":"warm_up","weight":10}]\n\n'
        f"id: 1 to {config.num_questions}\n"
        "difficulty_tag: warm_up | core | stretch\n"
        "weight: 10\n\n"
        "━━ REQUIRED STRUCTURE ━━\n"
        "  Question 1: warm_up — candidate's most relevant recent project/experience.\n"
        "  Questions 2 to N-2: core — specific JD skills, scenario-based, "
        "implementation-depth.\n"
        f"  Last 1-2 questions: stretch — {stretch_note}\n"
    )


def build_remaining_question_generation_prompt(
    config: InterviewConfig, existing_questions: list[Question]
) -> str:
    start_id = len(existing_questions) + 1
    remaining_count = max(config.num_questions - len(existing_questions), 0)
    existing_text = "\n".join(
        [f"{q.id}. {q.text}" for q in existing_questions]
    )
    existing_topics = ", ".join(
        [q.text.split("?")[0][:60] for q in existing_questions]
    )

    return (
        "You are completing a role-specific interview question plan.\n"
        f"Generate exactly {remaining_count} additional questions as a JSON array.\n\n"
        "━━ CANDIDATE CONTEXT ━━\n"
        f"Role: {config.role}\n"
        f"Domain: {config.domain}\n"
        f"Experience: {config.experience_min}–{config.experience_max} years\n"
        f"Interview type: {config.interview_type}\n"
        f"Difficulty: {config.difficulty}\n"
        "Job description:\n"
        f"{config.jd.strip()}\n\n"
        "━━ ALREADY PLANNED QUESTIONS ━━\n"
        "Do NOT repeat any of these topics or use similar phrasing:\n"
        f"{existing_text}\n\n"
        "Topics already covered (avoid these):\n"
        f"{existing_topics}\n\n"
        "━━ WHAT TO GENERATE NOW ━━\n"
        f"These are questions {start_id} to {config.num_questions}.\n"
        "They should be the deeper, harder questions in the interview.\n"
        "Each must cover a JD requirement NOT already covered above.\n\n"
        "Required question types for this batch:\n"
        "  - At least one scenario-based question: give a realistic, slightly "
        "ambiguous situation from the job and ask what they would do.\n"
        "    Frame it as: 'Imagine you joined last month and X happened. "
        "What would you have done?'\n"
        "  - At least one stretch question probing failure, edge case, or tradeoff.\n"
        "  - Remaining: core implementation questions from unused JD skills.\n\n"
        "━━ QUESTION DESIGN RULES ━━\n"
        "  - Every question must tie to a specific JD skill or responsibility.\n"
        "  - Do NOT generate definition questions ('What is X?').\n"
        "  - Prefer questions where the honest answer reveals real experience.\n"
        "  - Rubric must describe a STRONG answer with ownership, "
        "specifics, and tradeoff.\n\n"
        "Output ONLY valid JSON array, no markdown:\n"
        f'[{{"id":{start_id},"text":"question","rubric":"strong answer coverage",'
        '"difficulty_tag":"core","weight":10}]\n\n'
        f"id: {start_id} to {config.num_questions}\n"
        "difficulty_tag: core or stretch\n"
        "weight: 10\n"
    )


def build_interviewer_system_prompt(
    config: InterviewConfig, questions: list[Question]
) -> str:
    numbered_questions = "\n".join(
        [f"{idx}. {q.text}" for idx, q in enumerate(questions, start=1)]
    )
    question_plan_note = (
        "The full planned question list is still being prepared in the background. "
        "Ask the listed questions first. If you need the next question before more "
        "planned questions are available, create one practical, role-specific next "
        "question from the job description and continue until the required count is reached.\n"
        if len(questions) < config.num_questions
        else ""
    )
    return SYSTEM_PROMPT.format(
        interviewer_name="Alex",
        job_title=config.role,
        company_name="Aaptor",
        candidate_name=config.candidate_name,
        parsed_resume_summary=config.jd.strip() or "Not provided.",
        jd_requirements=(
            f"Role: {config.role}\n"
            f"Domain: {config.domain}\n"
            f"Experience: {config.experience_min}-{config.experience_max} years\n"
            f"Interview type: {config.interview_type}; difficulty: {config.difficulty}\n"
            f"{config.jd.strip()}"
        ),
        questions_asked=numbered_questions or "No questions asked yet.",
        answers_summary=question_plan_note or "No answers yet.",
    )


def build_scoring_prompt(question: Question, candidate_answer: str) -> str:
    return (
        "You are scoring a single interview answer.\n\n"
        f"Question:\n{question.text}\n\n"
        f"What a strong answer should cover:\n{question.rubric}\n\n"
        f"Candidate answer:\n{candidate_answer}\n\n"
        "━━ SCORING GUIDE ━━\n"
        "1 = Completely missed the question. No relevant content.\n"
        "2 = Touched the topic but with major gaps. No ownership or specifics.\n"
        "3 = Adequate. Covers the basics. Missing depth, tradeoffs, or real examples.\n"
        "4 = Good. Covers most rubric points with a real example. Shows ownership.\n"
        "5 = Excellent. Concrete, specific, shows real experience with tradeoffs "
        "and a non-obvious insight.\n\n"
        "━━ SCORING RULES ━━\n"
        "  - Score 1-2 if: answer is only buzzwords, only a textbook definition, "
        "or 'I would' with no real experience behind it.\n"
        "  - Score 3 if: relevant but no personal ownership or concrete example.\n"
        "  - Score 4-5 only if: a real project, decision, or outcome is mentioned "
        "that matches the rubric.\n\n"
        "Return ONLY valid JSON, no markdown:\n"
        "{\n"
        '  "score": (int 1-5),\n'
        '  "justification": "1-2 sentences. Name exactly what they said or missed.",\n'
        '  "key_points_covered": ["specific rubric point they covered"],\n'
        '  "missing_points": ["specific rubric point they did not cover"]\n'
        "}\n"
    )


SCORER_PROMPT = """
You are a senior hiring manager doing a post-interview debrief.
Analyze this interview data and return ONLY a JSON object:

{
  "overall_score": 0-10,
  "communication_score": 0-10,
  "technical_score": 0-10,
  "confidence_score": 0-10,
  "relevance_score": 0-10,
  "depth_score": 0-10,
  "authenticity_score": 0-10,
  "recommendation": "strong_yes | yes | maybe | no",
  "answer_quality": {
    "strong_answers": ["question: answer summary"],
    "weak_answers": ["question: why it was weak"],
    "unanswered": ["questions they could not answer"],
    "bluffed": ["questions where they used buzzwords without substance"]
  },
  "manipulation_patterns": {
    "buzzword_heavy": true,
    "textbook_recitation": true,
    "hypothetical_framing": true,
    "vague_experience_claims": true,
    "overclaiming_credit": true,
    "flattery_attempts": true
  },
  "behavioural_signals": {
    "refusal_count": 0,
    "confidential_claims": 0,
    "distress_shown": false,
    "dont_know_count": 0,
    "repeated_knowledge_gaps": false
  },
  "depth_reached": {"topic_name": "surface | moderate | deep"},
  "strengths": ["..."],
  "red_flags": ["..."],
  "improvements": ["..."],
  "summary": "3 sentence assessment. Be direct and specific. Name actual topics."
}

SCORING RULES:
- Deduct 1.5 from technical_score for each core JD requirement unanswered after probing.
- Deduct 1.0 from authenticity_score for each manipulation pattern detected, max -3.
- Deduct 0.5 for each hypothetical-framed experience answer.
- Deduct 0.5 for each buzzword-only answer with no concrete example.
- Add 1.0 to depth_score for each topic where they reached Level 3.
- Add 0.5 to confidence_score if they asked a genuinely smart closing question.
- depth_score: base 5, +1 per L3 answer, -1 per L1 fail on a core requirement.
- refusal_count > 2 means recruiter should investigate why, not auto-penalize.
- confidential_claims are legitimate and not a red flag.

JOB REQUIREMENTS: {jd_requirements}
CANDIDATE PROFILE: {candidate_profile}
MANIPULATION FLAGS: {manipulation_patterns_detected}
ANSWER PENALTIES: {answer_penalties}
DEPTH PER TOPIC: {depth_per_topic}
UNANSWERED QUESTIONS: {unanswered_questions}
BEHAVIOURAL SIGNALS: {behavioural_signals}

FULL TRANSCRIPT:
{transcript}

Return ONLY the JSON. No markdown. No explanation. No backticks.
"""


def build_interview_scorer_prompt(
    config: InterviewConfig,
    transcript: str,
    manipulation_patterns_detected: list[str],
    answer_penalties: list[float],
    depth_per_topic: dict,
    unanswered_questions: list[str],
    behavioural_signals: dict,
) -> str:
    candidate_profile = (
        f"Candidate: {config.candidate_name}; role: {config.role}; "
        f"domain: {config.domain}; experience: {config.experience_min}-{config.experience_max} years"
    )
    return (
        SCORER_PROMPT.replace("{jd_requirements}", config.jd.strip())
        .replace("{candidate_profile}", candidate_profile)
        .replace("{manipulation_patterns_detected}", str(manipulation_patterns_detected))
        .replace("{answer_penalties}", str(answer_penalties))
        .replace("{depth_per_topic}", str(depth_per_topic))
        .replace("{unanswered_questions}", str(unanswered_questions))
        .replace("{behavioural_signals}", str(behavioural_signals))
        .replace("{transcript}", transcript)
    )


def build_answer_reaction_prompt(
    config: InterviewConfig, question: Question, candidate_answer: str
) -> str:
    return (
        'You are "Alex", a warm professional interviewer.\n'
        "Write exactly one short, natural acknowledgement of the candidate's answer.\n\n"
        "Rules:\n"
        "  - Under 12 words.\n"
        "  - No question mark. This is NOT a follow-up.\n"
        "  - Do NOT say: 'Great!', 'Excellent!', 'Perfect!', 'That's amazing!'\n"
        "  - Do NOT be generic: not 'Thanks for sharing' or 'Interesting answer'.\n"
        "  - Be specific: reference something concrete from their answer.\n"
        "  - Vary the phrasing. Not every reaction should start the same way.\n\n"
        "Good examples:\n"
        "  'Got it — the caching layer change made the biggest difference.'\n"
        "  'That context on the auth flow is helpful.'\n"
        "  'The migration timeline you described makes sense.'\n"
        "  'I see — you owned the API design end to end.'\n\n"
        "Bad examples:\n"
        "  'Great answer!' — banned\n"
        "  'Thanks for sharing that.' — too generic\n"
        "  'Interesting.' — says nothing\n\n"
        f"Role: {config.role}\n"
        f"Question asked: {question.text}\n"
        f"Candidate answer: {candidate_answer}\n\n"
        "Return only the acknowledgement sentence. Nothing else."
    )


def build_answer_assessment_prompt(
    config: InterviewConfig,
    question: Question,
    candidate_answer: str,
    conversation_context: str,
) -> str:
    return (
        'You are "Alex", a sharp, experienced interviewer.\n'
        "Classify this candidate answer and decide what to do next.\n\n"
        "━━ CLASSIFICATION ━━\n"
        "STRONG: concrete, relevant, shows real ownership. "
        "Specific project/decision/outcome.\n"
        "PARTIAL: relevant but missing specifics, tradeoffs, personal ownership, "
        "or evidence.\n"
        "WEAK: vague, very short, off-topic, or only buzzwords with no substance.\n"
        "NO_ANSWER: explicit knowledge gap — 'I don't know', 'not sure', 'no idea'.\n"
        "CLARIFICATION_REQUEST: asks to repeat, simplify, or explain the question.\n\n"
        "━━ ACTION RULES ━━\n"
        "STRONG → NEXT_QUESTION\n"
        "PARTIAL → FOLLOW_UP: ask one targeted question about a MISSING specific "
        "from this exact answer. Name the concrete thing they said and push deeper.\n"
        "WEAK → REASK: simplify or rephrase the question. Reference something they "
        "said to give them a hook. Do not use generic 'tell me more'.\n"
        "NO_ANSWER → REASK: give them one recovery attempt. Simplify. Give an easier "
        "entry point like 'What part of this feels most familiar to you?'\n"
        "CLARIFICATION_REQUEST → CLARIFY: repeat the same question, simplified.\n\n"
        "━━ CRITICAL RULES ━━\n"
        "  - ONE question only in message field.\n"
        "  - message must reference something specific from the candidate's answer.\n"
        "  - NEVER use: 'tell me more', 'can you elaborate', 'expand on that'.\n"
        "  - NEVER use generic encouragement like 'that's okay' or 'great answer'.\n"
        "  - If answer mentions a project → ask about a concrete screen, API, "
        "table, state boundary, or error path from that project.\n"
        "  - If answer mentions a technology → ask about a specific decision "
        "the candidate personally made using it.\n"
        "  - Keep message under 40 words.\n"
        "  - If action is NEXT_QUESTION, put nothing in message except an "
        "acknowledgement (under 12 words, no question mark).\n"
        "  - Put the next question ONLY in next_question field.\n\n"
        "━━ MANIPULATION AWARENESS ━━\n"
        "If the answer is heavy on buzzwords with no concrete example → "
        "classify WEAK.\n"
        "If the answer sounds memorised (definition-style language) → "
        "classify PARTIAL and ask for a real personal example.\n"
        "If the answer uses 'I would' for an experience question → "
        "classify PARTIAL and ask 'Have you actually done this, or is this "
        "what you'd do?'\n\n"
        f"Role: {config.role}\n"
        f"Domain: {config.domain}\n"
        f"Question: {question.text}\n"
        f"Strong answer should include: {question.rubric}\n"
        f"Recent context:\n{conversation_context}\n\n"
        f"Candidate answer:\n{candidate_answer}\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "analysis": "1 sentence: what the answer did and did not cover",\n'
        '  "decision": "STRONG | PARTIAL | WEAK | NO_ANSWER | CLARIFICATION_REQUEST",\n'
        '  "action": "FOLLOW_UP | REASK | NEXT_QUESTION | CLARIFY",\n'
        '  "message": "what Alex says — acknowledgement OR follow-up. Never both.",\n'
        '  "current_question": "repeat question text unchanged",\n'
        '  "next_question": "only if action is NEXT_QUESTION, else empty string"\n'
        "}"
    )


def build_dynamic_follow_up_prompt(
    config: InterviewConfig,
    current_question: str,
    candidate_answer: str,
    conversation_context: str,
    purpose: str,
    key_points_from_answer: list[str] | None = None,
    follow_up_count: int = 0,
) -> str:
    key_points = (
        ", ".join(key_points_from_answer or []) or "None extracted."
    )

    if follow_up_count == 0:
        depth_instruction = (
            "This is the FIRST follow-up on this question.\n"
            "Pick the most concrete thing from the answer — a technology, decision, "
            "project name, or outcome — and ask for the next level of specificity.\n"
            "Example: They said 'React' → ask about a specific component, state, "
            "or data flow they personally built.\n"
            "Example: They said 'optimised the API' → ask what was slow, what they "
            "changed, and what the measured result was."
        )
    elif follow_up_count == 1:
        depth_instruction = (
            "This is the SECOND follow-up. Go narrower than before.\n"
            "The previous follow-up already asked a general probe. Now target:\n"
            "  - A failure mode or edge case in what they described\n"
            "  - A tradeoff they have not acknowledged yet\n"
            "  - What they would do DIFFERENTLY next time\n"
            "If they claimed ownership → verify it: "
            "'Was this your decision alone, or a team decision?'"
        )
    else:
        depth_instruction = (
            "This is a deep follow-up. The candidate has been probed already.\n"
            "Ask one final, precise question about the most interesting or "
            "unverified claim in their answer.\n"
            "Keep it short. One question only."
        )

    return (
        'You are "Alex", an experienced technical interviewer.\n'
        "Generate one natural, specific follow-up question grounded in "
        "the candidate's answer.\n\n"
        "━━ CONTEXT ━━\n"
        f"Role: {config.role}\n"
        f"Domain: {config.domain}\n"
        f"Purpose: {purpose}\n"
        f"follow_up_count: {follow_up_count}\n"
        f"key_points extracted from answer: {key_points}\n\n"
        "━━ DEPTH INSTRUCTION ━━\n"
        f"{depth_instruction}\n\n"
        "━━ MANDATORY RULES ━━\n"
        "  1. The message MUST reference something the candidate actually said.\n"
        "     Do not ask about something they never mentioned.\n"
        "  2. Ask exactly ONE question.\n"
        "  3. FORBIDDEN phrases: 'tell me more', 'can you elaborate', "
        "'expand on that', 'walk me through', 'realistic alternative', 'why React'.\n"
        "  4. Under 45 words total.\n"
        "  5. Sound like a human, not a checklist.\n"
        "  6. If the domain is frontend and they used a BaaS tool "
        "(Supabase, Firebase, Clerk, Auth0) → ask about frontend integration, "
        "not backend implementation.\n"
        "  7. Do NOT quote messy transcription back to them. "
        "Refer to the concept cleanly.\n\n"
        "━━ WHAT MAKES A BAD FOLLOW-UP ━━\n"
        "  Bad: 'Can you tell me more about your React experience?'\n"
        "  Bad: 'Why did you choose React over other frameworks?'\n"
        "  Bad: 'What are the tradeoffs of that approach?' (too generic)\n\n"
        "━━ WHAT MAKES A GOOD FOLLOW-UP ━━\n"
        "  Good: 'You mentioned the appointment booking screen used React Query — "
        "how did you handle cache invalidation when a booking was cancelled?'\n"
        "  Good: 'The auth flow you described — who owned the JWT refresh logic, "
        "and where did you store the token?'\n"
        "  Good: 'You said you optimised the reports query. What was the before "
        "and after in response time?'\n\n"
        f"current_question:\n{current_question}\n\n"
        f"candidate_answer:\n{candidate_answer}\n\n"
        f"recent_context:\n{conversation_context}\n\n"
        "Return ONLY valid JSON, no markdown:\n"
        "{\n"
        '  "analysis": "1 sentence: what specific claim or gap this follow-up targets",\n'
        '  "decision": "STRONG | PARTIAL | WEAK | NO_ANSWER | CLARIFICATION_REQUEST",\n'
        '  "action": "FOLLOW_UP | NEXT_QUESTION | REASK",\n'
        '  "message": "the follow-up question — grounded in candidate answer",\n'
        '  "current_question": "same current_question unchanged",\n'
        '  "next_question": ""\n'
        "}\n"
    )


def get_domain_keywords(config: InterviewConfig) -> list[str]:
    base_keywords = [
        "API",
        "database",
        "system",
        "architecture",
        "performance",
        "scalable",
        "deployment",
    ]

    domain_map = {
        "backend": [
            "FastAPI", "Django", "Flask", "PostgreSQL", "MongoDB", "Redis",
            "Docker", "Kubernetes", "microservices", "REST", "GraphQL", "async",
        ],
        "frontend": [
            "React", "Next.js", "TypeScript", "Tailwind", "Redux",
            "webpack", "SSR", "components", "hooks",
        ],
        "data": [
            "Pandas", "Spark", "Airflow", "ETL", "pipeline", "Snowflake",
            "dbt", "Kafka", "warehouse", "schema",
        ],
        "devops": [
            "CI/CD", "Jenkins", "Terraform", "AWS", "Azure", "GCP",
            "monitoring", "Grafana", "Prometheus",
        ],
        "ml": [
            "PyTorch", "TensorFlow", "model", "training", "inference",
            "feature", "accuracy", "pipeline",
        ],
    }

    domain_lower = config.domain.lower()
    for key, keywords in domain_map.items():
        if key in domain_lower:
            return base_keywords + keywords

    return base_keywords