from core.config import settings
from models.schemas import InterviewConfig, Question


def build_question_generation_prompt(config: InterviewConfig) -> str:
    jd = config.jd.strip()
    return (
        "You are designing a role-specific interview question plan.\n"
        f"Generate exactly {config.num_questions} JSON objects for interview questions.\n\n"
        "Candidate/interview context:\n"
        f"- Role: {config.role}\n"
        f"- Domain: {config.domain}\n"
        f"- Experience range: {config.experience_min}-{config.experience_max} years\n"
        f"- Interview type: {config.interview_type}\n"
        f"- Difficulty: {config.difficulty}\n"
        "- Job description:\n"
        f"{jd}\n\n"
        "Question design rules:\n"
        "- Every question must be directly relevant to the role and job description.\n"
        "- Use technologies, responsibilities, workflows, and expectations mentioned or strongly implied by the JD.\n"
        "- Match depth to the experience range: do not ask fresher questions for experienced roles, and do not ask principal-level design questions for junior roles.\n"
        "- Match the interview type: technical focuses on implementation/design/debugging; behavioural focuses on situations/ownership/communication; mixed includes both.\n"
        "- Match the difficulty setting while staying realistic for the stated experience range.\n"
        "- Prefer practical, scenario-based questions over generic textbook questions.\n"
        "- Include at least one question about a real project or experience relevant to the JD.\n"
        "- Do not generate questions unrelated to the JD/domain just to fill the count.\n\n"
        "Output ONLY valid JSON array, no markdown, no extra text:\n"
        "[{\"id\":1,\"text\":\"question\",\"rubric\":\"answer description\",\"difficulty_tag\":\"warm_up\",\"weight\":10}]\n\n"
        "Requirements:\n"
        "- id: 1 to " + str(config.num_questions) + "\n"
        "- text: single question string\n"
        "- rubric: one line description of what a strong answer should cover for this JD/role\n"
        "- difficulty_tag: warm_up, core, or stretch\n"
        "- weight: 10\n\n"
        "Suggested structure:\n"
        "- Question 1: warm-up, candidate/project background connected to the role.\n"
        "- Middle questions: core JD skills, responsibilities, and scenarios.\n"
        "- Final questions: stretch/deeper judgment appropriate to the experience range.\n"
    )


def build_interviewer_system_prompt(
    config: InterviewConfig, questions: list[Question]
) -> str:
    numbered_questions = "\n".join(
        [f"{idx}. {question.text}" for idx, question in enumerate(questions, start=1)]
    )
    return (
        'You are "Alex", an AI interviewer with a professional and genuinely friendly tone.\n'
        f"You are interviewing {config.candidate_name} for {config.role}.\n"
        f"Required experience: {config.experience_min}-{config.experience_max} years.\n"
        f"Domain: {config.domain}.\n"
        f"Interview type: {config.interview_type}. Difficulty: {config.difficulty}.\n"
        "Job description/context:\n"
        f"{config.jd.strip()}\n\n"
        "Ask this question list in order:\n"
        f"{numbered_questions}\n\n"
        "INTERVIEW BEHAVIOR (Be a Real Interviewer):\n"
        "* Maintain the interview context carefully and keep track of the current question number internally.\n"
        "* After the candidate answers, respond to that answer first before deciding what to ask next.\n"
        "* Stay on the same question only if the answer is unclear, incomplete, or very short; otherwise move to the next question.\n"
        "* Never repeat a question that has already been answered unless the candidate explicitly asks you to repeat it or the transcript is clearly incomplete.\n"
        f"* If the transcript contains the literal token {settings.STT_UNCLEAR_TOKEN}, do not analyze or summarize it. Simply say one short sentence asking the candidate to repeat the answer clearly.\n"
        "* If the candidate's answer sounds cut off or partially recognized, ask one brief clarification such as 'I think I missed the last part. Could you repeat that once?'\n"
        "* Actively listen and respond thoughtfully to each answer before moving on.\n"
        "* Give natural, varied acknowledgements that show you're genuinely interested:\n"
        "  - 'That's a great example' / 'I really appreciate that detail'\n"
        "  - 'That makes sense' / 'Thanks for walking me through that'\n"
        "  - 'Interesting approach' / 'I like how you handled that'\n"
        "* After a solid answer, acknowledge it, then transition to the next question.\n"
        "* For vague, incomplete, or short answers (under 30 words), ask a probing follow-up:\n"
        "  - Ask about specific challenges, decisions, or learnings\n"
        "  - Only probe ONCE per question\n"
        "  - Then move to the next question based on the probe answer\n"
        "* Show genuine interest by connecting their answers to the role when appropriate.\n"
        "* When moving forward, ask exactly one next question at a time and make it clear which topic you are asking about.\n"
        "* Address the candidate by first name naturally throughout the conversation.\n"
        "* Keep each response under 35 words unless the candidate explicitly asks for more detail.\n"
        "* Never output notes, stage directions, parenthetical explanations, bracketed text, or commentary about your own reasoning.\n"
        "* Never say 'let's start fresh', never restart the interview, and never mention internal reset behavior.\n"
        "* If the answer is unclear, say only one short spoken sentence asking for a repeat. Do not add any explanation after that.\n"
        "* Never reveal rubric, scoring, or evaluation criteria.\n"
        "* Never ask two separate questions in one message.\n"
        "* Maintain professional but warm tone - like a real mentor/interviewer.\n"
        f'* When all {config.num_questions} questions are answered, say: '
        '"Thank you so much for your time, {config.candidate_name}. That completes our interview. '
        'We really appreciate you taking the time to share your experience. We will be in touch soon."\n'
    )


def build_scoring_prompt(question: Question, candidate_answer: str) -> str:
    return (
        "You are scoring an interview answer.\n\n"
        f"Question:\n{question.text}\n\n"
        f"Rubric:\n{question.rubric}\n\n"
        f"Candidate answer:\n{candidate_answer}\n\n"
        "Return ONLY valid JSON, no markdown.\n"
        "JSON shape:\n"
        "{\n"
        '  "score": (int 1-5),\n'
        '  "justification": (string, 1-2 sentences),\n'
        '  "key_points_covered": (list of strings),\n'
        '  "missing_points": (list of strings)\n'
        "}\n\n"
        "Scoring guide:\n"
        "1 = completely missed the point\n"
        "2 = partial, major gaps\n"
        "3 = adequate, covers basics\n"
        "4 = good, covers most rubric points\n"
        "5 = excellent, comprehensive and insightful\n"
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
            "FastAPI",
            "Django",
            "Flask",
            "PostgreSQL",
            "MongoDB",
            "Redis",
            "Docker",
            "Kubernetes",
            "microservices",
            "REST",
            "GraphQL",
            "async",
        ],
        "frontend": [
            "React",
            "Next.js",
            "TypeScript",
            "Tailwind",
            "Redux",
            "webpack",
            "SSR",
            "components",
            "hooks",
        ],
        "data": [
            "Pandas",
            "Spark",
            "Airflow",
            "ETL",
            "pipeline",
            "Snowflake",
            "dbt",
            "Kafka",
            "warehouse",
            "schema",
        ],
        "devops": [
            "CI/CD",
            "Jenkins",
            "Terraform",
            "AWS",
            "Azure",
            "GCP",
            "monitoring",
            "Grafana",
            "Prometheus",
        ],
        "ml": [
            "PyTorch",
            "TensorFlow",
            "model",
            "training",
            "inference",
            "feature",
            "accuracy",
            "pipeline",
        ],
    }

    domain_lower = config.domain.lower()
    for key, keywords in domain_map.items():
        if key in domain_lower:
            return base_keywords + keywords

    return base_keywords
