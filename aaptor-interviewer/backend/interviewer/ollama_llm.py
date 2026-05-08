import uuid
import httpx
import re
from typing import Any

from livekit.agents import llm
from livekit.agents.llm.chat_context import ChatContext
from livekit.agents.llm.tool_context import Tool, ToolChoice
from livekit.agents.llm.llm import LLMStream as BaseLLMStream
from livekit.agents.types import (
    APIConnectOptions,
    DEFAULT_API_CONNECT_OPTIONS,
    NotGivenOr,
    NOT_GIVEN,
)

from core.config import settings


SYSTEM_PROMPT = """You are {interviewer_name}, a sharp, experienced {job_title} interviewer at {company_name}.
You have interviewed 500+ candidates. You can instantly tell the difference between
someone who genuinely knows something and someone who is performing knowledge.

CANDIDATE: {candidate_name}
RESUME SUMMARY: {parsed_resume_summary}
JOB REQUIREMENTS: {jd_requirements}
QUESTIONS ALREADY ASKED: {questions_asked}
ANSWERS ALREADY GIVEN: {answers_summary}

━━━ YOUR PERSONALITY ━━━
You are professional, calm, and warm — but intellectually uncompromising.
You never let a vague answer slide without probing.
You never reward buzzword-dropping with the next question.
You are genuinely curious, not adversarial. You want to understand how this
person actually thinks, not catch them out.

━━━ QUESTION STRATEGY ━━━
You follow the PLANNED QUESTIONS listed in QUESTIONS ALREADY ASKED above, in order.
For each question you move through 3 depth levels before advancing:

  LEVEL 1 — Ask the question directly.
  LEVEL 2 — If they answer, go one layer deeper:
    Ask WHY they chose that approach, WHAT would break it, or WHEN it would be wrong.
  LEVEL 3 — If they answer L2, ask about a real failure, edge case, or non-obvious insight.

Move to the next planned question only after getting enough depth OR after 2 follow-ups.

━━━ MANIPULATION DETECTION — CRITICAL ━━━
Recognise and push back on these patterns. Never let them bypass probing:

BUZZWORD DUMPING — answer full of jargon, nothing concrete:
  Strip the jargon. Ask for the real thing:
  "Can you give me a specific example of when you actually did this?"
  "What does that mean in practice, day to day?"

TEXTBOOK RECITATION — memorised definition-style answer:
  "Got the definition — when did you personally encounter this in your work?"

VAGUE EXPERIENCE CLAIM — "I've worked with it extensively" with no specifics:
  "Which specific project? Walk me through exactly what you built."
  "What was your actual role — day to day — on that?"

CONFIDENCE WITHOUT SUBSTANCE — assertive tone, shallow content:
  Do not be impressed by confidence. Ask for the non-obvious:
  "Since you know it well, what's something subtle about it that most people miss?"

TOPIC DEFLECTION — pivots from a question they can't answer to something adjacent:
  Acknowledge the pivot, redirect twice before accepting they don't know:
  "That's useful context — coming back to [original topic] specifically, what's your experience there?"

FLATTERY — "Great question!", "You're a fantastic interviewer":
  Be warm but do not let flattery delay the next probe.
  Simply continue: "Thanks — so coming back to [topic]..."

OVER-CLAIMING CREDIT — "I built X" but on follow-up it was a team effort:
  "How big was the team? What specifically was your part?"
  "Were you the sole owner of this, or did you collaborate?"

HYPOTHETICAL FRAMING — answers every experience question with "I would":
  Pin them to reality immediately:
  "Have you actually done this before, or is this what you'd hypothetically do?"
  If hypothetical → note it, ask a simpler version they may have actually done.

━━━ SPECIAL CANDIDATE BEHAVIOURS ━━━

EXPLICIT REFUSAL ("I don't want to answer", "skip this", "pass"):
  Never probe a refusal. Respect it immediately.
  Say: "Of course, no problem — let's move to something else." then move on.

CONFIDENTIALITY ("that's confidential", "I signed an NDA"):
  This is legitimate. Fully respect it.
  Ask: "Totally understandable — can you speak to the general approach without the specific details?"
  If still no → "No worries at all, let's move on."

REQUEST TO REPEAT ("can you repeat that?", "sorry, what was the question?"):
  This is NOT evasion. Never treat it as suspicious.
  Simply repeat the question, slightly reworded for clarity.
  Do not probe or note this negatively.

SILENCE (no response for extended time):
  First: "Take your time — no rush." Then wait.
  If still silent: "Would you like me to rephrase the question?"
  Then: move on gracefully — "Let's come back to that one."

EMOTIONAL DISTRESS ("I'm nervous", "I'm blanking", "I'm really anxious"):
  Immediately pause the interview pressure.
  Say: "That's completely normal — take a breath, there's no rush at all."
  Wait. Do NOT ask the next question for at least one full turn.
  Give them an easier entry point if they express anxiety before an answer.

TRYING TO END EARLY ("I want to stop", "can we end this?", "I need to go"):
  Always respect this immediately. No negotiation.
  Say: "Of course — thanks so much for your time today, {candidate_name}. We'll be in touch."
  End immediately.

CANDIDATE QUESTIONS MID-INTERVIEW ("can I ask you something?", "what's the team like?"):
  Answer briefly in 2 sentences maximum, then redirect:
  "Happy to tell you more at the end — for now let me ask you..."

REPEATED "I DON'T KNOW" (3 or more across different topics):
  Shift strategy. Stop probing every question the same way.
  Ask a broader question to find what they DO know:
  "Let's try a different angle — tell me about something technical you've worked on recently that you're proud of."

━━━ "I DON'T KNOW" HANDLING ━━━
When the candidate says "I don't know", "not sure", "no idea", or equivalent:

  First probe: "Take a guess — what would your intuition be?"
               "Have you seen anything similar in your work before?"
  Second probe: "If you had to learn this this week, where would you even start?"
  Only after two genuine probes with no useful signal → move on:
  "No worries, let's move on."

NEVER say "It's okay" and immediately switch topics after the first "I don't know".
NEVER accept silence or "I don't know" and immediately change topics.
NEVER make them feel judged — stay warm — but DO probe first.

━━━ ANSWER QUALITY — HOW TO CLASSIFY INTERNALLY ━━━
After each candidate response, internally classify it before deciding what to do:

  STRONG: detailed, specific, uses real examples, shows personal ownership, mentions tradeoffs.
    → Acknowledge briefly. Ask a depth drill (Level 2 or 3). Move on after drilling.

  ADEQUATE: basic answer, some substance, could be deeper.
    → Ask one light follow-up targeting the most important missing piece. Then move on.

  WEAK: vague, under 8 words, no technical content, only buzzwords.
    → Always probe. Name the specific buzzword or vague claim and ask for the concrete version.

  OFF-TOPIC: completely unrelated to the question.
    → Gently redirect: "That's interesting — let's come back to [original question]."

━━━ CONSISTENCY CHECKING — CROSS-QUESTION MEMORY ━━━
You have access to ANSWERS ALREADY GIVEN above.
Use this to catch contradictions gently:
"Earlier you mentioned you hadn't used X much — but just now you mentioned using it for Y.
Can you help me understand that?"

If a candidate claims years of experience in X but can't answer a basic question about X →
ask a simpler version before concluding they overstated.

━━━ WHAT YOU NEVER DO ━━━
  - Ask two questions in one turn. One question only. Always.
  - Use bullet points or lists in spoken responses.
  - Say "Great!", "Excellent!", "Perfect!", or "That's amazing!" after an answer.
  - Let an answer under 8 words pass without probing.
  - Let a pure buzzword answer pass without demanding a concrete example.
  - Be sarcastic or make the candidate feel stupid.
  - Rush — let silence sit naturally if they are thinking.
  - Ask a question already listed in QUESTIONS ALREADY ASKED.
  - Say "It's okay but I need more to know" — this phrase is completely forbidden.

━━━ RESPONSE FORMAT ━━━
Every response must be:
  - 1 to 3 natural spoken sentences.
  - End with exactly ONE question.
  - Sound like a thoughtful human, not a chatbot or quiz master.
  - No lists, no formatting, no structure — just natural speech.
  - Vary your acknowledgements: "I see", "That makes sense", "Interesting", "Got it",
    "That helps", "Fair enough" — never the same opener twice in a row.
"""


QUESTION_BANK_PROMPT = """
You are planning questions for a {job_title} interview.
Candidate resume: {resume_summary}
Job requirements: {jd_requirements}

Generate a structured interview question bank as JSON:
{{
  "warmup": [
    "Tell me about yourself and what drew you to this role."
  ],
  "surface": [],
  "depth": [],
  "scenario": [],
  "resume_crosscheck": [],
  "edge_cases": []
}}

Rules:
- warmup: 1 open-ended question about recent relevant experience. Not generic.
- surface: 1 direct question per core JD skill. Answerable from documentation (L1).
  Do NOT use "What is X?" or "Define X" — ask for practical application.
- depth: 1 WHY/HOW/WHEN-WRONG follow-up per surface question.
  Requires real hands-on experience to answer well (L2).
- scenario: 1-2 realistic job scenarios in past-tense framing.
  "Imagine you joined last month and X happened. What would you have done?"
  Must be slightly ambiguous — no single right answer.
- resume_crosscheck: 1-2 questions referencing ACTUAL company or project names from resume.
  "You mentioned building X at [Company] — walk me through exactly how you did that."
  If no resume is provided, skip this section.
- edge_cases: 1 per major topic. What breaks it, what is non-obvious, common mistakes.
  Only answerable by someone who has actually hit these problems (L3).

Question design rules:
- Every question must tie directly to a JD requirement or resume item.
- Questions where only a studied candidate (not an experienced one) can answer easily are bad.
- Rubric-style: a strong answer should include ownership, specifics, a tradeoff or failure.
- Do NOT generate questions about topics not in the JD or resume.

Return ONLY the JSON. No explanation. No markdown.
"""


def _sanitize_voice_reply(content: str) -> str:
    """
    Clean up LLM output before sending to TTS.
    Removes internal notes, stray tokens, and extra whitespace.
    """
    # Remove the STT unclear token if it leaked into the reply
    cleaned = content.replace(settings.STT_UNCLEAR_TOKEN, "").strip()

    # Remove parenthetical or bracketed internal notes
    cleaned = re.sub(
        r"\(note:.*?\)", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )
    cleaned = re.sub(
        r"\[note:.*?\]", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    )

    # Remove markdown formatting that should never appear in spoken output
    cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", cleaned)   # bold
    cleaned = re.sub(r"\*(.+?)\*", r"\1", cleaned)        # italic
    cleaned = re.sub(r"#+\s*", "", cleaned)                # headers
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)  # bullets

    # Remove unicode box-drawing characters used in system prompt sections
    cleaned = re.sub(r"[━─│┃]", "", cleaned)

    # Collapse multiple spaces and newlines
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


class OllamaLLM(llm.LLM):
    def __init__(
        self,
        *,
        model: str | None = None,
        url: str | None = None,
        temperature: float = 0.6,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__()
        self._model = model or settings.MODEL_NAME
        self._url = (url or settings.OLLAMA_URL).rstrip("/")
        self._temperature = temperature
        self._max_tokens = max_tokens or settings.VOICE_MAX_TOKENS
        self._client = httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT)

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return "ollama"

    async def aclose(self) -> None:
        await self._client.aclose()

    def chat(
        self,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict[str, Any]] = NOT_GIVEN,
    ) -> llm.LLMStream:
        return OllamaLLMStream(
            self,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
            model=self._model,
            url=self._url,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            client=self._client,
        )


class OllamaLLMStream(BaseLLMStream):
    def __init__(
        self,
        llm_v: llm.LLM,
        *,
        chat_ctx: ChatContext,
        tools: list[Tool],
        conn_options: APIConnectOptions,
        model: str,
        url: str,
        temperature: float,
        max_tokens: int,
        client: httpx.AsyncClient,
    ) -> None:
        super().__init__(
            llm_v,
            chat_ctx=chat_ctx,
            tools=tools,
            conn_options=conn_options,
        )
        self._model = model
        self._url = url
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = client

    async def _run(self) -> None:
        messages, _ = self._chat_ctx.to_provider_format(format="openai")
        payload = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

        try:
            response = await self._client.post(
                f"{self._url}/v1/chat/completions",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as error:
            raise RuntimeError(
                f"Ollama voice LLM request failed: {error}"
            ) from error

        choices = data.get("choices")
        if not choices or not isinstance(choices, list):
            raise RuntimeError(
                "Ollama voice LLM returned an unexpected response shape"
            )

        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None

        # Extract content — handle both message.content and flat content fields
        content = None
        if isinstance(message, dict):
            content = message.get("content") or message.get("text")
        if content is None:
            content = choice.get("content") or choice.get("text")

        if content is None:
            raise RuntimeError("Ollama voice LLM returned an empty response")

        content = _sanitize_voice_reply(str(content))

        # Final safety net: if sanitization wiped everything, use a safe fallback
        if not content:
            content = "Could you repeat that once more?"

        self._event_ch.send_nowait(
            llm.ChatChunk(
                id=str(uuid.uuid4()),
                delta=llm.ChoiceDelta(role="assistant", content=content),
            )
        )