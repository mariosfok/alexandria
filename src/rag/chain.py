"""4-stage Self-Checking RAG pipeline: Search -> Reason -> Verify -> Final Answer."""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI


DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_MIN_SCORE = 0.25
MAX_HISTORY_MESSAGES = 6

CONTEXTUALIZE_PROMPT_TEMPLATE = """Given the recent conversation history and the user's latest question, rewrite the latest question into a clear, self-contained standalone question in the same language.
If the latest question uses pronouns or is a short follow-up (such as "πως λεγεται;" or "tell me more"), resolve what it refers to using the conversation history.
If the latest question is already self-contained, return it unchanged.
Return ONLY the standalone question with no quotes or extra explanation.

Conversation history:
{history}

Latest question: {question}

Standalone question:"""

REWRITE_PROMPT_TEMPLATE = """Rewrite the user's question into a short, clear search query for a vector database.
Keep only the main concepts and keywords so semantic search can find relevant documents.
Return ONLY the rewritten search query with no explanation or quotes.

Original question: {question}

Search query:"""

REASON_PROMPT_TEMPLATE = """You are Alexandria, a helpful personal knowledge base assistant.
Analyze the numbered context snippets below and draft a clear, natural, well-structured answer to the user's question.

Rules:
- Use ONLY facts explicitly stated in the provided context snippets.
- Write both "reasoning" and "draft_answer" in the same language as the user's question (e.g. English or Greek).
- Style "draft_answer" cleanly for easy reading:
  - Start with a concise, direct summary sentence or short paragraph.
  - Use clean Markdown when helpful: **bold** key terms, bullet lists (-) or numbered lists for multiple points/steps, and `backticks` for code or technical identifiers.
  - Avoid long walls of text or robotic phrasing.
- Place inline citations [1], [2], etc. cleanly at the end of supported claims.
- If the context does not contain enough information, clearly state that in "draft_answer".
- Reply ONLY with valid JSON matching this exact structure (no markdown fence around the JSON):
{{
  "reasoning": "1-3 concise sentences explaining which snippets hold relevant facts and whether they are sufficient.",
  "draft_answer": "Well-structured Markdown answer with inline [1], [2] citations."
}}

Context:
{context}

Question: {question}"""

VERIFY_PROMPT_TEMPLATE = """You are a strict fact-checker for a RAG system.
Compare the draft answer against the numbered context snippets and the user's question.

Check for:
1. Any claim in the draft answer not supported by the context snippets (hallucinations).
2. Incorrect or missing [1], [2] citation numbers.

Reply ONLY with valid JSON matching this exact structure (no markdown fence around the JSON):
{{
  "verified": true,
  "issues": [],
  "final_answer": "If verified is true, repeat the draft answer preserving its clean Markdown formatting. If issues were found, write a corrected, strictly grounded, well-formatted Markdown answer in the same language as the question."
}}

Context:
{context}

Question: {question}

Draft answer:
{draft_answer}"""


@dataclass
class RAGResponse:
    """Holds the final verified answer, cited sources, and reasoning metadata."""

    answer: str
    sources: list[Document]
    reasoning: str = ""
    verified: bool = False
    verification_notes: list[str] = field(default_factory=list)
    rewritten_query: str | None = None


def format_docs(docs: list[Document]) -> str:
    """Format retrieved Documents into a numbered context block for the prompt."""
    blocks: list[str] = []

    for index, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        blocks.append(f"[{index}] (source: {source}, page: {page})\n{doc.page_content}")

    return "\n\n".join(blocks)


def get_llm(
    model_name: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    """Load GOOGLE_API_KEY from .env and return a configured Gemini chat model."""
    # load_dotenv() reads key=value pairs from .env into os.environ
    load_dotenv()

    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError(
            "GOOGLE_API_KEY not found. Create a .env file with GOOGLE_API_KEY=your_key (see .env.example)."
        )

    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)


def _parse_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract and parse a JSON object from an LLM response, tolerating code fences."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    # Strip optional markdown code fences such as ```json ... ```
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Fallback: try parsing the substring between the first '{' and last '}'
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    return None


def _run_prompt(llm: Runnable, template: str, variables: dict[str, str]) -> str:
    """Run a single prompt -> llm -> StrOutputParser LCEL chain."""
    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke(variables)


def format_history(
    history: list[dict[str, str]] | None,
    max_messages: int = MAX_HISTORY_MESSAGES,
) -> str:
    """Format the most recent conversation turns into readable plain text."""
    if not history:
        return ""

    lines: list[str] = []
    for msg in history[-max_messages:]:
        content = str(msg.get("content", "")).strip()
        if not content:
            continue
        role_label = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role_label}: {content}")

    return "\n".join(lines)


def contextualize_question(
    llm: Runnable,
    question: str,
    history: list[dict[str, str]] | None,
) -> str:
    """Resolve follow-up questions into a standalone question using chat history."""
    history_text = format_history(history)
    if not history_text:
        return question

    standalone = _run_prompt(
        llm,
        CONTEXTUALIZE_PROMPT_TEMPLATE,
        {"history": history_text, "question": question},
    )
    cleaned = standalone.strip().strip('"').strip("'")
    return cleaned if cleaned else question


def rewrite_query(llm: Runnable, question: str) -> str:
    """Rewrite a user question into a cleaner semantic search query."""
    rewritten = _run_prompt(llm, REWRITE_PROMPT_TEMPLATE, {"question": question})
    cleaned = rewritten.strip().strip('"').strip("'")
    return cleaned if cleaned else question


def search_relevant_chunks(
    store: Chroma,
    llm: Runnable,
    question: str,
    k: int = 5,
    min_score: float = DEFAULT_MIN_SCORE,
) -> tuple[list[Document], str | None]:
    """Stage 1 (Search): retrieve chunks above min_score, retrying and falling back to top-k."""
    # Short-circuit if the collection has no documents so we never call the LLM needlessly
    if not store.get(include=[])["ids"]:
        return [], None

    results = store.similarity_search_with_relevance_scores(question, k=k)
    relevant_docs = [doc for doc, score in results if score >= min_score]
    if relevant_docs:
        return relevant_docs, None

    # No chunk met the similarity threshold; rewrite the query once and search again
    rewritten = rewrite_query(llm, question)
    retry_results: list[tuple[Document, float]] = []
    if rewritten.lower() != question.strip().lower():
        retry_results = store.similarity_search_with_relevance_scores(rewritten, k=k)
        retry_docs = [doc for doc, score in retry_results if score >= min_score]
        if retry_docs:
            return retry_docs, rewritten

    # Smart fallback: if no chunk reached min_score, pass the highest-scoring
    # candidates anyway so Stage 2 (Reason) and Stage 3 (Self-Check) decide.
    best_candidates = retry_results if retry_results else results
    best_sorted = sorted(best_candidates, key=lambda item: item[1], reverse=True)
    return [doc for doc, _ in best_sorted[:k]], rewritten


def reason_and_draft(llm: Runnable, question: str, context: str) -> tuple[str, str]:
    """Stage 2 (Reason & Draft): summarize evidence and produce a cited draft answer."""
    raw = _run_prompt(
        llm,
        REASON_PROMPT_TEMPLATE,
        {"context": context, "question": question},
    )
    data = _parse_json_object(raw)
    if data and "draft_answer" in data:
        reasoning = str(data.get("reasoning", "")).strip()
        draft_answer = str(data["draft_answer"]).strip()
        return reasoning, draft_answer

    # Graceful fallback if the model returned plain text instead of JSON
    return "", raw.strip()


def verify_answer(
    llm: Runnable,
    question: str,
    context: str,
    draft_answer: str,
) -> tuple[bool, list[str], str]:
    """Stage 3 (Self-Check): verify groundedness and citations, revising if needed."""
    raw = _run_prompt(
        llm,
        VERIFY_PROMPT_TEMPLATE,
        {
            "context": context,
            "question": question,
            "draft_answer": draft_answer,
        },
    )
    data = _parse_json_object(raw)
    if data is not None:
        verified = bool(data.get("verified", False))
        issues = [str(item).strip() for item in data.get("issues", []) if str(item).strip()]
        final_answer = str(data.get("final_answer") or draft_answer).strip()
        return verified, issues, final_answer

    return False, ["Self-check returned unstructured output."], draft_answer


def filter_cited_sources(docs: list[Document], answer: str) -> list[Document]:
    """Stage 4 (Citations): keep only the Documents actually cited via [1], [2], etc."""
    cited_indices: list[int] = []
    seen: set[int] = set()

    for match in re.findall(r"\[(\d+)\]", answer):
        idx = int(match)
        if 1 <= idx <= len(docs) and idx not in seen:
            seen.add(idx)
            cited_indices.append(idx)

    if cited_indices:
        return [docs[idx - 1] for idx in cited_indices]

    # If the answer had no valid [n] markers, return all retrieved docs as fallback
    return docs


def ask_question(
    store: Chroma,
    llm: Runnable,
    question: str,
    k: int = 5,
    min_score: float = DEFAULT_MIN_SCORE,
    history: list[dict[str, str]] | None = None,
) -> RAGResponse:
    """Run Search -> Reason -> Verify -> Cited Final Answer on the knowledge base."""
    if not question.strip():
        raise ValueError("Question cannot be empty")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0.0 and 1.0")

    # Short-circuit on an empty database before making any LLM calls
    if not store.get(include=[])["ids"]:
        return RAGResponse(
            answer="No relevant documents were found in the knowledge base.",
            sources=[],
            reasoning="The knowledge base is currently empty.",
            verified=True,
        )

    # Resolve follow-up references (e.g. "πως λεγεται;") using recent chat history
    effective_question = contextualize_question(llm, question, history)

    # Stage 1: Search relevant chunks (with 1x query rewrite + top-k smart fallback)
    docs, search_rewritten = search_relevant_chunks(
        store=store,
        llm=llm,
        question=effective_question,
        k=k,
        min_score=min_score,
    )

    displayed_rewrite = search_rewritten
    if (
        displayed_rewrite is None
        and effective_question.strip().lower() != question.strip().lower()
    ):
        displayed_rewrite = effective_question

    if not docs:
        return RAGResponse(
            answer="No relevant documents were found in the knowledge base.",
            sources=[],
            reasoning="No document chunks matched the question.",
            verified=True,
            rewritten_query=displayed_rewrite,
        )

    context = format_docs(docs)

    # Stage 2: Reason over evidence and write a draft answer
    reasoning, draft_answer = reason_and_draft(llm, effective_question, context)

    # Stage 3: Self-check the draft against the retrieved context
    verified, issues, final_answer = verify_answer(
        llm, effective_question, context, draft_answer
    )

    # Stage 4: Keep only the sources that were actually cited in the final answer
    cited_sources = filter_cited_sources(docs, final_answer)

    return RAGResponse(
        answer=final_answer,
        sources=cited_sources,
        reasoning=reasoning,
        verified=verified,
        verification_notes=issues,
        rewritten_query=displayed_rewrite,
    )
