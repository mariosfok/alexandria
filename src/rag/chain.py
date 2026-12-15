"""RAG retrieval, prompt construction, and Google Gemini answer generation."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI


DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"

RAG_PROMPT_TEMPLATE = """You are Alexandria, a helpful personal knowledge base assistant.
Answer the user's question using ONLY the numbered context snippets provided below.
Reply in the same language as the user's question (for example, English or Greek).
Cite your sources inline using [1], [2], etc. matching the context snippet numbers.
If the context does not contain enough information to answer the question, clearly say so instead of guessing.

Context:
{context}

Question: {question}

Answer:"""


@dataclass
class RAGResponse:
    """Holds the generated answer along with the retrieved source Documents."""

    answer: str
    sources: list[Document]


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


def build_answer_chain(llm: Runnable) -> Runnable:
    """Build an LCEL chain that formats the prompt, calls the LLM, and parses text output."""
    # ChatPromptTemplate replaces {context} and {question} placeholders with real values
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    # The '|' (pipe) operator connects steps in sequence (LCEL):
    # prompt -> llm -> StrOutputParser (extracts plain string from the AI message)
    return prompt | llm | StrOutputParser()


def ask_question(
    store: Chroma,
    llm: Runnable,
    question: str,
    k: int = 5,
) -> RAGResponse:
    """Retrieve the top-k relevant chunks from Chroma and generate a grounded answer."""
    if not question.strip():
        raise ValueError("Question cannot be empty")

    if k <= 0:
        raise ValueError("k must be greater than zero")

    # as_retriever() wraps the vector store so we can query it with plain text
    retriever = store.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(question)

    if not docs:
        return RAGResponse(
            answer="No relevant documents were found in the knowledge base.",
            sources=[],
        )

    context = format_docs(docs)
    chain = build_answer_chain(llm)
    answer = chain.invoke({"context": context, "question": question})

    return RAGResponse(answer=answer, sources=docs)
