"""The G in RAG: answer a question from retrieved documents."""

from __future__ import annotations

from typing import Sequence

from .llm import LLM

SYSTEM = (
    "Answer the question using only the provided documents. Be brief: one to three sentences, "
    "without mentioning the documents. If they do not contain the answer, reply exactly: I don't know."
)


def format_contexts(contexts: Sequence[str]) -> str:
    if not contexts:
        return "(no documents)"
    return "\n".join(f'<document index="{i}">{text}</document>' for i, text in enumerate(contexts, start=1))


def generate_answer(llm: LLM, question: str, contexts: Sequence[str]) -> str:
    prompt = f"<documents>\n{format_contexts(contexts)}\n</documents>\n\n<question>{question}</question>"
    return llm.text(prompt, SYSTEM)
