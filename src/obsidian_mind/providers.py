"""Pluggable LLM and Embedding providers (OpenAI, Gemini, Ollama, and offline Local)."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from obsidian_mind.config import Settings

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CONTEXT_BLOCK_RE = re.compile(
    r"\[Source:\s*(?P<title>[^\]|]+?)(?:\s*\|\s*(?P<heading>[^\]]+))?\]\n(?P<body>.*?)(?=\n\[Source:|\Z)",
    re.DOTALL,
)


class LocalDeterministicEmbeddings(Embeddings):
    """Offline, zero-dependency 384-dim feature-hashed embeddings for local & CI use.

    Projects word unigrams, bigrams, and character 3-grams onto a normalized vector
    using signed hashing so lexical and morphological similarity is preserved without
    downloading weights or calling external APIs.
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
        if not tokens:
            vec[0] = 1.0
            return vec

        features: list[tuple[str, float]] = []
        for idx, tok in enumerate(tokens):
            features.append((f"w:{tok}", 1.0))
            if idx + 1 < len(tokens):
                features.append((f"bi:{tok}_{tokens[idx + 1]}", 0.7))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c3:{tok[i:i+3]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw_int = int.from_bytes(digest, "little", signed=False)
            bucket = raw_int % self.dimension
            sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class LocalExtractiveChatModel(BaseChatModel):
    """Offline deterministic LangChain ChatModel grounded in retrieved vault snippets.

    Allows the full LangChain LCEL pipelines (`ask`, `suggest_links`, `synthesize`)
    to run locally and in automated test suites without requiring external API keys.
    """

    model_name: str = "local-extractive-v1"

    @property
    def _llm_type(self) -> str:
        return "local-extractive"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.content) for m in messages)

        if "TASK: SYNTHESIZE_MOC" in prompt_text:
            response_text = self._synthesize_moc(prompt_text)
        elif "TASK: SUGGEST_LINKS" in prompt_text:
            response_text = self._suggest_links_rationale(prompt_text)
        else:
            response_text = self._answer_question(prompt_text)

        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=response_text))]
        )

    @staticmethod
    def _extract_sources(prompt_text: str) -> list[tuple[str, str, str]]:
        sources: list[tuple[str, str, str]] = []
        for match in _CONTEXT_BLOCK_RE.finditer(prompt_text):
            title = match.group("title").strip()
            heading = (match.group("heading") or "").strip()
            body = match.group("body").strip()
            sources.append((title, heading, body))
        return sources

    def _answer_question(self, prompt_text: str) -> str:
        question = ""
        q_match = re.search(r"Question:\s*(.+)", prompt_text)
        if q_match:
            question = q_match.group(1).strip()

        sources = self._extract_sources(prompt_text)
        if not sources:
            return (
                "I could not find relevant notes in your Obsidian vault to answer that question."
            )

        q_terms = {t.lower() for t in _TOKEN_RE.findall(question) if len(t) > 2}
        bullets: list[str] = []
        cited_links: list[str] = []

        for title, heading, body in sources[:4]:
            # Clean leading chunk prefix if present
            cleaned = re.sub(r"^\[[^\]]+\]\s*", "", body).strip()
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned)
                if len(s.strip()) > 20
            ]
            best_sentence = ""
            best_overlap = -1
            for sent in sentences:
                sent_terms = {t.lower() for t in _TOKEN_RE.findall(sent)}
                overlap = len(q_terms & sent_terms)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_sentence = sent

            excerpt = best_sentence or (cleaned[:220] + ("..." if len(cleaned) > 220 else ""))
            link = f"[[{title}#{heading}]]" if heading else f"[[{title}]]"
            if link not in cited_links:
                cited_links.append(link)
            bullets.append(f"- {excerpt} ({link})")

        summary = (
            f"Based on your Obsidian vault notes regarding **{question or 'your query'}**:\n\n"
            + "\n".join(bullets)
            + "\n\n**Referenced Notes:** "
            + ", ".join(cited_links)
        )
        return summary

    def _synthesize_moc(self, prompt_text: str) -> str:
        topic_match = re.search(r"Topic:\s*(.+)", prompt_text)
        topic = topic_match.group(1).strip() if topic_match else "Knowledge Synthesis"
        sources = self._extract_sources(prompt_text)

        note_bullets: list[str] = []
        seen_titles: set[str] = set()
        for title, heading, body in sources:
            cleaned = re.sub(r"^\[[^\]]+\]\s*", "", body).strip()
            first_line = cleaned.splitlines()[0][:180] if cleaned else ""
            if title not in seen_titles:
                seen_titles.add(title)
                section = f" ({heading})" if heading else ""
                note_bullets.append(f"- [[{title}]]{section}: {first_line}")

        body_list = "\n".join(note_bullets) or "- No matching vault notes were found."
        return (
            f"## Overview\n\n"
            f"This Map of Content synthesizes vault knowledge around **{topic}** across "
            f"{len(seen_titles)} connected note(s).\n\n"
            f"## Key Connected Notes\n\n"
            f"{body_list}\n\n"
            f"## Open Questions & Next Links\n\n"
            f"- Which claims in these notes need further cross-linking or empirical examples?\n"
            f"- Consider linking emerging ideas back into your hub note for **{topic}**."
        )

    def _suggest_links_rationale(self, prompt_text: str) -> str:
        return "Semantically related concepts and shared terminology detected in vault embeddings."


def build_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the configured embedding backend."""
    provider = settings.embedding_provider
    if provider == "local":
        return LocalDeterministicEmbeddings()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.embedding_model)
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(
            model=settings.embedding_model,
            base_url=settings.ollama_base_url,
        )
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=settings.embedding_model)
    raise ValueError(f"Unsupported embedding provider: {provider}")


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate the configured LangChain chat model."""
    provider = settings.llm_provider
    if provider == "local":
        return LocalExtractiveChatModel()
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=settings.llm_model, temperature=0.2)
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=0.2,
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=settings.llm_model, temperature=0.2)
    raise ValueError(f"Unsupported LLM provider: {provider}")
