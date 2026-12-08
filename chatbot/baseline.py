"""Referenz ohne RAG: das Sprachmodell beantwortet Fragen allein aus seinem eigenen Wissen.

Der Vergleich mit dem Chatbot zeigt, was die Wissensbasis gegenüber einem allgemeinen
Sprachmodell bringt. Es gibt keine Suche, keine Auszüge und keine Regeln der Steuerung
(Rückfragen, Fallback-Markierung, Nachbearbeitung). Der Gesprächsverlauf wird vollständig
übergeben, wie bei einem allgemeinen Chat. Die Klasse bietet dieselbe Schnittstelle wie die
Steuerung, damit derselbe Testlauf verwendet werden kann.
"""

import time
from pathlib import Path

from chatbot.config import Config
from chatbot.controller import DEFAULT_PROMPT_DIR, Answer
from chatbot.llm import LLMClient

PROMPT_NAME = "ohne_rag.txt"


class BaselineChat:
    """Beantwortet Anfragen direkt über das Sprachmodell, ohne Wissensbasis."""

    def __init__(self, config: Config, llm: LLMClient, prompt_dir: Path = DEFAULT_PROMPT_DIR) -> None:
        self.config = config
        self.llm = llm
        self.prompt_files = {PROMPT_NAME: prompt_dir / PROMPT_NAME}
        self._system_prompt = (
            self.prompt_files[PROMPT_NAME].read_text(encoding="utf-8").format(university_name=config.university_name).strip()
        )

    def answer(self, question: str, history: list[dict[str, str]] | None = None) -> Answer:
        """Beantwortet eine Anfrage mit dem bisherigen Gesprächsverlauf, ohne Quellen."""
        started = time.perf_counter()
        messages = [{"role": "system", "content": self._system_prompt}, *(history or []), {"role": "user", "content": question}]
        completion = self.llm.chat(messages)
        return Answer(
            text=completion.text,
            sources=[],
            fallback=False,
            search_query=question,
            citations_from_model=False,
            timings={
                "generation": round(time.perf_counter() - started, 3),
                "wait": round(completion.wait_seconds, 3),
                "total": round(time.perf_counter() - started, 3),
            },
            tokens={"prompt": completion.prompt_tokens, "completion": completion.completion_tokens},
        )
