"""Embedding-Modelle für die dichte Suche.

Ein Embedding-Modell wandelt Chunks und Anfragen in Vektoren um, deren Ähnlichkeit die
Kosinus-Ähnlichkeit angibt. Die Modelle erwarten unterschiedliche Präfixe vor Anfragen
und Chunks. Diese stehen in der Konfiguration, sodass sich ein Modell ohne Änderung am
Code austauschen lässt.

Ein Modell läuft entweder lokal (``Embedder``) oder über eine OpenAI-kompatible
Schnittstelle wie die KI-Plattform der TH Lübeck (``ApiEmbedder``). Beide bieten dieselben
Methoden, sodass Index und Suche nicht unterscheiden müssen, wo das Modell läuft.
"""

import logging
import threading

import numpy as np

from chatbot.config import EmbeddingModelConfig, LLMBackendConfig
from chatbot.remote import ApiConnection

logger = logging.getLogger(__name__)


class Embedder:
    """Kapselt ein lokal betriebenes Embedding-Modell einschließlich seiner Präfixe."""

    def __init__(self, config: EmbeddingModelConfig, max_tokens: int, batch_size: int) -> None:
        """Lädt das Modell. Beim ersten Aufruf wird es von Hugging Face heruntergeladen.

        Args:
            config: Modell und Präfixe.
            max_tokens: Maximale Eingabelänge in Token.
            batch_size: Anzahl der Texte, die gemeinsam eingebettet werden.
        """
        # Erst hier importiert, da PyTorch nur für lokale Modelle benötigt wird
        import torch
        from sentence_transformers import SentenceTransformer

        self.config = config
        self.batch_size = batch_size
        # Auf Apple Silicon rechnet das Modell auf der Grafikeinheit (Metal Performance Shaders).
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(
            config.repo, device=self.device, trust_remote_code=config.trust_remote_code
        )
        self.model.max_seq_length = max_tokens
        # Das Modell ist nicht threadsicher: Nomic hält einen Zwischenspeicher für die
        # Positionskodierung, der bei gleichzeitigen Anfragen inkonsistent wird.
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """Bettet Chunks ein. Die Vektoren sind auf Länge 1 normiert."""
        return self.model.encode(
            [self.config.document_prefix + text for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

    def embed_query(self, text: str) -> tuple[np.ndarray, float]:
        """Bettet eine Anfrage ein. Der Vektor ist auf Länge 1 normiert.

        Gleichzeitige Anfragen werden nacheinander verarbeitet.

        Returns:
            Der Vektor und die Wartezeit (lokal immer 0).
        """
        with self._lock:
            vector = self.model.encode(
                self.config.query_prefix + text, normalize_embeddings=True, convert_to_numpy=True
            )
        return vector, 0.0

    def count_document_tokens(self, text: str) -> int:
        """Tokenzahl eines Chunks mit Präfix und Sondertoken, wie sie das Modell verarbeitet."""
        return len(self.model.tokenizer(self.config.document_prefix + text)["input_ids"])


class ApiEmbedder:
    """Embedding-Modell, das über eine OpenAI-kompatible Schnittstelle angesprochen wird."""

    def __init__(self, config: EmbeddingModelConfig, backend: LLMBackendConfig, batch_size: int) -> None:
        """
        Args:
            config: Modell-ID, Präfixe und Repository für den Tokenizer.
            backend: Schnittstelle mit Drosselung, dieselbe wie für das Sprachmodell.
            batch_size: Anzahl der Chunks je Anfrage beim Indexieren.
        """
        self.config = config
        self.batch_size = batch_size
        self.device = f"api:{backend.url}"
        self._connection = ApiConnection(backend, timeout=120.0)
        self._tokenizer = None

    def _embed(self, texts: list[str]) -> tuple[np.ndarray, float]:
        """Bettet Texte mit einer Anfrage ein und normiert die Vektoren auf Länge 1."""
        timed = self._connection.post("/embeddings", {"model": self.config.model_id, "input": texts})
        data = sorted(timed.response.json()["data"], key=lambda item: item["index"])
        vectors = np.array([item["embedding"] for item in data], dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors, timed.wait_seconds

    def embed_documents(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """Bettet Chunks in Gruppen von ``batch_size`` Texten je Anfrage ein."""
        parts = []
        for start in range(0, len(texts), self.batch_size):
            batch = [self.config.document_prefix + text for text in texts[start : start + self.batch_size]]
            parts.append(self._embed(batch)[0])
            if show_progress:
                logger.info("Eingebettet: %d von %d", min(start + self.batch_size, len(texts)), len(texts))
        return np.vstack(parts)

    def embed_query(self, text: str) -> tuple[np.ndarray, float]:
        """Bettet eine Anfrage ein.

        Returns:
            Der Vektor und die Wartezeit durch Drosselung und Wiederholungen.
        """
        vectors, wait = self._embed([self.config.query_prefix + text])
        return vectors[0], wait

    def count_document_tokens(self, text: str) -> int:
        """Tokenzahl eines Chunks mit Präfix, gezählt mit dem Tokenizer des Modells."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.config.repo)
        return len(self._tokenizer(self.config.document_prefix + text)["input_ids"])


def create_embedder(
    config: EmbeddingModelConfig, backends: dict[str, LLMBackendConfig], max_tokens: int, batch_size: int
) -> Embedder | ApiEmbedder:
    """Erzeugt das passende Embedding-Modell je nach Angabe ``backend`` in der Konfiguration."""
    batch_size = config.batch_size or batch_size
    if config.backend == "local":
        return Embedder(config, max_tokens, batch_size)
    return ApiEmbedder(config, backends[config.backend], batch_size)
