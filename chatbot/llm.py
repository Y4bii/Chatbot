"""Anbindung des Sprachmodells über eine OpenAI-kompatible Schnittstelle.

Das Sprachmodell wird über das verbreitete Anfrageformat der OpenAI-API angesprochen, das
sowohl die KI-Plattform der TH Lübeck als auch lokale Inferenzserver wie ``mlx_lm.server``
anbieten. Gemeint ist nur das Format: Anfragen gehen ausschließlich an die Adresse aus der
Konfiguration, nicht an OpenAI. Das Modell lässt sich so wechseln, ohne den übrigen Code zu
ändern.

Drosselung und Wiederholung bei Ratenbegrenzung oder Serverfehlern übernimmt
``chatbot.remote``; die Wartezeit wird getrennt von der Antwortzeit erfasst.
"""

import json
import logging
import shutil
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from chatbot.config import LLMConfig, LLMModelConfig
from chatbot.remote import ApiConnection

logger = logging.getLogger(__name__)


@dataclass
class Completion:
    """Antwort des Sprachmodells mit Messwerten."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    # Dauer des erfolgreichen Versuchs, ohne Drosselung und Wiederholungen
    seconds: float
    # Zeit für Drosselung, fehlgeschlagene Versuche und Wartezeiten davor
    wait_seconds: float = 0.0
    attempts: int = 1
    # Modellname, unter dem die Schnittstelle geantwortet hat
    model: str = ""
    finish_reason: str = ""


@dataclass
class UsageStats:
    """Zusammenfassung aller Anfragen eines Clients, etwa für die Angaben zu einem Testlauf."""

    requests: int = 0
    retries: int = 0
    wait_seconds: float = 0.0
    served_models: Counter = field(default_factory=Counter)


def download_model(model: LLMModelConfig) -> Path:
    """Lädt ein lokal betriebenes Modell in der festgelegten Revision herunter, sofern nötig.

    Returns:
        Lokaler Ordner des Modells im Zwischenspeicher von Hugging Face.
    """
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model.repo, revision=model.revision))


def server_command(config: LLMConfig, model: LLMModelConfig, model_dir: Path) -> list[str]:
    """Befehl zum Starten des lokalen Inferenzservers mit den Einstellungen aus der Konfiguration."""
    executable = shutil.which("mlx_lm.server") or str(Path.home() / ".local" / "bin" / "mlx_lm.server")
    address = urlsplit(config.backends[model.backend].url)
    return [
        executable,
        "--model", str(model_dir),
        "--host", address.hostname or "127.0.0.1",
        "--port", str(address.port or 8080),
        "--temp", str(config.temperature),
        "--max-tokens", str(config.max_tokens),
        "--chat-template-args", json.dumps(model.request_args.get("chat_template_kwargs", {})),
    ]


class LLMClient:
    """Sendet Chat-Anfragen an die Schnittstelle des aktiven Modells."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.model = config.model
        self.backend = config.backend
        self._connection = ApiConnection(self.backend, config.timeout)
        self._stats_lock = threading.Lock()
        self.stats = UsageStats()

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> Completion:
        """Erzeugt eine Antwort auf einen Gesprächsverlauf.

        Args:
            messages: Nachrichten mit ``role`` (``system``, ``user``, ``assistant``) und ``content``.
            max_tokens: Abweichende Obergrenze der erzeugten Token.

        Returns:
            Die Antwort mit Tokenzahlen, Dauer und Wartezeit.
        """
        payload = {
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            **self.model.request_args,
        }
        # Der lokale Server lädt ein Modell nach dem Namen im Feld „model“, daher nur bei
        # der Plattform angeben.
        if self.model.model_id:
            payload["model"] = self.model.model_id

        timed = self._connection.post("/chat/completions", payload)
        data = timed.response.json()
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        completion = Completion(
            text=(choice["message"].get("content") or "").strip(),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=timed.seconds,
            wait_seconds=timed.wait_seconds,
            attempts=timed.attempts,
            model=data.get("model", ""),
            finish_reason=choice.get("finish_reason") or "",
        )
        if not completion.text and completion.finish_reason == "length":
            logger.warning("Sprachmodell: leere Antwort, Tokengrenze erreicht (Denkmodus aktiv?)")
        with self._stats_lock:
            self.stats.requests += 1
            self.stats.retries += timed.attempts - 1
            self.stats.wait_seconds += timed.wait_seconds
            self.stats.served_models[completion.model] += 1
        return completion
