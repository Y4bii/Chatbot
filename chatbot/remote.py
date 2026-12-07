"""Verbindung zu einer OpenAI-kompatiblen Schnittstelle mit Drosselung und Wiederholung.

Sprachmodell und Embedding-Modell können über dieselbe Schnittstelle laufen, etwa die
KI-Plattform der TH Lübeck. Deren Rate-Limit gilt hochschulweit, daher teilen sich alle
Verbindungen zur selben Adresse eine gemeinsame Drosselung. Bei Ratenbegrenzung,
Serverfehlern oder Verbindungsabbruch wird nach einer Wartezeit wiederholt; diese
Wartezeit wird getrennt erfasst, damit sie gemessene Antwortzeiten nicht verfälscht.
"""

import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

import httpx

from chatbot.config import LLMBackendConfig, read_env_file

logger = logging.getLogger(__name__)

# Antworten mit diesen Statuscodes gelten als vorübergehend und werden wiederholt.
_RETRY_STATUS = {429, 500, 502, 503, 504}


class RateLimiter:
    """Begrenzt Anfragen auf eine Höchstzahl je 60 s und einen Mindestabstand.

    Threadsicher, damit gleichzeitige Anfragen der Testseite gemeinsam gezählt werden.
    """

    def __init__(self, requests_per_minute: int, min_interval_seconds: float) -> None:
        self.requests_per_minute = requests_per_minute
        self.min_interval = min_interval_seconds
        self._sent: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Wartet, bis eine weitere Anfrage erlaubt ist.

        Returns:
            Die gewartete Zeit in Sekunden.
        """
        started = time.monotonic()
        with self._lock:
            while True:
                now = time.monotonic()
                while self._sent and now - self._sent[0] >= 60.0:
                    self._sent.popleft()
                wait = 0.0
                if self.requests_per_minute and len(self._sent) >= self.requests_per_minute:
                    wait = 60.0 - (now - self._sent[0])
                if self._sent and self.min_interval:
                    wait = max(wait, self.min_interval - (now - self._sent[-1]))
                if wait <= 0:
                    self._sent.append(now)
                    return time.monotonic() - started
                time.sleep(wait)


# Eine Drosselung je Adresse, gemeinsam für alle Verbindungen eines Prozesses
_limiters: dict[str, RateLimiter] = {}
_limiters_lock = threading.Lock()


def shared_limiter(backend: LLMBackendConfig) -> RateLimiter:
    """Gemeinsame Drosselung für alle Verbindungen zur Adresse einer Schnittstelle."""
    with _limiters_lock:
        if backend.url not in _limiters:
            _limiters[backend.url] = RateLimiter(backend.requests_per_minute, backend.min_interval_seconds)
        return _limiters[backend.url]


def api_key(backend: LLMBackendConfig) -> str:
    """API-Schlüssel aus der Umgebung, ersatzweise aus ``.env``; leer, wenn keiner nötig ist."""
    if not backend.api_key_env:
        return ""
    return os.environ.get(backend.api_key_env) or read_env_file().get(backend.api_key_env, "")


@dataclass
class TimedResponse:
    """Antwort der Schnittstelle mit Dauer und Wartezeit."""

    response: httpx.Response
    # Dauer des erfolgreichen Versuchs
    seconds: float
    # Zeit für Drosselung, fehlgeschlagene Versuche und Wartezeiten davor
    wait_seconds: float
    attempts: int


class ApiConnection:
    """Sendet Anfragen an eine Schnittstelle, gedrosselt und mit Wiederholung."""

    def __init__(self, backend: LLMBackendConfig, timeout: float) -> None:
        self.backend = backend
        headers = {}
        key = api_key(backend)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self.client = httpx.Client(base_url=backend.url, timeout=timeout, headers=headers)
        self._limiter = shared_limiter(backend)

    def post(self, path: str, payload: dict) -> TimedResponse:
        """Sendet eine Anfrage und wiederholt bei vorübergehenden Fehlern.

        Raises:
            httpx.HTTPStatusError: bei anderen Fehlern oder wenn alle Versuche scheitern.
            httpx.TransportError: wenn auch der letzte Versuch keine Verbindung bekommt.
        """
        started = time.perf_counter()
        for attempt in range(1, self.backend.max_attempts + 1):
            self._limiter.acquire()
            attempt_started = time.perf_counter()
            try:
                response = self.client.post(path, json=payload)
                if response.status_code not in _RETRY_STATUS:
                    response.raise_for_status()
                    return TimedResponse(
                        response=response,
                        seconds=time.perf_counter() - attempt_started,
                        wait_seconds=attempt_started - started,
                        attempts=attempt,
                    )
                error = f"Status {response.status_code}"
                retry_after = response.headers.get("retry-after")
            except httpx.TransportError as exception:
                if attempt == self.backend.max_attempts:
                    raise
                error = type(exception).__name__
                retry_after = None
            if attempt == self.backend.max_attempts:
                response.raise_for_status()
            wait = _retry_wait(retry_after, self.backend.retry_seconds * attempt)
            logger.warning("%s: %s, neuer Versuch %d in %.0f s", path, error, attempt + 1, wait)
            time.sleep(wait)
        raise RuntimeError("unerreichbar")


def _retry_wait(retry_after: str | None, default: float) -> float:
    """Wartezeit vor einem neuen Versuch; eine Vorgabe der Schnittstelle hat Vorrang."""
    try:
        return max(float(retry_after), 1.0) if retry_after else default
    except ValueError:
        return default
