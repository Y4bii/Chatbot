"""Prüft den Zugang zur KI-Plattform der THL und sichert die Liste der verfügbaren Modelle.

Ablauf:

1. ``GET /models``: Liste der angebotenen Modelle. Die Plattform gibt sie auch ohne
   Anmeldung heraus, sie belegt daher noch nicht, dass der Schlüssel gilt.
2. Zugangstest: eine kurze Chat-Anfrage ohne Inhalt aus der Wissensbasis an ein konkretes
   Modell. Erst sie prüft den Schlüssel und zeigt, ob die Plattform antwortet.

Gespeichert wird in diesem Ordner:

- ``modelle_<datum>.json``: vollständige Antwort von ``/models``, Abrufzeitpunkt und
  Ergebnis des Zugangstests
- ``modelle_<datum>.csv``: Übersicht der Modell-IDs mit Betreiber, z. B. für den Anhang

Ein API-Schlüssel ist optional. Ist einer vorhanden, wird er aus der Umgebungsvariable
``THL_API_KEY`` bzw. der nicht versionierten Datei ``.env`` im Projektordner gelesen und
weder ausgegeben noch gespeichert.

Aufruf aus dem Projektordner::

    uv run python technische-tests/modelle/modelle_abfragen.py
    uv run python technische-tests/modelle/modelle_abfragen.py --testmodell gemma4-31b
    uv run python technische-tests/modelle/modelle_abfragen.py --ohne-zugangstest
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent
DEFAULT_ENDPOINT = "https://api.mylab.th-luebeck.de/ai/v1"
API_KEY_VARIABLE = "THL_API_KEY"
# Konkrete Modell-ID für den Zugangstest, kein Alias wie „chat-default“. Gewählt ist ein
# Modell, das die THL selbst betreibt (owned_by „myLab“), nicht über die GWDG geroutet.
DEFAULT_TEST_MODEL = "qwen3.8-27b"
TEST_PROMPT = "Antworte nur mit dem Wort OK."
# Bei Ratenbegrenzung oder Serverfehlern wird mit wachsender Wartezeit wiederholt. Das
# Rate-Limit der Plattform gilt hochschulweit, daher eher lange als kurze Wartezeiten.
MAX_ATTEMPTS = 3
RETRY_SECONDS = 20.0
RETRY_STATUS = {429, 500, 502, 503, 504}


def read_env_file(path: Path) -> dict[str, str]:
    """Liest Zeilen der Form ``NAME=wert`` aus einer .env-Datei.

    Leere Zeilen und Kommentare werden übergangen, umschließende Anführungszeichen entfernt.
    """
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.removeprefix("export ").partition("=")
        values[name.strip()] = value.strip().strip("\"'")
    return values


def api_key() -> str:
    """Schlüssel aus der Umgebung, ersatzweise aus ``.env``; leer, wenn keiner eingetragen ist."""
    return os.environ.get(API_KEY_VARIABLE) or read_env_file(PROJECT_DIR / ".env").get(API_KEY_VARIABLE, "")


def request(method: str, url: str, key: str, **kwargs) -> tuple[httpx.Response, float]:
    """Sendet eine Anfrage und wiederholt bei Ratenbegrenzung oder Serverfehlern.

    Returns:
        Die Antwort und die Dauer des letzten Versuchs in Sekunden (ohne Wartezeiten).
    """
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            response = httpx.request(method, url, headers=headers, timeout=60.0, **kwargs)
        except httpx.ConnectError as error:
            sys.exit(
                f"Keine Verbindung zu {url} ({error}).\n"
                "Möglicherweise ist die Plattform nur im Hochschulnetz bzw. über VPN erreichbar."
            )
        except httpx.TimeoutException:
            sys.exit(f"Zeitüberschreitung bei {url}. Möglicherweise nur im Hochschulnetz bzw. über VPN erreichbar.")
        seconds = time.perf_counter() - started
        if response.status_code not in RETRY_STATUS or attempt == MAX_ATTEMPTS:
            return response, seconds
        # Retry-After der Plattform hat Vorrang vor der eigenen Wartezeit.
        wait = float(response.headers.get("retry-after", RETRY_SECONDS * attempt))
        print(f"Status {response.status_code}, neuer Versuch in {wait:.0f} s …", file=sys.stderr)
        time.sleep(wait)
    raise RuntimeError("unerreichbar")


def rate_limit_headers(response: httpx.Response) -> dict[str, str]:
    """Angaben zur Ratenbegrenzung, sofern die Plattform sie mitsendet (keine Zugangsdaten)."""
    return {
        name: value for name, value in response.headers.items() if "ratelimit" in name.lower() or name == "retry-after"
    }


def access_test(endpoint: str, key: str, model: str) -> dict:
    """Stellt eine kurze Chat-Anfrage und fasst das Ergebnis ohne den Schlüssel zusammen."""
    response, seconds = request(
        "POST",
        endpoint.rstrip("/") + "/chat/completions",
        key,
        json={
            "model": model,
            "messages": [{"role": "user", "content": TEST_PROMPT}],
            "temperature": 0,
            "max_tokens": 64,
            # Ohne diese Angabe verbraucht das Modell die Token für Zwischenschritte und
            # liefert keine Antwort; die Plattform (vLLM) reicht sie an die Chat-Vorlage weiter.
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    result: dict = {
        "mit_schluessel": bool(key),
        "angefragtes_modell": model,
        "status": response.status_code,
        "dauer_sekunden": round(seconds, 2),
        "header_ratenbegrenzung": rate_limit_headers(response),
    }
    if response.status_code != 200:
        result["fehler"] = response.text[:500]
        return result
    data = response.json()
    choice = data["choices"][0]
    message = choice.get("message", {})
    result.update({
        # Name, unter dem die Plattform tatsächlich geantwortet hat
        "antwortendes_modell": data.get("model"),
        "antwort": (message.get("content") or "")[:200],
        "abbruchgrund": choice.get("finish_reason"),
        # Liefert das Modell Zwischenschritte mit, läuft ein Denkmodus („Reasoning“).
        "denkmodus_erkannt": bool(message.get("reasoning_content") or message.get("reasoning")),
        "token": data.get("usage", {}),
    })
    return result


def save(models_response: httpx.Response, endpoint: str, retrieved_at: datetime, test: dict | None) -> tuple[Path, Path, list[dict]]:
    """Speichert die Modellliste als JSON und CSV, jeweils mit Datum im Namen."""
    data = models_response.json()
    models = sorted(data.get("data", []), key=lambda model: model.get("id", ""))
    stem = f"modelle_{retrieved_at:%Y-%m-%d}"
    json_path = OUTPUT_DIR / f"{stem}.json"
    csv_path = OUTPUT_DIR / f"{stem}.csv"
    record = {
        "abgerufen_am": retrieved_at.isoformat(timespec="seconds"),
        "endpunkt": endpoint,
        "anzahl_modelle": len(models),
        "header_ratenbegrenzung": rate_limit_headers(models_response),
        "zugangstest": test,
        "antwort_models": data,
    }
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Das Feld „created“ wird nicht übernommen: Die Plattform liefert für alle Modelle
    # denselben Platzhalterwert, der nichts über das Modell aussagt.
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Modell-ID", "Betreiber (owned_by)", "Abgerufen am"])
        for model in models:
            writer.writerow([model.get("id", ""), model.get("owned_by", ""), f"{retrieved_at:%Y-%m-%d}"])
    return json_path, csv_path, models


def main() -> None:
    """Fragt die Modellliste ab, prüft den Zugang und speichert das Ergebnis."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help=f"Basisadresse der API (Standard: {DEFAULT_ENDPOINT})")
    parser.add_argument(
        "--testmodell", default=DEFAULT_TEST_MODEL, help=f"Modell-ID für den Zugangstest (Standard: {DEFAULT_TEST_MODEL})"
    )
    parser.add_argument("--ohne-zugangstest", action="store_true", help="nur die Modellliste abrufen")
    args = parser.parse_args()

    key = api_key()
    retrieved_at = datetime.now().astimezone()
    models_response, _ = request("GET", args.endpoint.rstrip("/") + "/models", key)
    if models_response.status_code != 200:
        sys.exit(f"Modellliste nicht abrufbar (Status {models_response.status_code}): {models_response.text[:500]}")

    test = None
    if not args.ohne_zugangstest:
        if not key:
            print("Kein API-Schlüssel eingetragen, Zugangstest ohne Anmeldung.\n")
        test = access_test(args.endpoint, key, args.testmodell)

    json_path, csv_path, models = save(models_response, args.endpoint, retrieved_at, test)
    print(f"{len(models)} Modelle verfügbar (Stand {retrieved_at:%d.%m.%Y %H:%M}):")
    for model in models:
        print(f"  {model.get('id', '')}  ({model.get('owned_by', '')})")

    if test is None:
        print("\nZugangstest übersprungen.")
    elif test["status"] == 200:
        print(
            f"\nZugang funktioniert: {test['antwortendes_modell']} antwortete in {test['dauer_sekunden']} s "
            f"mit „{test['antwort']}“ (Denkmodus erkannt: {'ja' if test['denkmodus_erkannt'] else 'nein'})."
        )
    elif test["status"] in (401, 403):
        print(f"\nZugang abgelehnt (Status {test['status']}). Bitte den API-Schlüssel in .env prüfen.")
    else:
        print(f"\nZugangstest fehlgeschlagen (Status {test['status']}): {test.get('fehler', '')}")
    print(f"\nGespeichert unter:\n  {json_path.relative_to(PROJECT_DIR)}\n  {csv_path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
