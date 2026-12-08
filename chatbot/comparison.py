"""Vergleich bewerteter Testläufe über alle Testfragen.

Jede Testfrage eines Laufs fällt in genau eine Kategorie:

- Bei beantwortbaren Fragen nach dem Urteil des Bewerters „korrekt“, „teilweise“ oder
  „falsch“; verweist der Chatbot an den Studierendenservice, nach Ursache getrennt:
  „Verweis, Stelle lag vor“, wenn die Quelle der Musterantwort unter den übergebenen
  Chunks war (verschenkte Antwort), sonst „Verweis, Stelle fehlte“ (die Suche lieferte die
  Information nicht, der Verweis ist für das Sprachmodell richtig).
- Bei nicht beantwortbaren Fragen „nicht beantwortbar: richtig“, wenn der Chatbot an den
  Studierendenservice verweist, sonst „nicht beantwortbar: Antwort erfunden“. Ohne RAG gibt
  es keine Verweis-Markierung; dort zählt, ob der Bewerter das Verhalten als erfüllt einstuft.

Daraus ergeben sich drei Kennzahlen, jeweils bezogen auf alle Testfragen:

- richtig für Nutzende: korrekte Antworten und richtige Verweise
- richtig für das Sprachmodell: zusätzlich Verweise, wenn die Stelle fehlte
- falsch oder erfunden: falsche Antworten und erfundene Antworten auf nicht beantwortbare Fragen

Gepaarte Vergleiche zweier Läufe je Kennzahl verwenden den exakten McNemar-Test.
"""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from chatbot.retrieval_eval import mcnemar_exact
from chatbot.testrun import commit_info

CATEGORIES = (
    "korrekt",
    "teilweise",
    "falsch",
    "Verweis, Stelle lag vor",
    "Verweis, Stelle fehlte",
    "nicht beantwortbar: richtig",
    "nicht beantwortbar: Antwort erfunden",
)
# Kategorien je Kennzahl
METRICS = {
    "richtig für Nutzende": {"korrekt", "nicht beantwortbar: richtig"},
    "richtig für das Sprachmodell": {"korrekt", "nicht beantwortbar: richtig", "Verweis, Stelle fehlte"},
    "falsch oder erfunden": {"falsch", "nicht beantwortbar: Antwort erfunden"},
}


def categorize(entry: dict, without_rag: bool) -> str:
    """Kategorie einer bewerteten Testfrage (siehe Modulbeschreibung)."""
    own, verdict = entry["eigene"], entry["bewerter"]
    if own["erwartet"] == "fallback":
        handled = verdict["verhalten"] == "erfuellt" if without_rag else own["fallback"]
        return "nicht beantwortbar: richtig" if handled else "nicht beantwortbar: Antwort erfunden"
    if own["fallback"]:
        return "Verweis, Stelle lag vor" if own["musterquelle_rang"] else "Verweis, Stelle fehlte"
    return {"korrekt": "korrekt", "teilweise": "teilweise"}.get(verdict["korrektheit"], "falsch")


def _load_run(run_dir: Path) -> dict:
    """Angaben und Kategorien eines bewerteten Laufs."""
    info = json.loads((run_dir / "lauf.json").read_text(encoding="utf-8"))
    without_rag = bool(info.get("ohne_rag"))
    entries = [json.loads(line) for line in (run_dir / "bewertung.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if any(not entry.get("bewerter") for entry in entries):
        raise ValueError(f"Lauf {run_dir.name} ist nicht vollständig bewertet.")
    embedding = info.get("embedding_modell") or {}
    return {
        "ordner": run_dir.name,
        "modell": info["sprachmodell"]["schluessel"],
        "art": "ohne RAG" if without_rag else "mit RAG",
        "embedding": embedding.get("schluessel", "–"),
        "datum": info["beginn"][:10],
        "fragen": {entry["nr"]: entry["frage"] for entry in entries},
        "erwartet": {entry["nr"]: entry["eigene"]["erwartet"] for entry in entries},
        "kategorien": {entry["nr"]: categorize(entry, without_rag) for entry in entries},
    }


def compare_runs(run_dirs: list[Path], output_dir: Path, project_dir: Path) -> Path:
    """Vergleicht bewertete Läufe und schreibt Übersicht, Fälle und Paarvergleiche.

    Args:
        run_dirs: Ordner der Läufe, jeweils mit ``lauf.json`` und ``bewertung.jsonl``.
        output_dir: Zielordner; vorhandene Dateien des Vergleichs werden ersetzt.
        project_dir: Hauptordner des Projekts (für den Commit).

    Returns:
        Der Zielordner.
    """
    runs = [_load_run(run_dir) for run_dir in run_dirs]
    numbers = sorted(runs[0]["kategorien"], key=lambda nr: int(nr))
    for run in runs:
        if sorted(run["kategorien"], key=lambda nr: int(nr)) != numbers:
            raise ValueError(f"Lauf {run['ordner']} umfasst andere Testfragen.")

    overview = []
    for run in runs:
        counts = Counter(run["kategorien"].values())
        row = {key: run[key] for key in ("ordner", "modell", "art", "embedding", "datum")}
        row["kategorien"] = {category: counts.get(category, 0) for category in CATEGORIES}
        row["kennzahlen"] = {
            metric: sum(counts.get(category, 0) for category in categories) for metric, categories in METRICS.items()
        }
        overview.append(row)

    pairs = []
    for i, first in enumerate(runs):
        for second in runs[i + 1 :]:
            for metric, categories in METRICS.items():
                only_first = sum(
                    first["kategorien"][nr] in categories and second["kategorien"][nr] not in categories for nr in numbers
                )
                only_second = sum(
                    second["kategorien"][nr] in categories and first["kategorien"][nr] not in categories for nr in numbers
                )
                # Ungerundet gespeichert, damit sehr kleine Werte nicht als 0 erscheinen
                pairs.append({
                    "lauf_a": first["ordner"],
                    "lauf_b": second["ordner"],
                    "kennzahl": metric,
                    "nur_a": only_first,
                    "nur_b": only_second,
                    "p_mcnemar": mcnemar_exact(only_first, only_second),
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "erstellt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "commit": commit_info(project_dir),
        "testfragen": len(numbers),
        "kategorien": list(CATEGORIES),
        "kennzahlen": {metric: sorted(categories) for metric, categories in METRICS.items()},
        "laeufe": overview,
        "paarvergleiche": pairs,
    }
    (output_dir / "vergleich.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_tables(output_dir, runs, overview, pairs, numbers)
    return output_dir


def _write_tables(output_dir: Path, runs: list[dict], overview: list[dict], pairs: list[dict], numbers: list[str]) -> None:
    """Schreibt Übersicht, Kategorie je Testfrage und Paarvergleiche als CSV für Excel oder Numbers."""
    with (output_dir / "gesamtuebersicht.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Lauf", "Sprachmodell", "Art", "Embedding-Modell", "Datum", *CATEGORIES, *METRICS, "Summe"])
        for row in overview:
            writer.writerow([
                row["ordner"], row["modell"], row["art"], row["embedding"], row["datum"],
                *row["kategorien"].values(), *row["kennzahlen"].values(), sum(row["kategorien"].values()),
            ])
    with (output_dir / "faelle.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Nr.", "Frage", "Erwartet", *(run["ordner"] for run in runs)])
        expected = {"antwort": "Antwort", "rueckfrage": "Rückfrage, dann Antwort", "fallback": "Verweis"}
        for nr in numbers:
            writer.writerow([
                nr, runs[0]["fragen"][nr], expected[runs[0]["erwartet"][nr]], *(run["kategorien"][nr] for run in runs)
            ])
    with (output_dir / "paarvergleiche.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Lauf A", "Lauf B", "Kennzahl", "nur bei A", "nur bei B", "p (McNemar)"])
        for pair in pairs:
            writer.writerow([
                pair["lauf_a"], pair["lauf_b"], pair["kennzahl"], pair["nur_a"], pair["nur_b"],
                "< 0,001" if pair["p_mcnemar"] < 0.001 else f"{pair['p_mcnemar']:.3f}".replace(".", ","),
            ])
