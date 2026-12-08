"""Vergleich der Suchverfahren und Embedding-Modelle ohne Sprachmodell.

Für jeden Testfall mit Musterquelle wird geprüft, auf welchem Rang die Quelle der
Musterantwort gefunden wird. Verglichen werden die lexikalische Suche (BM25) sowie je
Embedding-Modell die dichte und die hybride Suche.

Die Suchanfrage entsteht wie im Chatbot, aber ohne die Umformulierung durch das
Sprachmodell: Bei Fragen mit Rückfrage wird die Antwort auf die Rückfrage an die Frage
angehängt, wie es die Steuerung bei kurzen Angaben ohne Sprachmodell tut. Danach werden
Abkürzungen von Studiengängen aufgelöst. Aus jeder Ergebnisliste werden ältere Fassungen
von Ordnungen aussortiert, wie vor der Übergabe an das Sprachmodell.

Kennzahlen je Verfahren:

- Treffer unter den ersten 1, 5, 10 und 20 Chunks. Die ersten fünf entsprechen den
  Chunks, die der Chatbot an das Sprachmodell übergibt.
- Mittlerer reziproker Rang (MRR) über diese fünf Chunks.

Verglichen werden die Adressen ohne Sprungmarke und abschließenden Schrägstrich. Da
dieselbe Information teils auf mehreren Seiten steht, ist das eine Untergrenze.
"""

import csv
import gc
import json
import logging
import math
import statistics
import time
from datetime import datetime
from pathlib import Path

from chatbot.config import Config
from chatbot.controller import expand_abbreviations, prefer_current
from chatbot.grading import expected_behaviour, normalize_url
from chatbot.retrieval import HybridRetriever, RetrievedChunk, reciprocal_rank_fusion
from chatbot.testrun import commit_info, load_testset

logger = logging.getLogger(__name__)

CUTOFFS = (1, 5, 10, 20)
# Tiefe der Ergebnislisten vor dem Aussortieren älterer Fassungen
DEPTH = 60


def build_query(case: dict[str, str], config: Config) -> str:
    """Suchanfrage eines Testfalls ohne Sprachmodell (siehe Modulbeschreibung)."""
    query = case["Frage"].strip()
    addition = case.get("Antwort auf Rückfrage", "").strip()
    if addition:
        query = f"{query} {addition}"
    return expand_abbreviations(query, config.chatbot.programs)


def _results(retriever: HybridRetriever, ids: list[str], dense: list[str], lexical: list[str]) -> list[RetrievedChunk]:
    """Wandelt eine Liste von Chunk-IDs in Suchergebnisse mit beiden Rangplätzen um."""
    return [
        RetrievedChunk(
            chunk=retriever.chunk(chunk_id),
            score=0.0,
            dense_rank=dense.index(chunk_id) + 1 if chunk_id in dense else None,
            lexical_rank=lexical.index(chunk_id) + 1 if chunk_id in lexical else None,
        )
        for chunk_id in ids
    ]


def rankings(retriever: HybridRetriever, query: str, top_k: int) -> dict[str, dict]:
    """Ergebnislisten von BM25, dichter und hybrider Suche zu einer Anfrage.

    Returns:
        Je Verfahren die übergebenen Chunks (wie im Chatbot), eine längere Rangliste für die
        Treffer unter den ersten 10 und 20 sowie die Dauer der Suche.
    """
    candidates = retriever.config.candidates
    started = time.perf_counter()
    embedding, wait = retriever.embedder.embed_query(query)
    dense = [chunk_id for chunk_id, _ in retriever.vector_index.search(embedding, DEPTH)]
    # Ohne Wartezeit der Drosselung, die nur bei vielen Anfragen in Folge anfällt
    dense_seconds = time.perf_counter() - started - wait
    started = time.perf_counter()
    lexical = [chunk_id for chunk_id, _ in retriever.keyword_index.search(query, DEPTH)]
    lexical_seconds = time.perf_counter() - started
    # Für die hybride Suche wie im Chatbot je Verfahren nur die konfigurierten Kandidaten
    dense_candidates = [chunk_id for chunk_id, _ in retriever.vector_index.search(embedding, candidates)]
    fused = [chunk_id for chunk_id, _ in reciprocal_rank_fusion([dense_candidates, lexical[:candidates]], retriever.config.rrf_k)]

    lists = {"bm25": (lexical, lexical_seconds), "dicht": (dense, dense_seconds), "hybrid": (fused, dense_seconds + lexical_seconds)}
    output = {}
    for method, (ids, seconds) in lists.items():
        output[method] = {
            # Wie in der Steuerung: dreifache Menge anfordern, ältere Fassungen aussortieren, kürzen
            "passed": prefer_current(_results(retriever, ids[: top_k * 3], dense, lexical), query)[:top_k],
            "ranked": prefer_current(_results(retriever, ids, dense, lexical), query)[: max(CUTOFFS)],
            "seconds": seconds,
        }
    return output


def first_hit(results: list[RetrievedChunk], reference: str) -> int | None:
    """Rang des ersten Chunks mit der Adresse der Musterquelle, sonst ``None``."""
    return next((rank for rank, result in enumerate(results, start=1) if normalize_url(result.chunk.url) == reference), None)


def _passed_hit(case: dict, key: str) -> bool:
    """Ist die Musterquelle unter den übergebenen Chunks des Verfahrens ``key``?"""
    return case["verfahren"][key]["rang_uebergeben"] is not None


def mcnemar_exact(only_first: int, only_second: int) -> float:
    """Zweiseitiger exakter McNemar-Test (Binomialtest auf den abweichenden Paaren)."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _summary(cases: list[dict], key: str) -> dict:
    """Kennzahlen eines Verfahrens über eine Menge von Testfällen."""
    n = len(cases)
    passed = [case["verfahren"][key]["rang_uebergeben"] for case in cases]
    ranked = [case["verfahren"][key]["rang"] for case in cases]
    summary = {"faelle": n}
    for cutoff in CUTOFFS:
        source = passed if cutoff == 5 else ranked
        hits = sum(rank is not None and rank <= cutoff for rank in source)
        summary[f"treffer_{cutoff}"] = hits
        summary[f"anteil_{cutoff}"] = round(hits / n, 3) if n else None
    summary["mrr_5"] = round(sum(1 / rank for rank in passed if rank) / n, 3) if n else None
    return summary


def compare_retrieval(
    index_dir: Path, config: Config, testset: Path, output_dir: Path, project_dir: Path, models: list[str]
) -> Path:
    """Führt den Vergleich durch und speichert Fälle und Kennzahlen.

    Args:
        index_dir: Ordner mit Stichwort- und Vektorindizes.
        config: Gesamte Konfiguration.
        testset: CSV-Datei des Testdatensatzes.
        output_dir: Ordner, unter dem der Vergleich angelegt wird.
        project_dir: Hauptordner des Projekts (für Commit und relative Pfade).
        models: Schlüssel der Embedding-Modelle.

    Returns:
        Der Ordner mit den Ergebnissen.
    """
    started_at = datetime.now().astimezone()
    rows = [row for row in load_testset(testset) if row.get("Quelle", "").strip()]
    cases = [
        {
            "nr": row["Nr."],
            "frage": row["Frage"],
            "suchanfrage": build_query(row, config),
            "musterquelle": row["Quelle"].strip(),
            "quelltyp": "pdf" if ".pdf" in row["Quelle"].lower() else "seite",
            "erwartet": expected_behaviour(row),
            "verfahren": {},
        }
        for row in rows
    ]
    top_k = config.retrieval.top_k
    seconds: dict[str, list[float]] = {}
    for model in models:
        logger.info("Embedding-Modell %s", model)
        retriever = HybridRetriever(index_dir, config, model)
        for case in cases:
            reference = normalize_url(case["musterquelle"])
            for method, result in rankings(retriever, case["suchanfrage"], top_k).items():
                # BM25 hängt nicht vom Embedding-Modell ab und wird nur einmal erfasst.
                key = "bm25" if method == "bm25" else f"{method}_{model}"
                if key in case["verfahren"]:
                    continue
                case["verfahren"][key] = {
                    "rang_uebergeben": first_hit(result["passed"], reference),
                    "rang": first_hit(result["ranked"], reference),
                    "uebergeben": [
                        {"url": r.chunk.url, "seite": r.chunk.page, "titel": r.chunk.title} for r in result["passed"]
                    ],
                }
                seconds.setdefault(key, []).append(result["seconds"])
        # Modell freigeben, bevor das nächste geladen wird
        del retriever
        gc.collect()

    keys = list(cases[0]["verfahren"])
    summary = {
        key: {
            "alle": _summary(cases, key),
            "seiten": _summary([c for c in cases if c["quelltyp"] == "seite"], key),
            "pdf": _summary([c for c in cases if c["quelltyp"] == "pdf"], key),
            "mit_rueckfrage": _summary([c for c in cases if c["erwartet"] == "rueckfrage"], key),
            "ohne_rueckfrage": _summary([c for c in cases if c["erwartet"] != "rueckfrage"], key),
            "suchzeit_median_ms": round(statistics.median(seconds[key]) * 1000, 1),
        }
        for key in keys
    }
    # Paarweiser Vergleich der Treffer unter den übergebenen fünf Chunks
    pairs = []
    for i, first in enumerate(keys):
        for second in keys[i + 1 :]:
            only_first = sum(_passed_hit(c, first) and not _passed_hit(c, second) for c in cases)
            only_second = sum(_passed_hit(c, second) and not _passed_hit(c, first) for c in cases)
            pairs.append({
                "verfahren": [first, second],
                "nur_erstes": only_first,
                "nur_zweites": only_second,
                "p_mcnemar": round(mcnemar_exact(only_first, only_second), 3),
            })

    run_dir = output_dir / f"{started_at:%Y-%m-%d_%H%M}_{index_dir.name}"
    run_dir.mkdir(parents=True, exist_ok=False)
    info = {
        "beginn": started_at.isoformat(timespec="seconds"),
        "commit": commit_info(project_dir),
        "index": str(index_dir),
        "testdatensatz": str(testset.relative_to(project_dir)) if testset.is_relative_to(project_dir) else str(testset),
        "faelle_mit_musterquelle": len(cases),
        "embedding_modelle": {model: config.embedding.models[model].repo for model in models},
        "suche": {"uebergebene_chunks": top_k, "kandidaten_je_verfahren": config.retrieval.candidates,
                  "rrf_k": config.retrieval.rrf_k, "ef_search": config.retrieval.ef_search},
        "kennzahlen": summary,
        "paarvergleich_treffer_5": pairs,
    }
    (run_dir / "vergleich.json").write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (run_dir / "faelle.jsonl").open("w", encoding="utf-8") as file:
        for case in cases:
            file.write(json.dumps(case, ensure_ascii=False) + "\n")
    _write_tables(run_dir, cases, summary, keys)
    return run_dir


def _write_tables(run_dir: Path, cases: list[dict], summary: dict, keys: list[str]) -> None:
    """Schreibt Kennzahlen und Rang je Fall als CSV, zum Lesen in Excel oder Numbers."""
    with (run_dir / "kennzahlen.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Verfahren", "Fälle", "Treffer@1", "Treffer@5", "Treffer@10", "Treffer@20", "MRR@5",
                         "Treffer@5 Seiten", "Treffer@5 PDF", "Suchzeit Median (ms)"])
        for key in keys:
            s = summary[key]
            writer.writerow([key, s["alle"]["faelle"], *(s["alle"][f"treffer_{c}"] for c in CUTOFFS),
                             str(s["alle"]["mrr_5"]).replace(".", ","), s["seiten"]["treffer_5"], s["pdf"]["treffer_5"],
                             str(s["suchzeit_median_ms"]).replace(".", ",")])
    with (run_dir / "faelle.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(["Nr.", "Frage", "Suchanfrage", "Musterquelle", *(f"Rang {key}" for key in keys)])
        for case in cases:
            writer.writerow([case["nr"], case["frage"], case["suchanfrage"], case["musterquelle"],
                             *(case["verfahren"][key]["rang"] or "" for key in keys)])
