# Technische Tests

Testdatensatz, Testläufe und Auswertungen des Studien-Assistenten. Die Befehle stehen in der README im Hauptordner.

## Inhalt

| Pfad | Inhalt |
|---|---|
| `testdatensatz.csv` | 58 Testfragen aus der Befragung im Originalwortlaut mit Kontext, Antwort auf eine Rückfrage, Musterantwort, Quelle und erwartetem Verhalten (33 direkt beantwortbar, 15 nach Rückfrage, 10 nicht beantwortbar) |
| `bewerter-prompt.txt` | Prompt des Bewerter-LLM mit allen Kriterien |
| `modelle/` | Liste der Modelle der KI-Plattform vom 30.11.2026 (`modelle_2026-11-30.csv` und `.json`) und das Skript, das sie abruft |
| `retrieval/` | Vergleich von BM25, dichter und hybrider Suche mit drei Embedding-Modellen vom 30.11.2026, ohne Sprachmodell |
| `laeufe/` | Testläufe, je Lauf ein Ordner (siehe unten) |
| `vergleich/` | Vergleich aller bewerteten Testläufe über die 58 Testfragen |

## Testläufe

| Ordner | Sprachmodell | Suche | Zweck |
|---|---|---|---|
| `2026-11-17_0723_apertus_nomic` | Apertus 1.5 8B, lokal (mlx-lm) | Nomic Embed v2, hybrid | Ausgangsstand vor dem Umstieg auf die KI-Plattform |
| `2026-12-02_1447_qwen3.8-27b_e5` | `qwen3.8-27b` (THL) | e5, hybrid | Modellvergleich; gewähltes Modell |
| `2026-12-02_1453_gemma4-31b_e5` | `gemma4-31b` (THL) | e5, hybrid | Modellvergleich |
| `2026-12-02_1458_mistral-35-medium-128b_e5` | `mistral-35-medium-128b` (THL) | e5, hybrid | Modellvergleich |
| `2026-12-02_1504_qwen3.5-397b-a17b_e5` | `qwen3.5-397b-a17b` (GWDG) | e5, hybrid | Modellvergleich |
| `2026-12-07_1553_qwen3.8-27b_e5` | `qwen3.8-27b` (THL) | e5, hybrid | Wiederholung zur Prüfung der Reproduzierbarkeit (Antworten wortgleich) |
| `2026-12-08_1436_qwen3.8-27b_ohne-rag` | `qwen3.8-27b` (THL) | keine | Referenz ohne Wissensbasis |

Dateien je Lauf:

| Datei | Inhalt |
|---|---|
| `lauf.json` | Beginn und Ende, Commit, Sprachmodell (Modell-ID, Name, unter dem die Plattform geantwortet hat, Zusatzangaben wie das Abschalten des Denkmodus), Embedding-Modell, Index, Zahl der Anfragen und Wartezeiten, verwendete Prompt-Dateien |
| `ergebnisse.jsonl` | jede Nachricht mit Suchanfrage, Antwort, Quellen, den fünf übergebenen Chunks im Wortlaut, Zeiten und Token |
| `ergebnisse.csv` | je Testfrage Antwort, Quelle des Chatbots, Musterquelle, Fallback und Antwortzeit |
| `bewertung.jsonl` | je Testfrage Urteil des Bewerters mit Begründung und eigene Kennzahlen |
| `bewertung.csv` | dasselbe als Tabelle |
| `kennzahlen.json` | Zusammenfassung der Urteile und eigenen Kennzahlen |
| `bewertung.json`, `bewertung.log`, `bewerter-prompt.txt` | Bewerter, Zeitpunkt, Token, Protokoll und verwendeter Prompt |
| `prompts/`, `konfiguration.toml` | verwendete Prompt-Dateien und Konfiguration |

Antwortzeiten sind ohne die eigene Drosselung und ohne Wiederholungen nach Ratenbegrenzung angegeben; diese Wartezeit steht getrennt in `ergebnisse.jsonl`.

**Code-Stand:** Die Läufe vom 2.12.2026 entstanden vor dem Commit ihres Codes; `lauf.json` nennt daher den vorherigen Commit und die noch nicht eingecheckten Dateien. Ihr Code entspricht dem Git-Tag `testlaeufe-2026-12-02`. Der Stand für die Abgabe ist der Tag `v1.0.0`.

## Vergleich der Testläufe

`vergleich/` entsteht mit `uv run python main.py compare` aus den bewerteten Läufen:

| Datei | Inhalt |
|---|---|
| `gesamtuebersicht.csv` | je Lauf die Zahl der Testfragen je Kategorie und die drei Kennzahlen |
| `faelle.csv` | Kategorie jeder Testfrage in jedem Lauf |
| `paarvergleiche.csv` | gepaarter Vergleich je zwei Läufe und Kennzahl (exakter McNemar-Test) |
| `vergleich.json` | alle Angaben mit Zeitpunkt und Commit |

Kategorien: korrekt, teilweise, falsch, Verweis an den Studierendenservice obwohl die Quelle der Musterantwort übergeben war („Stelle lag vor“), Verweis weil die Suche sie nicht lieferte („Stelle fehlte“), nicht beantwortbare Frage richtig behandelt oder Antwort erfunden. Kennzahlen: richtig für Nutzende (korrekt und richtige Verweise), richtig für das Sprachmodell (zusätzlich Verweise, wenn die Stelle fehlte), falsch oder erfunden.

## Hinweise

- Die Musterantwort zu Nr. 22 („Wann startet das Wintersemester?“) nennt nur den Beginn der Vorlesungszeit. Die Antwort „1. Oktober“ (Beginn des Semesters) steht ebenfalls auf der Musterquelle und ist richtig, wurde vom Bewerter aber als falsch gewertet. Testdatensatz und Urteile sind unverändert; mit Korrektur hätte jedes der vier Plattform-Modelle eine richtige Antwort mehr und eine falsche weniger.
- Der Abgleich der Quellen erfolgt über die Adresse. Steht dieselbe Information auf einer anderen Seite, zählt sie nicht als Treffer; die Werte zur Suche sind daher eine Untergrenze.
