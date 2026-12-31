"""Search logic for the Fordham chatbot, kept free of Streamlit so it can be tested."""
import csv
import io
import re

import numpy as np
from rank_bm25 import BM25Okapi

from schools import TUITION_URL

CHUNK_SIZE = 1200
CHUNK_STEP = 1000
VECTOR_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

# Filler words that would otherwise outweigh the words that matter ("tuition", "deadline").
STOPWORDS = frozenset(
    "a about an and are as at be by can do does for from get have how i in is it its "
    "many me much my of on or per please tell that the their there this to was what when where "
    "which who will with would you your".split()
)

COST_WORDS = frozenset("afford cost costs expensive fee fees price pricing tuition".split())


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def _text_key(text):
    """Texts that differ only in whitespace count as the same passage."""
    return " ".join(str(text).split())


# --- Website corpus -------------------------------------------------------------------


def unique_rows(df):
    """Positions of the rows to keep, one per distinct passage, in their original order.

    The scrape contains macOS copies ("index 2.md" beside "index.md"), so prefer the original. Each school's official
    tuition page is kept whole, even where another page repeats part of it.
    """
    is_copy = df["filename"].astype(str).str.contains(r" \d+\.md$", regex=True).to_numpy()
    is_tuition = df["url"].astype(str).str.startswith(TUITION_URL).to_numpy()
    keys = df["content"].map(_text_key).to_numpy()
    urls = df["url"].to_numpy()
    seen, keep = set(), []
    for i in np.lexsort((is_copy, ~is_tuition)):  # tuition pages first, and originals before copies
        key = (urls[i], keys[i]) if is_tuition[i] else keys[i]
        if key not in seen:
            seen.update((key, keys[i]))
            keep.append(i)
    return np.sort(np.array(keep, dtype=int))


def dedupe_corpus(df, embeddings, bm25=None):
    """Drop repeated passages from the corpus and both indexes, keeping them aligned."""
    if len(df) != len(embeddings):
        raise ValueError(f"Corpus has {len(df)} rows but embeddings has {len(embeddings)} rows.")
    if bm25 is not None and bm25.corpus_size != len(df):
        raise ValueError(f"Corpus has {len(df)} rows but the BM25 index has {bm25.corpus_size}.")

    keep = unique_rows(df)
    df = df.iloc[keep].reset_index(drop=True)
    # Unit length, so a plain dot product is the cosine similarity at query time.
    embeddings = np.array(embeddings[keep], dtype=np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    if bm25 is not None:
        # Word weights (idf) stay as built; only the per-passage data is trimmed.
        bm25.doc_freqs = [bm25.doc_freqs[i] for i in keep]
        bm25.doc_len = [bm25.doc_len[i] for i in keep]
        bm25.corpus_size = len(keep)
    return df, embeddings, bm25


def search_corpus(query, query_embedding, df, embeddings, bm25=None, top_k=5):
    """Hybrid search: 70% meaning (vectors) and 30% keywords (BM25)."""
    vector = np.asarray(query_embedding, dtype=np.float32)
    scores = embeddings @ (vector / np.linalg.norm(vector))
    if bm25 is not None:
        keyword = bm25.get_scores(tokenize(query))
        if keyword.max() > 0:
            keyword = keyword / keyword.max()
        scores = scores * VECTOR_WEIGHT + keyword * KEYWORD_WEIGHT
    return df.iloc[np.argsort(scores)[::-1][:top_k]]


# --- Current 2026-27 admissions snapshot ----------------------------------------------


def _money(value):
    return f"${float(value):,.0f}"


def _program_passage(row):
    """One spreadsheet row as labelled text, so a price never loses its program name."""
    name, code = row["Name"], row["Program_Code__c"]
    lines = [f"Program: {name} ({code}), 2026-2027"]
    credits, rate, total = row["Credits__c"], row["Rate_Per_Credit__c"], row["Program_Total_Tuition__c"]
    if total:
        lines.append(f"Tuition: {_money(total)} flat price for the program")
    elif rate and credits:
        lines.append(
            f"Tuition: {_money(rate)} per credit x {credits} credits = "
            f"{_money(float(rate) * float(credits))} total tuition, before fees"
        )
    elif rate:
        lines.append(f"Tuition: {_money(rate)} per credit, before fees")
    if total or rate:
        lines.append("This is the current price. It replaces older figures on program pages.")
    if row["Enrichment_Fee__c"]:
        lines.append(f"One-time enrichment fee: {_money(row['Enrichment_Fee__c'])}")
    for label, column in [
        ("Credits", "Credits__c"),
        ("Format", "Format__c"),
        ("Length", "Length__c"),
        ("Start terms", "Start_Terms__c"),
        ("STEM designated", "STEM_Designated__c"),
        ("F-1 visa eligible", "F1_Eligible__c"),
        ("Deadline track", "Deadline_Track__c"),
        ("Ideal for", "Ideal_For__c"),
        ("Key courses", "Key_Courses__c"),
    ]:
        if row[column]:
            lines.append(f"{label}: {row[column]}")
    return "\n".join(lines)


class CurrentIndex:
    """Keyword search over the curated 2026-27 documents."""

    def __init__(self, documents):
        self.chunks = []
        self.aliases = {}  # "msba" -> ["ms", "in", "business", "analytics"]
        self.programs = []  # (words that name the program, its passage)
        self.program_rows = {}  # "MSBA" -> its spreadsheet row
        self.documents = documents
        seen = set()
        for doc in documents:
            for chunk in self._split(doc):
                key = _text_key(chunk["content"])
                if key and key not in seen:
                    seen.add(key)
                    self.chunks.append(chunk)
        # Index the file name too: it says what the page is about when a chunk does not.
        self.bm25 = (
            BM25Okapi([tokenize(c["filename"].replace("_", " ")) + tokenize(c["content"]) for c in self.chunks])
            if self.chunks
            else None
        )

    def _split(self, doc):
        content = doc.get("content", "")
        base = {
            "filename": doc.get("filename", "current admissions data"),
            "source_url": doc.get("source_url", "#"),
        }
        if base["filename"].endswith(".csv") and content.startswith("Name,Program_Code__c"):
            for row in csv.DictReader(io.StringIO(content)):
                self.aliases[row["Program_Code__c"].lower()] = tokenize(row["Name"])
                chunk = {
                    **base,
                    "source_url": row["Program_URL__c"] or base["source_url"],
                    "content": _program_passage(row),
                    "program_code": row["Program_Code__c"],
                }
                self.program_rows[row["Program_Code__c"]] = row
                name_words = frozenset(tokenize(row["Name"])) - STOPWORDS - {"ms"}
                self.programs.append((name_words, chunk))
                self.programs.append((frozenset(tokenize(row["Program_Code__c"])), chunk))
                if row["Program_Code__c"] == "PMBA":
                    self.programs.append((frozenset({"part", "time", "mba"}), chunk))
                yield chunk
            return
        for start in range(0, len(content), CHUNK_STEP):
            yield {**base, "content": content[start:start + CHUNK_SIZE].strip()}
            if start + CHUNK_SIZE >= len(content):
                break

    def query_terms(self, query):
        words = tokenize(query)
        terms = [w for w in words if w not in STOPWORDS]
        if COST_WORDS.intersection(words) or "how much" in " ".join(words):
            terms.append("tuition")
        for word in words:
            terms.extend(w for w in self.aliases.get(word, []) if w not in STOPWORDS)
        return list(dict.fromkeys(terms)) or words

    def named_programs(self, query):
        """Passages for programs the question names, by title or code.

        The most specific name wins: "quantitative finance" does not also match "finance".
        """
        words = set(tokenize(query))
        matches = [(name, chunk) for name, chunk in self.programs if name <= words]
        found = []
        for name, chunk in matches:
            if not any(name < other for other, _ in matches) and chunk not in found:
                found.append(chunk)
        return found

    def search(self, query, limit=6, per_source=2):
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(self.query_terms(query))
        # A named program's own row goes first; unrelated programs' rows are then left out.
        results = self.named_programs(query)[:3]
        counts = {chunk["filename"]: per_source for chunk in results}
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] <= 0 or len(results) == limit:
                break
            chunk = self.chunks[i]
            if counts.get(chunk["filename"], 0) < per_source:
                counts[chunk["filename"]] = counts.get(chunk["filename"], 0) + 1
                results.append(chunk)
        return results
