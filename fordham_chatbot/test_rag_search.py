"""Search checks. Run from this folder with: python -m pytest test_rag_search.py

No API key or network needed. The website corpus checks are skipped if data/ is not downloaded.
"""
import json
import pickle
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rank_bm25 import BM25Okapi

from agent_tools import Toolbox
from contacts import CONTACTS
from rag_search import CurrentIndex, dedupe_corpus, search_corpus, tokenize, unique_rows
from schools import TUITION_URL

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def current():
    bundle = json.loads((HERE / "agentforce_current_data.json").read_text(encoding="utf-8"))
    return CurrentIndex(bundle["documents"])


# --- Current 2026-27 documents ---


@pytest.mark.parametrize(
    "question, program, price",
    [
        ("What is the tuition for the MS in Business Analytics?", "(MSBA)", "$69,090"),
        ("How much does the MSBA cost?", "(MSBA)", "$69,090"),
        ("cost of MS in Finance", "(MSF)", "$69,090"),
        ("tuition for the MS in Quantitative Finance", "(MSQF)", "$89,817"),
        ("How much is the online MS in Finance?", "(MSF-ONLINE)", "$69,090"),
        ("How much is the full-time MBA?", "(FTMBA)", "$133,949"),
        ("how much is the professional mba per credit", "(PMBA)", "$2,303 per credit"),
        ("What is the tuition for the Executive MBA?", "(EMBA)", "$145,396"),
    ],
)
def test_tuition_question_puts_that_programs_price_first(current, question, program, price):
    top = current.search(question)[0]["content"]
    assert program in top.splitlines()[0]
    assert price in top


def test_every_program_is_found_by_its_name(current):
    programs = [c for c in current.chunks if c["content"].startswith("Program: ")]
    assert len(programs) == 15
    for chunk in programs:
        name = chunk["content"].splitlines()[0].removeprefix("Program: ").rsplit(" (", 1)[0]
        assert current.search(f"What is the tuition for the {name}?")[0] == chunk, name


@pytest.mark.parametrize(
    "question, filename",
    [
        ("What fees do graduate students pay per term?", "tuition-and-payments_graduate-tuition"),
        ("What are the application deadlines for Gabelli graduate programs?", "admissions-deadlines"),
        ("And when is its fall deadline for international students?", "admissions-deadlines"),
        ("Is the GMAT required?", "admissions-deadlines"),
        ("Who is on the graduate admissions team?", "graduate-admissions-team"),
    ],
)
def test_other_questions_reach_the_right_document(current, question, filename):
    assert any(filename in r["filename"] for r in current.search(question))


def test_current_results_are_unique_and_limited(current):
    for question in ["MSBA tuition", "scholarships for international students", "deadlines", "what is the"]:
        texts = [r["content"] for r in current.search(question)]
        assert len(texts) == len(set(texts)) <= 6


def test_missing_snapshot_returns_nothing():
    assert CurrentIndex([]).search("tuition") == []


# --- Website corpus ---


def _tiny_corpus():
    df = pd.DataFrame(
        {
            "filename": ["index 2.md", "library.md", "index.md", "housing.md"],
            "url": ["u/index", "u/library", "u/index", "u/housing"],
            "content": ["campus map", "library hours", "campus  map", "housing form"],
        }
    )
    embeddings = np.array([[2, 0, 0], [0, 1, 0], [2, 0, 0], [0, 0, 1]], dtype=np.float32)
    return df, embeddings, BM25Okapi([tokenize(t) for t in df["content"]])


def test_dedupe_keeps_the_original_file_and_alignment():
    df, embeddings, bm25 = dedupe_corpus(*_tiny_corpus())
    assert df["filename"].tolist() == ["library.md", "index.md", "housing.md"]
    assert embeddings.tolist() == [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    assert bm25.get_scores(["housing"]).argmax() == 2
    top = search_corpus("campus map", [1, 0, 0], df, embeddings, bm25, top_k=1)
    assert top["filename"].tolist() == ["index.md"]


def test_dedupe_rejects_mismatched_files():
    df, embeddings, bm25 = _tiny_corpus()
    with pytest.raises(ValueError):
        dedupe_corpus(df, embeddings[:2], bm25)
    with pytest.raises(ValueError):
        dedupe_corpus(df.iloc[:2], embeddings[:2], bm25)


def test_real_corpus_returns_five_different_passages():
    paths = [HERE / "data" / n for n in ("corpus.pkl", "embeddings.npy", "bm25_index.pkl")]
    if not all(p.exists() for p in paths):
        pytest.skip("website corpus not downloaded")
    raw = pd.read_pickle(paths[0])
    df, embeddings, bm25 = dedupe_corpus(
        raw, np.load(paths[1], mmap_mode="r"), pickle.loads(paths[2].read_bytes())
    )
    assert len(df) == len(embeddings) == bm25.corpus_size == len(bm25.doc_freqs)
    assert set(raw["content"].map(str.split).map(" ".join)) == set(df["content"].map(str.split).map(" ".join))
    # Stand-in for an embedded question: use a passage's own vector, which must find itself first.
    for row in (0, len(df) // 2, len(df) - 1):
        top = search_corpus(df["content"][row], embeddings[row], df, embeddings, bm25)
        assert top.index[0] == row
        assert top["content"].nunique() == 5


def test_every_contact_number_is_on_its_page():
    path = HERE / "data" / "corpus.pkl"
    if not path.exists():
        pytest.skip("website corpus not downloaded")
    pages = pd.read_pickle(path)
    current_docs = json.loads((HERE / "agentforce_current_data.json").read_text(encoding="utf-8"))["documents"]
    for office, phone, page, _ in (contact for contacts in CONTACTS.values() for contact in contacts):
        text = " ".join(pages.loc[pages["url"].str.rstrip("/") == page.rstrip("/"), "content"])
        text += " ".join(d["content"] for d in current_docs if d["source_url"].rstrip("/") == page.rstrip("/"))
        assert phone in text.replace("(", "").replace(") ", "-"), office


def test_official_tuition_page_is_kept_whole():
    page = TUITION_URL + "graduate-tuition/school-of-law"
    df = pd.DataFrame(
        {
            "filename": ["alias.md", "law.md", "law.md", "law 2.md"],
            "url": ["u/alias", page, page, page],
            "content": ["fees", "tuition", "fees", "fees"],
        }
    )
    assert list(unique_rows(df)) == [1, 2]


# --- Questions that once got a wrong answer: does the search now return the right page? ---


@pytest.fixture(scope="module")
def saved_site(current):
    path = HERE / "data" / "corpus.pkl"
    if not path.exists():
        pytest.skip("website corpus not downloaded")
    raw = pd.read_pickle(path)
    df = raw.iloc[unique_rows(raw)].reset_index(drop=True)
    return df, BM25Okapi([tokenize(text) for text in df["content"]])


def search(saved_site, current, query, today=date(2026, 12, 30)):
    df, bm25 = saved_site
    # No embeddings here, so only keywords rank the pages.
    toolbox = Toolbox(current, df, np.ones((len(df), 2), dtype=np.float32), bm25, lambda text: [1, 0], today)
    return toolbox.search_fordham(query)["passages"]


@pytest.mark.parametrize(
    "query, page, facts, never",
    [
        ("Fordham University freshman GPA requirements", "admission-facts", ["**High School GPA:** 3.75", "not requirements"], ["3.5 GPA"]),
        ("Gabelli graduate programs application fee", "graduate-admissions-deadlines-", ["$150 application fee"], ["$140"]),
        ("MSBA application requirements documents", "graduate-admissions-deadlines-", ["OPTIONAL (academic or professional)"], ["$140"]),
        ("meal plans cost Fordham University 2026", "meal-plans", ["no meal plan prices"], ["$8,060"]),
        ("graduate student housing costs", "housing-rates", ["$31,250", "$36,850", "$15,500", "$17,900"], []),
        ("mental health help", "how-to-make-an-appointment", ["212-636-6225", "718-817-3725"], []),
    ],
)
def test_right_page_comes_first(saved_site, current, query, page, facts, never):
    passages = search(saved_site, current, query)
    assert passages[0]["url"].rstrip("/").endswith(page)
    first, everything = str(passages[0]), str(passages)
    assert all(fact in first for fact in facts)
    assert not any(wrong in everything for wrong in never)


def test_graduate_housing_leaves_out_undergraduate_rooms(saved_site, current):
    assert "$25,200" not in search(saved_site, current, "graduate student housing costs")[0]["text"]
    assert "$25,200" in search(saved_site, current, "Rose Hill housing cost for undergraduates")[0]["text"]


@pytest.mark.parametrize("query", ["Rose Hill campus living costs 2026", "graduate student housing costs", "dorm room prices"])
def test_housing_uses_room_rates_not_estimates(saved_site, current, query):
    text = str(search(saved_site, current, query))
    assert "housing-rates" in text and "$27,110" not in text and "$13,555" not in text
    assert "$13,015" not in text  # its room type is missing from the saved page


def test_meal_plan_note_matches_the_page(saved_site, current):
    page = search(saved_site, current, "is a meal plan required")[0]
    for hall in ("Walsh", "Campbell", "Salice", "Conley", "McKeon"):
        assert hall in page["note"] and hall in page["text"]


def test_graduate_scholarships_leave_out_undergraduate_awards(saved_site, current):
    text = str(search(saved_site, current, "scholarships for international graduate students"))
    assert "Presidential Scholarship is awarded" not in text and "$30,000" in text


@pytest.mark.parametrize(
    "query, today, waiver, never",
    [
        ("MSBA application fee", date(2026, 12, 30), "NOT waived any more", "waived for MS"),
        ("MSBA application fee", date(2026, 9, 30), "if they apply by October 9, 2026", "NOT waived"),
        ("Executive MBA application fee", date(2026, 12, 30), "if they apply by February 19, 2027", "NOT waived"),
    ],
)
def test_fee_waiver_depends_on_program_and_today(saved_site, current, query, today, waiver, never):
    text = search(saved_site, current, query, today)[0]["text"]
    assert waiver in text and never not in text
    assert ("Round 1: CLOSED on October 9, 2026" in text) == (today > date(2026, 10, 9))


def test_recommendation_letter_rule_fits_the_program(saved_site, current):
    msba = search(saved_site, current, "MSBA application requirements")[0]["text"]
    mba = search(saved_site, current, "Full-time MBA application requirements")[0]["text"]
    assert "REQUIRED for MBA" not in msba and "video elevator pitch" not in msba and "OPTIONAL" in msba
    assert "REQUIRED for MBA" in mba and "video elevator pitch" in mba


def test_other_groups_pages_still_show_when_asked_for(saved_site, current):
    assert "$8,060" in str(search(saved_site, current, "Via Fordham English program fees and meal plan"))
