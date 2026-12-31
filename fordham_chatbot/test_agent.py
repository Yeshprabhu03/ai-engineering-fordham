"""Agent checks. Run from this folder with: python -m pytest test_agent.py

No API key or network needed: a scripted stand-in plays the model.
"""
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from agent import MAX_CALLS, MAX_STEPS, remove_unsupported_links, run_agent
from agent_tools import TOOL_NAMES, TOOLS, Toolbox
from figures import Evidence
from rag_search import CurrentIndex
from schools import SCHOOLS, TUITION_URL, academic_years, named_subjects, page_subject

INDEX = CurrentIndex(
    json.loads((Path(__file__).parent / "agentforce_current_data.json").read_text(encoding="utf-8"))["documents"]
)


def make_toolbox(today=date(2026, 12, 30)):
    df = pd.DataFrame({"filename": ["housing.md"], "url": ["u/housing"], "content": ["housing form"]})
    return Toolbox(INDEX, df, np.ones((1, 2), dtype=np.float32), None, embed=lambda text: [1, 0], today=today)


@pytest.mark.parametrize(
    "answer, ok",
    [
        ("Admitted students average a GPA of **3.75**.", True),
        ("The average is a 3.75 GPA on a 4.0 scale.", True),
        ("You need a GPA of at least **3.5** on a 4.0 scale.", False),
        ("You need a 3.5 GPA.", False),
        ("The program is 1.5 years and needs no GPA.", True),
    ],
)
def test_made_up_gpa_is_caught(answer, ok):
    evidence = Evidence({}, 2026)
    evidence.add("**High School GPA:** 3.75")
    assert (not evidence.problems(answer)) == ok
    assert "3.5" not in evidence.corrected(answer)
    assert (evidence.corrected(answer) == answer) == ok


# --- Tools ---


def test_cost_adds_tuition_and_fees():
    result = make_toolbox().call("get_program_cost", {"program": "MSBA"})
    assert "$69,090" in result["tuition"]
    assert "$1,131" in result["required_fees"]
    assert result["estimated_total"] == "$74,160"


def test_flat_price_is_not_given_a_made_up_total():
    result = make_toolbox().call("get_program_cost", {"program": "Executive MBA"})
    assert result["published_program_price"] == "$145,396"
    assert "estimated_total" not in result


@pytest.mark.parametrize("code", list(INDEX.program_rows))
def test_every_program_has_a_cost_and_deadlines(code):
    toolbox = make_toolbox()
    assert "error" not in toolbox.call("get_program_cost", {"program": code})
    assert toolbox.call("check_deadlines", {"program": code})["deadlines"]


@pytest.mark.parametrize("program", ["MBA", "Law JD", "", None])
def test_unclear_program_lists_the_choices(program):
    result = make_toolbox().call("get_program_cost", {"program": program})
    assert "(MSBA)" in result["error"]


def statuses(today, applicant, program="MSBA"):
    result = make_toolbox(today).call("check_deadlines", {"program": program, "applicant": applicant})
    return [d["status"].split(" (")[0].split(" to ")[0] for d in result["deadlines"]]


def test_deadlines_depend_on_today_and_visa_need():
    assert statuses(date(2026, 12, 30), "in_us") == ["passed", "open", "open", "open"]
    assert statuses(date(2026, 12, 30), "abroad_needs_visa") == ["passed", "open", "open", "not open"]
    assert statuses(date(2027, 3, 19), "abroad_needs_visa") == ["passed", "passed", "open", "not open"]
    assert statuses(date(2027, 3, 20), "abroad_needs_visa") == ["passed", "passed", "passed", "not open"]


def test_spring_entry_only_for_programs_that_offer_it():
    def entries(program):
        result = make_toolbox().call("check_deadlines", {"program": program, "applicant": "in_us"})
        return {d["entry"] for d in result["deadlines"]}

    assert entries("MSBA") == {"Fall 2027"}
    assert entries("MSF-ONLINE") == {"Fall 2027"}
    assert entries("PMBA") == entries("MSA") == {"Fall 2027", "Spring 2027"}


def test_online_program_warns_applicants_who_need_a_visa():
    result = make_toolbox().call("check_deadlines", {"program": "MSF-ONLINE", "applicant": "abroad_needs_visa"})
    assert "not eligible" in result["warning"] and result["deadlines"] == []


def test_compare_needs_two_to_five_programs():
    toolbox = make_toolbox()
    assert "error" in toolbox.call("compare_programs", {"programs": ["MSBA"]})
    assert "error" in toolbox.call("compare_programs", {"programs": "MSBA"})
    assert len(toolbox.call("compare_programs", {"programs": ["MSBA", "MSF"]})["programs"]) == 2


def test_price_differences_are_calculated():
    def difference(*programs):
        return make_toolbox().call("compare_programs", {"programs": list(programs)})["price_differences"]

    assert "same estimated total" in difference("MSBA", "MSF")[0]
    assert "cannot be compared" in difference("MSBA", "EMBA")[0]
    assert len(difference("MSBA", "MSF", "MSA")) == 3
    assert "costs $13,818 more" in difference("MSBA", "MSMI")[0]  # $87,978 - $74,160


def test_contacts_for_a_school_or_when_none_is_named():
    toolbox = make_toolbox()
    gabelli = toolbox.call("get_contacts", {"area": "gabelli_graduate"})
    assert [c["phone"] for c in gabelli["contacts"]] == ["212-636-6200", "212-636-6104"]
    unsure = toolbox.call("get_contacts", {"area": "not_said"})
    assert len(unsure["contacts"]) == 7 and "First ask which school" in unsure["note"]
    assert "error" in toolbox.call("get_contacts", {"area": "medicine"})
    assert "admissionsgb@fordham.edu" in toolbox.evidence.text


@pytest.mark.parametrize("question", ["where can i get mental health help", "I feel really depressed", "I want to hurt myself"])
def test_mental_health_never_gets_admissions_offices(question):
    toolbox = make_toolbox()
    toolbox.question = question
    contacts = toolbox.call("get_contacts", {"area": "not_said"})["contacts"]
    assert {"718-817-3725", "212-636-6225", "988"} <= {c["phone"] for c in contacts}
    assert not any("admission" in c["office"].lower() for c in contacts)
    assert (contacts[0]["phone"] == "988") == ("hurt" in question)


def test_only_listed_tools_can_run():
    toolbox = make_toolbox()
    for name in ("embed", "_add_source", "call", "delete_everything"):
        assert "no tool" in toolbox.call(name, {})["error"]
    assert "Wrong arguments" in toolbox.call("get_program_cost", {"oops": 1})["error"]
    assert all(callable(getattr(toolbox, name)) for name in TOOL_NAMES) and len(TOOLS) == 6


# --- Loop ---


class ScriptedModel:
    """Plays one reply per request: text, or a list of (tool name, arguments) calls."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **request):
        self.requests.append({**request, "messages": list(request["messages"])})
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if request["tool_choice"] == "none":
            reply = "final"
        if isinstance(reply, str):
            return [self._chunk(content=piece) for piece in (reply[:2], reply[2:])]
        chunks = []
        for i, (name, arguments) in enumerate(reply):
            raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
            # Real replies arrive in pieces, so split the arguments.
            chunks.append(self._chunk(calls=[NS(index=i, id=f"c{i}", function=NS(name=name, arguments=raw[:3]))]))
            chunks.append(self._chunk(calls=[NS(index=i, id=None, function=NS(name=None, arguments=raw[3:]))]))
        return chunks

    @staticmethod
    def _chunk(content=None, calls=None):
        return NS(choices=[NS(delta=NS(content=content, tool_calls=calls))])


def ask(model, question="q", history=()):
    toolbox = make_toolbox()
    events = list(run_agent(model, "m", toolbox, list(history), question))
    steps = [v for k, v in events if k == "step"]
    return events[-1][1], steps, toolbox


def test_answers_directly_when_no_tool_is_needed():
    answer, steps, _ = ask(ScriptedModel("Hello!"))
    assert (answer, steps) == ("Hello!", [])


def test_uses_several_tools_then_answers_with_their_results():
    model = ScriptedModel(
        [("compare_programs", {"programs": ["MSBA", "MSF"]})],
        [("check_deadlines", {"program": "MSBA", "applicant": "in_us"}), ("search_fordham", {"query": "housing"})],
        "Done",
    )
    answer, steps, toolbox = ask(model)
    assert answer == "Done" and len(steps) == 3
    tool_messages = [m for m in model.requests[-1]["messages"] if m["role"] == "tool"]
    assert "$74,160" in tool_messages[0]["content"] and "January 15, 2027" in tool_messages[1]["content"]
    assert "u/housing" in [s["url"] for s in toolbox.sources]


def test_bad_arguments_are_reported_back_to_the_model():
    model = ScriptedModel([("get_program_cost", "{broken")], "Sorry")
    answer, steps, _ = ask(model)
    assert answer == "Sorry" and steps == []
    assert "not valid JSON" in model.requests[-1]["messages"][-1]["content"]


def test_stops_when_the_model_keeps_calling_tools():
    model = ScriptedModel([("get_program_cost", {"program": "MSBA"})])
    answer, steps, _ = ask(model)
    assert answer == "final" and len(model.requests) == MAX_STEPS + 1
    assert len(steps) == 1  # repeats reuse the first result


def test_limits_tool_calls_in_one_round():
    model = ScriptedModel([("search_fordham", {"query": f"q{i}"}) for i in range(MAX_CALLS + 5)])
    answer, steps, _ = ask(model)
    assert answer == "final" and len(steps) == MAX_CALLS
    answered = [m["tool_call_id"] for m in model.requests[-1]["messages"] if m["role"] == "tool"]
    assert len(answered) == MAX_CALLS + 5  # the API rejects unanswered calls


def test_question_is_sent_once_with_earlier_messages():
    model = ScriptedModel("ok")
    ask(model, "new", [{"role": "user", "content": "old"}, {"role": "assistant", "content": "reply"}])
    assert [m["content"] for m in model.requests[0]["messages"][1:]] == ["old", "reply", "new"]


# --- Links and emails ---

EVIDENCE = '{"url": "https://www.fordham.edu/housing/", "text": "Write to real@fordham.edu or [email protected] or +1 212-636-6200"}'


@pytest.mark.parametrize(
    "answer, shown",
    [
        ("See [Housing](https://www.fordham.edu/housing).", "See [Housing](https://www.fordham.edu/housing)."),
        ("See [Housing](https://www.fordham.edu/made-up).", "See Housing."),
        ("Email [the office](mailto:fake@fordham.edu).", "Email the office."),
        ("Email fake@fordham.edu or real@fordham.edu.", "Email (email not listed) or real@fordham.edu."),
        ("Go to https://www.fordham.edu/housing/.", "Go to https://www.fordham.edu/housing/."),
        ("Go to https://example.com/x now", "Go to (link not found) now"),
        ("Email: [Housing](mailto:[email protected])", "Email: Housing"),
        ("Email [[email protected]](mailto:[email protected]) now", "Email (email not listed) now"),
        ("Email [email protected] now", "Email (email not listed) now"),
        ("MSBA costs $74,160.", "MSBA costs $74,160."),
        ("Call 212-636-6200 or (212) 636-6200.", "Call 212-636-6200 or (212) 636-6200."),
        ("Call 212-555-0199 now.", "Call (phone number not listed) now."),
        ("Call +1 718-555-0199.", "Call (phone number not listed)."),
        ("By 2027-03-19, room 212, 30 credits", "By 2027-03-19, room 212, 30 credits"),
    ],
)
def test_made_up_links_and_emails_are_removed(answer, shown):
    assert remove_unsupported_links(answer, EVIDENCE) == shown


def test_agent_answer_keeps_only_links_it_looked_up():
    url = INDEX.program_rows["MSBA"]["Program_URL__c"]
    model = ScriptedModel(
        [("get_program_cost", {"program": "MSBA"})], f"[Program]({url}) and [Gabelli](https://www.fordham.edu/gabelli)"
    )
    assert ask(model)[0] == f"[Program]({url}) and Gabelli"


# --- Dollar amounts and dates ---

PROGRAMS = {code: row["Name"] for code, row in INDEX.program_rows.items()}
KNOWN = Evidence(PROGRAMS, 2026)
KNOWN.add(
    "Tuition $69,090 and $377 per term. Average pay $131K. Old price $138,5002025-26. Aid $10,000-15,000. "
    "Pay is 75K to 150K. 45,000 alumni. Apply by March 19, 2027. Opens Sept. 5. Gift of $2.5 million."
)


@pytest.mark.parametrize(
    "answer",
    [
        "It is $69,090.", "It is $69,090.00!", "It is 69,090 dollars.", "USD 377 per term", "$131,000", "$138,500",
        "$10,000 to $15,000", "$10,000–15,000", "$2,500,000", "$75,000 to $150,000", "By March 19, 2027.", "By **March 19**.",
        "By 19 March 2027", "By Mar 19th, 2027", "By 3/19/2027", "By 2027-03-19", "From September 5",
        "You may take 30 credits in Fall 2027", "In March 2027", "45,000 alumni", "Room 377, call 212-555-0100",
    ],
)
def test_looked_up_figures_are_kept(answer):
    assert KNOWN.problems(answer) == [] and KNOWN.corrected(answer) == answer


@pytest.mark.parametrize(
    "answer, wrong",
    [
        ("It is $69,091.", ["$69,091"]),
        ("About $69k", ["$69k"]),
        ("It is 500 dollars.", ["500 dollars"]),
        ("$45,000", ["$45,000"]),  # a head count is not a price
        ("$10,000-16,000", ["16,000"]),
        ("By March 20, 2027", ["March 20, 2027"]),
        ("By March 19, 2026", ["March 19, 2026"]),
        ("From September 5, 2027", ["September 5, 2027"]),  # the page gave no year
        ("By 3/20/2027 pay $1 and $1", ["3/20/2027", "$1"]),
    ],
)
def test_made_up_figures_are_found(answer, wrong):
    assert [figure for figure, _, _ in KNOWN.problems(answer)] == wrong
    assert "couldn't verify" in KNOWN.corrected(answer)


def test_only_the_guessed_year_is_removed():
    assert KNOWN.corrected("Opens September 5, 2027.").startswith("Opens September 5.")
    assert KNOWN.corrected("Due March 19, 2026.").startswith("Due (date not verified).")


COST = [("get_program_cost", {"program": "MSBA"})]


def test_made_up_figure_gets_one_retry():
    model = ScriptedModel(COST, "It is $70,000.", "It is $74,160.")
    toolbox = make_toolbox()
    events = list(run_agent(model, "m", toolbox, [], "q"))
    assert events[-1] == ("answer", "It is $74,160.")
    assert [k for k, _ in events].count("check") == 1
    assert "$70,000" in model.requests[-1]["messages"][-1]["content"]


def test_retry_can_look_the_figure_up():
    answer, steps, _ = ask(ScriptedModel("It is $74,160.", COST, "It is $74,160."))
    assert answer == "It is $74,160." and len(steps) == 1


def test_repeating_a_made_up_figure_removes_it():
    model = ScriptedModel(COST, "It is $70,000.")
    answer, _, _ = ask(model)
    assert answer.startswith("It is (amount not verified).") and "$70,000" not in answer
    assert len(model.requests) == 3


def test_figures_from_failed_lookups_do_not_count():
    answer, _, _ = ask(ScriptedModel([("get_program_cost", {"program": "Law for $5"})], "It is $5."))
    assert answer.startswith("It is (amount not verified).")


def test_figures_the_person_gave_can_be_repeated():
    model = ScriptedModel("Your budget is $50,000 and today is December 30, 2026.")
    assert ask(model, "I have $50,000")[0].startswith("Your budget is $50,000 and today is December 30, 2026.")
    assert len(model.requests) == 1


def test_figures_and_links_next_to_a_line_break_are_found():
    toolbox = make_toolbox()
    toolbox.df["content"] = ["Regular Decision\nJan. 10, 2026\nhttps://www.fordham.edu/apply\nMore"]
    text = "Apply by January 10, 2026 at https://www.fordham.edu/apply"
    model = ScriptedModel([("search_fordham", {"query": "zzz"})], text)
    assert list(run_agent(model, "m", toolbox, [], "q"))[-1] == ("answer", text)


# --- Prices matched to their program and year ---

LAW_PAGE = "# School of Law\n## 2025-2026 Academic Year\nFull-Time J.D.: $78,078 per year\n### {{page.rtmsg}} ${{x}}"
ROSE_HILL_PAGE = "# Rose Hill\n## 2025-2026 Academic Year\nFull-time: $65,920 per year"


def make_school_toolbox():
    pages = [
        ("law.md", TUITION_URL + SCHOOLS["law"][1], LAW_PAGE[:60]),
        ("law.md", TUITION_URL + SCHOOLS["law"][1], LAW_PAGE[30:]),  # saved pieces overlap
        ("rh.md", TUITION_URL + SCHOOLS["undergraduate_rose_hill"][1], ROSE_HILL_PAGE),
        ("aid.md", "https://www.fordham.edu/school-of-law/aid", "A law award of $10,000."),
    ]
    df = pd.DataFrame(pages, columns=["filename", "url", "content"])
    return Toolbox(INDEX, df, np.ones((4, 2), dtype=np.float32), None, lambda text: [1, 0], date(2026, 12, 30))


def test_school_tuition_is_the_whole_page_with_its_year():
    result = make_school_toolbox().call("get_school_tuition", {"school": "law"})
    assert result["text"] == LAW_PAGE.split("\n###")[0]
    assert result["academic_year"] == "2025-2026" and "No 2026-2027 prices" in result["note"]
    assert "error" in make_school_toolbox().call("get_school_tuition", {"school": "education"})  # not saved here
    assert "error" in make_school_toolbox().call("get_school_tuition", {"school": "medicine"})


def test_cost_search_that_names_a_school_starts_with_its_tuition_page():
    def first(query):
        return make_school_toolbox().call("search_fordham", {"query": query})["passages"][0]

    assert "$78,078" in first("Fordham Law School JD tuition 2026-27")["text"]
    assert "$65,920" in first("undergraduate tuition")["text"]
    assert first("MSBA tuition")["age"] == "current 2026-27"
    assert first("law school faculty")["age"] != "official tuition page"


def check(answer, *calls, toolbox=None):
    toolbox = toolbox or make_school_toolbox()
    for name, arguments in calls:
        assert "error" not in toolbox.call(name, arguments)
    return [(figure, kind) for figure, kind, _ in toolbox.evidence.problems(answer)]


LAW, ROSE_HILL = [("get_school_tuition", {"school": s}) for s in ("law", "undergraduate_rose_hill")]
MSF, MSF_ONLINE = [("get_program_cost", {"program": p}) for p in ("MSF", "MSF-ONLINE")]


@pytest.mark.parametrize(
    "answer, calls",
    [
        ("JD tuition is $78,078 for 2025-26.", [LAW, ROSE_HILL]),
        ("For 2025–2026:\n- **Law School**: $78,078\n- **Undergraduate**: $65,920", [LAW, ROSE_HILL]),
        ("The JD costs $78,078.\nThis is the 2025-2026 price; I have no 2026-27 price.", [LAW]),
        ("The MS in Finance is $74,160.", [MSF]),  # this year's price needs no year
        ("The Online MS in Finance is $74,537 for 2026-27.", [MSF, MSF_ONLINE]),
        ("On-campus MSF: $74,160. Online MSF: $74,537.", [MSF, MSF_ONLINE]),
        ("| | MSF | Online |\n|---|---|---|\n| Total | $74,160 | $74,537 |", [MSF, MSF_ONLINE]),
        ("Law students can get $10,000.", [("search_fordham", {"query": "aid"})]),
        ("It costs $74,160.", [MSF]),  # names nothing, so there is nothing to contradict
    ],
)
def test_prices_for_the_right_program_and_year_are_kept(answer, calls):
    assert check(answer, *calls) == []


@pytest.mark.parametrize(
    "answer, calls, problem",
    [
        ("JD tuition is $65,920 for 2025-26.", [LAW, ROSE_HILL], ("$65,920", "subject")),
        ("JD tuition for 2026-27 is $78,078.", [LAW], ("$78,078", "year")),
        ("JD tuition is $78,078.", [LAW], ("$78,078", "year")),  # must say it is last year's
        ("For the Online Master of Science in Finance (MSF):\n\n### Costs\n- Total: $74,160", [MSF], ("$74,160", "subject")),
        ("The MSBA costs $145,396.", [("get_program_cost", {"program": "EMBA"})], ("$145,396", "subject")),
        ("The 2027-28 MSF price is $74,160.", [MSF], ("$74,160", "year")),
    ],
)
def test_prices_for_the_wrong_program_or_year_are_found(answer, calls, problem):
    assert check(answer, *calls) == [problem]


def test_wrong_program_price_is_removed_and_wrong_year_gets_a_note():
    toolbox = make_school_toolbox()
    toolbox.call(*LAW)
    toolbox.call(*ROSE_HILL)
    assert "$65,920" not in toolbox.evidence.corrected("JD tuition is $65,920 for 2025-26.")
    assert "Note on $78,078: it is a 2025-2026 price." in toolbox.evidence.corrected("The JD is $78,078 for 2026-27.")


def test_earlier_answer_does_not_support_another_program():
    toolbox = make_school_toolbox()
    toolbox.evidence.add_answer("Undergraduate tuition is $65,920 for 2025-26.")
    assert check("Undergraduate tuition was $65,920 in 2025-26.", toolbox=toolbox) == []
    assert check("The JD is $65,920 in 2025-26.", toolbox=toolbox) == [("$65,920", "subject")]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("the online MSF", [{"gabelli", "MSF-ONLINE"}]),
        ("Master of Science in Quantitative Finance", [{"gabelli", "MSQF"}]),
        ("full time MBA", [{"gabelli", "FTMBA"}]),
        ("our finance office", []),
        ("You need an undergraduate degree", []),
        ("J.D. or undergraduate", [{"law"}, {"undergraduate"}]),
    ],
)
def test_names_in_text(text, expected):
    assert named_subjects(text, PROGRAMS) == {frozenset(e) for e in expected}


def test_page_and_year_labels():
    base = "https://www.fordham.edu/"
    assert page_subject(TUITION_URL + SCHOOLS["religion"][1] + "/") == {"education", "religion"}
    assert page_subject(TUITION_URL + SCHOOLS["education"][1]) == {"education"}
    assert page_subject(base + "school-of-law/admissions") == {"law"} and page_subject(base + "about") is None
    assert academic_years("2026-27, 2025–2026, 2020-30, 2026-12-30") == {2026, 2025}
