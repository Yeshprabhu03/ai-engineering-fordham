"""Read-only tools the chatbot's model can choose from. Prices and dates are worked out here, not by the model."""
import re
from datetime import datetime
from itertools import combinations

import numpy as np

from contacts import CONTACTS, SCHOOL_AREAS
from figures import Evidence
from rag_search import COST_WORDS, search_corpus, tokenize
from schools import (
    SCHOOLS, TUITION_URL, academic_years, agree, named_subjects, page_subject, program_subject, year_name,
)
from topics import APPLYING, MENTAL_HEALTH, REPLACED, TOPIC_PAGES, URGENT, for_graduates, graduate_sections, leave_out, room_rates

DATE = r"([A-Z][a-z]+ \d{1,2}, \d{4})"
APPLICANTS = ("abroad_needs_visa", "in_us", "unknown")


def _parse_date(text):
    return datetime.strptime(text, "%B %d, %Y").date()


def _money(value):
    return f"${value:,.0f}"


def _dollars(text):
    return float(text.strip("$").replace(",", ""))


def _flat(value):
    """All the text in a tool result, one piece per line."""
    if isinstance(value, dict):
        value = list(value.values())
    return "\n".join(map(_flat, value)) if isinstance(value, list) else str(value)


def _join_chunks(chunks):
    """Put a page back together from saved pieces that overlap."""
    page = ""
    for chunk in chunks:
        overlap = next((n for n in range(min(len(page), len(chunk), 400), 19, -1) if page.endswith(chunk[:n])), 0)
        page += chunk[overlap:] if overlap else "\n" + chunk
    return page.strip()


class ToolError(ValueError):
    """A problem the model can fix, such as an unknown program name."""


class Toolbox:
    def __init__(self, current_index, df, embeddings, bm25, embed, today):
        self.index = current_index
        self.df, self.embeddings, self.bm25 = df, embeddings, bm25
        self.embed = embed  # question text -> vector
        self.today = today
        self.year = today.year if today.month >= 7 else today.year - 1  # first year of the academic year
        self.evidence = Evidence({code: row["Name"] for code, row in current_index.program_rows.items()}, self.year)
        self.question = ""  # what the student typed
        self.sources = []  # what the answer was based on, for "View Sources"

    # --- Shared helpers ---

    def _add_source(self, kind, title, url, excerpt):
        source = {"kind": kind, "title": title, "url": url, "excerpt": excerpt[:200]}
        if source not in self.sources:
            self.sources.append(source)

    def _document(self, name_part):
        for doc in self.index.documents:
            if name_part in doc["filename"]:
                return doc
        raise ToolError("That information is not in the current admissions data.")

    def _program(self, text):
        """Exactly one program, or an error that lists the choices."""
        found = self.index.named_programs(str(text))
        if len(found) != 1:
            names = "; ".join(f"{r['Name']} ({code})" for code, r in self.index.program_rows.items())
            reason = "matches more than one program" if found else "is not a program with price and deadline data"
            raise ToolError(f"'{text}' {reason}. Available: {names}. For anything else, use search_fordham.")
        chunk = found[0]
        self._add_source("Current", chunk["filename"], chunk["source_url"], chunk["content"])
        return self.index.program_rows[chunk["program_code"]]

    def _cost(self, row):
        result = {"program": row["Name"], "academic_year": "2026-2027", "program_page": row["Program_URL__c"]}
        enrichment = float(row["Enrichment_Fee__c"] or 0)
        if row["Program_Total_Tuition__c"]:
            result["published_program_price"] = _money(float(row["Program_Total_Tuition__c"]))
            if enrichment:
                result["one_time_enrichment_fee"] = _money(enrichment)
            result["note"] = "Flat price. The source does not say which fees it includes; confirm with admissions."
            return result

        doc = self._document("graduate-tuition_gabelli-school-of-business")
        match = re.search(r"Total required fees: \$([\d,]+) per term", doc["content"])
        if not match:
            raise ToolError("The per-term fee is missing from the current tuition data.")
        self._add_source("Current", doc["filename"], doc["source_url"], doc["content"])
        rate, credits, terms = (
            float(row[k]) for k in ("Rate_Per_Credit__c", "Credits__c", "Typical_Terms__c")
        )
        per_term = float(match.group(1).replace(",", ""))
        tuition = rate * credits
        return {
            **result,
            "tuition_page": doc["source_url"],
            "tuition": f"{_money(rate)} per credit x {credits:g} credits = {_money(tuition)}",
            "one_time_enrichment_fee": _money(enrichment),
            "required_fees": f"{_money(per_term)} per term x {terms:g} terms = {_money(per_term * terms)}",
            "estimated_total": _money(tuition + enrichment + per_term * terms),
            "note": f"Estimate assuming {terms:g} terms. Excludes living costs, books and health insurance.",
        }

    def _found(self, result, subjects=(), years=()):
        """Record a result as something the answer may quote."""
        self.evidence.add(_flat(result), subjects, years)
        return result

    def _program_cost(self, row):
        code = row["Program_Code__c"]
        result = self._cost(row)
        rows = self.index.program_rows
        sibling = code.removesuffix("-ONLINE") if code.endswith("-ONLINE") else f"{code}-ONLINE"
        if sibling in rows:
            result["not_to_be_confused_with"] = f"{rows[sibling]['Name']} ({sibling}), which has its own price."
        return self._found(result, [program_subject(code)], academic_years(result["academic_year"]))

    def _saved_page(self, url):
        """A whole website page, or "" if it was not saved."""
        rows = self.df[self.df["url"].str.rstrip("/") == url]
        return _join_chunks(rows.loc[rows["filename"] == rows["filename"].iloc[0], "content"]) if len(rows) else ""

    def _school_page(self, key):
        """A school's official tuition page as (text, address), or None if it was not saved."""
        url = TUITION_URL + SCHOOLS[key][1]
        page = self._saved_page(url)
        if not page:
            return None
        # Drop the page's empty calculator and contact details.
        return re.split(r"### \{\{|\*\*Financial Aid\*\*\[", page)[0].strip(), url

    def _years_on(self, row):
        """Academic years a saved passage is about: its own, or else those on the rest of its page."""
        return academic_years(row["content"]) or academic_years(
            "\n".join(self.df.loc[self.df["url"] == row["url"], "content"])
        )

    def _topic_passages(self, query, named):
        """Whole pages that are known to answer this kind of question."""
        passages = []
        for matches, url, start, note in TOPIC_PAGES:
            page = self._saved_page(url) if matches(query) else ""
            if not page:
                continue
            page = page[max(page.find(start), 0):]
            if url.endswith("/housing-rates"):
                page = graduate_sections(page) if for_graduates(query) else room_rates(page)
            years = academic_years(page)
            self._add_source("Website", url.rsplit("/", 1)[-1].replace("-", " ").capitalize(), url, page)
            passages.append(self._found({
                "age": "best page for this question", "url": url, **({"note": note} if note else {}),
                "academic_years": ", ".join(map(year_name, sorted(years))) or "not stated", "text": page,
            }, [], years))
        # The whole admissions document, because its rules differ between MS and MBA and between rounds.
        business = any("gabelli" in s and "undergraduate" not in s for s in named)
        if business and APPLYING.search(query):
            doc = self._document("admissions-deadlines-and-requirements")
            self._add_source("Current", doc["filename"], doc["source_url"], doc["content"])
            passages.append(self._found({
                "age": "best page for this question", "url": doc["source_url"],
                "note": "Say when the fee is waived only as the fee line says. List every essay that applies.",
                "text": self._admissions_today(doc["content"], query),
            }, [frozenset({"gabelli"})], {self.year}))
        return passages

    def _admissions_today(self, content, query):
        """The admissions document as it stands today: closed rounds marked, and only the rules for the programs named."""
        rows = [self.index.program_rows[c["program_code"]] for c in self.index.named_programs(query)]
        waivers = []
        for heading, lines in self._deadline_sections(content):
            for line in lines:
                entry = self._deadline(heading, line, False)
                passed = entry["status"] == "passed"
                if passed:
                    content = content.replace(line, f"- {entry['details'].split(':')[0]}: CLOSED on {entry['apply_by']}", 1)
                if "fee waived" in line:
                    on_campus = "(on-campus)" in heading
                    if not rows or any((r["Deadline_Track__c"] == "On-campus MS") == on_campus for r in rows):
                        group = heading.split(" - ", 1)[-1]
                        waivers.append(
                            f"NOT waived any more for {group}, because Round 1 closed on {entry['apply_by']}"
                            if passed else f"waived for {group} if they apply by {entry['apply_by']}"
                        )
        content = content.replace("(waived for Round 1 applicants)", f"({'; '.join(waivers)})")
        content = re.sub(r"These are the current deadlines\..*\n", "", content)
        if rows and not any("MBA" in r["Name"] for r in rows):
            content = re.sub(r"one professional letter is REQUIRED for MBA programs; ", "", content)
            content = re.sub(r" MBA applicants also answer [^.]*\.", "", content)
        return content

    # --- Tools ---

    def search_fordham(self, query):
        if not str(query).strip():
            raise ToolError("query is empty.")
        named = named_subjects(query, self.evidence.program_names)
        passages = self._topic_passages(query, named)
        shown = {p["url"].rstrip("/") for p in passages}
        # With the real room rates at hand, leave out other pages' rough food and housing estimates.
        estimates = "cost of attendance" if any(url.endswith("/housing-rates") for url in shown) else None
        # Search ranks a school's official tuition page poorly, so a cost question that names a school starts with it.
        if COST_WORDS.intersection(tokenize(query)):
            schools = [k for k, (_, _, s) in SCHOOLS.items() if any(agree(s, n) for n in named if n != {"gabelli"})]
            if schools and self._school_page(schools[0]):
                passages.append({"age": "official tuition page", **self.get_school_tuition(schools[0])})
        current = [i for i in self.index.search(query, limit=12)
                   if i["source_url"].rstrip("/") not in shown and not leave_out(i["source_url"], query)
                   and not (estimates and estimates in i["content"].lower())]
        for item in current[:6]:
            self._add_source("Current", item["filename"], item["source_url"], item["content"])
            subject = program_subject(item["program_code"]) if "program_code" in item else page_subject(item["source_url"])
            years = academic_years(item["filename"].replace("_", " ")) or {2026}
            passage = {"age": "current 2026-27", "url": item["source_url"], "text": item["content"]}
            passages.append(self._found(passage, [subject] if subject else [], years))
        rows = search_corpus(query, self.embed(query), self.df, self.embeddings, self.bm25, top_k=15)
        skip = [
            url.rstrip("/") in shown or url.rstrip("/").endswith(REPLACED) or leave_out(url, query)
            or bool(estimates and estimates in text.lower()) for url, text in zip(rows["url"], rows["content"])
        ]
        for _, row in rows[~np.array(skip, dtype=bool)].head(5).iterrows():
            self._add_source("Website", row["filename"], row["url"], row["content"])
            subject, years = page_subject(row["url"]), self._years_on(row)
            passage = {"age": "older website copy", "url": row["url"], "text": row["content"]}
            self._found(passage, [subject] if subject else [], years)
            passages.append({**passage, "academic_years": ", ".join(map(year_name, sorted(years))) or "not stated"})
        return {"passages": passages}

    def get_program_cost(self, program):
        return self._program_cost(self._program(program))

    def get_school_tuition(self, school):
        if school not in SCHOOLS:
            raise ToolError(f"school must be one of {', '.join(SCHOOLS)}.")
        page = self._school_page(school)
        if not page:
            raise ToolError("That school's tuition page is not in the saved data. Try search_fordham.")
        name, _, subject = SCHOOLS[school]
        text, url = page
        years = academic_years(text)
        self._add_source("Website", f"{name} tuition", url, text)
        result = {"school": name, "academic_year": ", ".join(map(year_name, sorted(years))) or "not stated"}
        if self.year not in years:
            result["note"] = f"No {year_name(self.year)} prices are saved for this school. Say which year these are for."
        return self._found({**result, "tuition_page": url, "text": text}, [subject], years)

    def get_contacts(self, area):
        if area == "not_said" and MENTAL_HEALTH.search(self.question):
            area = "mental_health"  # never answer someone who needs help with a list of admissions offices
        if area == "not_said":
            found = [CONTACTS[school][0] for school in SCHOOL_AREAS]
        elif area in CONTACTS:
            found = CONTACTS[area]
        else:
            raise ToolError(f"area must be not_said or one of {', '.join(CONTACTS)}.")
        urgent = area == "mental_health" and URGENT.search(self.question)
        if urgent:
            found = sorted(found, key=lambda contact: contact[1] != "988")
        contacts = []
        for office, phone, page, details in found:
            self._add_source("Website", office, page, f"Phone {phone}. {details}")
            contacts.append({"office": office, "phone": phone, "page": page, **({"details": details} if details else {})})
        result = {"contacts": contacts, "note": "You cannot connect, transfer or book for the student."}
        if area == "mental_health":
            result["note"] = (
                "This student may be in danger. Begin with one kind sentence, then immediately tell them to call or text 988 "
                "now, or 911 if in immediate danger. Give Public Safety and counseling after that. Do not ask which school."
                if urgent
                else "Be kind and brief. Give both counseling numbers, then the emergency ones. Do not ask which school."
            )
        if area == "not_said":
            result["note"] += (
                " First ask which school, and whether they are a future or current student. Then list every office on one "
                "short line each: its name linked to its page, and its phone number. Leave out other details."
            )
        return self._found(result)

    def compare_programs(self, programs):
        if not isinstance(programs, list) or not 2 <= len(programs) <= 5:
            raise ToolError("Give a list of 2 to 5 programs.")
        yes_no = {"true": "yes", "false": "no"}
        compared = []
        rows = [self._program(p) for p in programs]
        for row in rows:
            compared.append({
                **self._program_cost(row),
                "credits": row["Credits__c"] or "not listed",
                "length": row["Length__c"],
                "format": row["Format__c"],
                "start_terms": row["Start_Terms__c"],
                "stem_designated": yes_no.get(row["STEM_Designated__c"], "not listed"),
                "f1_visa_eligible": yes_no.get(row["F1_Eligible__c"], "not listed"),
                "ideal_for": row["Ideal_For__c"],
            })
        differences = []
        for (row_a, a), (row_b, b) in combinations(zip(rows, compared), 2):
            subjects = [program_subject(r["Program_Code__c"]) for r in (row_a, row_b)]
            differences.append(self._found(self._price_difference(a, b), subjects, academic_years(a["academic_year"])))
        return {"programs": compared, "price_differences": differences}

    @staticmethod
    def _price_difference(a, b):
        for price, kind in (("estimated_total", "estimated total"), ("published_program_price", "published price")):
            if price in a and price in b:
                low, high = sorted((a, b), key=lambda p: _dollars(p[price]))
                gap = _dollars(high[price]) - _dollars(low[price])
                if not gap:
                    return f"{a['program']} and {b['program']} have the same {kind}."
                return f"{high['program']} costs {_money(gap)} more than {low['program']} ({kind})."
        return (
            f"{a['program']} and {b['program']} cannot be compared exactly: one is an estimate with fees, "
            "the other a flat price that may not include them."
        )

    def check_deadlines(self, program, applicant="unknown"):
        if applicant not in APPLICANTS:
            raise ToolError(f"applicant must be one of {', '.join(APPLICANTS)}.")
        row = self._program(program)
        doc = self._document("admissions-deadlines-and-requirements")
        self._add_source("Current", doc["filename"], doc["source_url"], doc["content"])
        abroad = applicant == "abroad_needs_visa"
        result = {
            "program": row["Name"],
            "deadlines_page": doc["source_url"],
            "today": self.today.strftime("%B %d, %Y"),
            "deadlines": [],
        }

        if abroad and row["F1_Eligible__c"] != "true":
            result["warning"] = "This program is not eligible for an F-1 student visa."
            return self._found(result)

        for heading, lines in self._deadline_sections(doc["content"]):
            if heading.startswith("FALL"):
                track = "(on-campus)" if row["Deadline_Track__c"] == "On-campus MS" else "(online)"
                if track not in heading:
                    continue
            elif row["Name"] not in heading:
                continue
            else:
                # Spring has one line for MS programs and one for MBA programs.
                kind = "- MBA" if row["Name"].endswith("MBA") else "- MS"
                lines = [line for line in lines if line.startswith(kind)]
            entry = heading.split(" ENTRY")[0].title()
            result["deadlines"] += [self._deadline(entry, line, abroad) for line in lines]

        if not result["deadlines"]:
            raise ToolError("No deadlines are listed for that program.")
        if abroad:
            result["note"] = "Applicants who need a visa from abroad must apply by the round marked as their last day."
        elif applicant == "unknown" and row["F1_Eligible__c"] == "true":
            result["note"] = (
                "Applicants outside the U.S. who need a visa cannot use the final rolling round; "
                "Round 3 is their last day."
            )
        return self._found(result)

    @staticmethod
    def _deadline_sections(content):
        sections = []
        for line in content.splitlines():
            if re.match(r"(FALL|SPRING) \d{4} ENTRY", line):
                sections.append((line, []))
            elif sections and line.startswith("- "):
                sections[-1][1].append(line)
            elif line.strip():
                if re.match(r"[A-Z]{4,}", line) and sections:
                    break  # the next part of the page is about requirements
        return sections

    def _deadline(self, entry, line, abroad):
        text = line.removeprefix("- ")
        match = re.search(rf"(?:apply by|until) {DATE}", text)
        result = {"entry": entry, "details": text}
        if match:
            days = (_parse_date(match.group(1)) - self.today).days
            result["apply_by"] = match.group(1)
            result["status"] = "passed" if days < 0 else "open"
            if days >= 0:
                result["days_left"] = days
        else:
            result["status"] = "not open to applicants who need a visa from abroad" if abroad else "open (rolling)"
        return result

    # --- What the model sees ---

    def call(self, name, arguments):
        if name not in TOOL_NAMES:
            return {"error": f"There is no tool called {name}."}
        try:
            return getattr(self, name)(**arguments)
        except ToolError as e:
            return {"error": str(e)}
        except TypeError:
            return {"error": f"Wrong arguments for {name}."}


def _tool(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_PROGRAM = {"type": "string", "description": "One Gabelli graduate program, by full name or code, e.g. MSBA."}

TOOLS = [
    _tool(
        "search_fordham",
        "Search saved Fordham web pages. Use for anything the other tools do not cover: admissions requirements, "
        "scholarships, housing, faculty, courses, campus life, undergraduate and other schools. "
        "Search again with different words if the first results do not answer the question.",
        {"query": {"type": "string", "description": "A complete, self-contained search query."}},
        ["query"],
    ),
    _tool(
        "get_program_cost",
        "Exact 2026-27 tuition, fees and total for one Gabelli graduate business program (MS or MBA). MSF and MSM have "
        "separate online versions with their own price: use MSF-ONLINE or MSM-ONLINE when the student says online.",
        {"program": _PROGRAM},
        ["program"],
    ),
    _tool(
        "get_school_tuition",
        "The official tuition and fees page of one Fordham school, with the academic year it is for. Use for everything "
        "that is not a Gabelli MS or MBA. law: JD, LLM, SJD, MSL. arts_and_sciences: other master's and PhD programs, "
        "including computer science, cybersecurity and data science. social_service: MSW. If the student only says "
        "undergraduate, use undergraduate_rose_hill and say so. Not for dorm, room or apartment prices: use search_fordham for those.",
        {"school": {"type": "string", "enum": list(SCHOOLS)}},
        ["school"],
    ),
    _tool(
        "get_contacts",
        "Phone numbers and contact pages for real people at Fordham. mental_health: stress, anxiety, crisis or feeling "
        "unsafe, for any student; not career counseling, which is career. Use whenever the student wants to speak to, call, "
        "email, meet or book an advisor, admissions, or any person or office. For advisors and admissions, use not_said unless the student has named their "
        "school or program in this chat; never assume one. gabelli_graduate: MS and MBA. arts_and_sciences: other "
        "master's and PhD programs. For an office not listed here, use search_fordham.",
        {"area": {"type": "string", "enum": ["not_said", *CONTACTS]}},
        ["area"],
    ),
    _tool(
        "compare_programs",
        "Compare 2 to 5 Gabelli graduate business programs on cost, price difference, length, format, STEM status and F-1 visa "
        "eligibility. Costs are included, so get_program_cost is not needed as well.",
        {"programs": {"type": "array", "items": _PROGRAM}},
        ["programs"],
    ),
    _tool(
        "check_deadlines",
        "Application deadlines for one Gabelli graduate business program, and which are still open today.",
        {
            "program": _PROGRAM,
            "applicant": {
                "type": "string",
                "enum": list(APPLICANTS),
                "description": "abroad_needs_visa only if the student is outside the U.S. and needs a visa; "
                "in_us if they are in the U.S.; unknown if they have not said where they are.",
            },
        },
        ["program", "applicant"],
    ),
]
TOOL_NAMES = {t["function"]["name"] for t in TOOLS}
