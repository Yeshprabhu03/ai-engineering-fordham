"""Check the dollar amounts, dates and GPAs in an answer against what the lookups returned.

An amount must appear in a lookup result, and that result must be about the program and academic year that the answer
gives it for.
"""
import re

from schools import academic_years, agree, named_subjects, year_name

_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = r"(?:\s?(k|m|thousand|million|billion)\b)?"
_AMOUNT = re.compile(
    rf"(?:\$|\bUSD)\s?({_NUMBER}){_SCALE}"
    rf"|(?<![\d,.$])({_NUMBER}){_SCALE}\s(?:US )?(?:dollars|USD)\b"
    rf"|(?<=\d[-–])(\d{{1,3}}(?:,\d{{3}})+)"  # the end of a range such as $10,000-15,000
    r"|(?<![\w,.$])(\d+(?:\.\d+)?)(k)\b",  # salaries are sometimes written as 75K
    re.IGNORECASE,
)
_SCALES = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "billion": 1e9}

_MONTHS = (
    r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_DATE = re.compile(
    rf"\b{_MONTHS}\s(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)(?:,?\s(\d{{4}})\b)?"  # March 19, 2027
    rf"|\b(\d{{1,2}})(?:st|nd|rd|th)?\s(?:of\s)?{_MONTHS}(?![a-z])(?:,?\s(\d{{4}})\b)?"  # 19 March 2027
    r"|\b(\d{4})-(\d{2})-(\d{2})\b"  # 2027-03-19
    r"|\b(\d{1,2})/(\d{1,2})/(\d{4})\b",  # 3/19/2027
    re.IGNORECASE,
)
_MONTH_NUMBER = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


# A grade average: "a 3.5 GPA" or "GPA of at least 3.5". The scale, as in "on a 4.0 scale", is not one.
_GPA = re.compile(
    r"(?<![\d.$])(\d\.\d{1,2})\+?(?=\W{1,4}(?:(?:high school|cumulative|undergraduate|graduate|minimum|average|overall|"
    r"weighted|unweighted|or higher|or better)\W+){0,2}GPA)"
    r"|(?<=GPA)([^\n\d$]{0,45})(\d\.\d{1,2})(?![\d%])(?!\W*(?:point\W*)?scale)",
    re.IGNORECASE,
)


def _amount(match):
    number, scale = next((n, s) for n, s in ((match[1], match[2]), (match[3], match[4]), (match[5], None), (match[6], match[7])) if n)
    return round(float(number.replace(",", "")) * _SCALES.get((scale or "").lower(), 1), 2)


def _date(match):
    """(month, day, year), with None for a year that is not written."""
    if match[1]:
        month, day, year = _MONTH_NUMBER[match[1][:3].lower()], match[2], match[3]
    elif match[5]:
        month, day, year = _MONTH_NUMBER[match[5][:3].lower()], match[4], match[6]
    elif match[7]:
        year, month, day = match[7], match[8], match[9]
    else:
        month, day, year = match[10], match[11], match[12]
    return int(month), int(day), int(year) if year else None


class Evidence:
    """What an answer may quote: text from lookups and the chat, with the subject and year it belongs to."""

    def __init__(self, program_names, current_year):
        self.program_names = program_names  # code -> name
        self.current_year = current_year  # first year of the current academic year
        self.records = []  # (amounts, subjects, years); no subjects or years means they are not known
        self.said = set()  # amounts the person gave, which may be repeated freely
        self.dates, self.undated = set(), set()
        self.text = ""

    def add(self, text, subjects=(), years=()):
        self._add_text(text)
        self.records.append(({_amount(m) for m in _AMOUNT.finditer(text)}, set(subjects), set(years)))

    def add_question(self, text):
        self._add_text(text)
        self.said |= {_amount(m) for m in _AMOUNT.finditer(text)}

    def add_answer(self, text):
        """An earlier answer in this chat counts only for what it was about."""
        self.add(text, named_subjects(text, self.program_names), academic_years(text))

    def _add_text(self, text):
        self.text += "\n" + text
        dates = {_date(m) for m in _DATE.finditer(text)}
        self.undated |= {d for d in dates if d[2] is None}
        # A date with a year also supports the same date written without one, but not the reverse.
        self.dates |= dates | {(month, day, None) for month, day, _ in dates}

    def _amount_problem(self, match, answer):
        """None, or (kind, reason) for an amount that is made up, about something else, or from another year."""
        amount = _amount(match)
        if amount in self.said:
            return None
        records = [(subjects, years) for amounts, subjects, years in self.records if amount in amounts]
        if not records:
            return "unknown", "not in any lookup result"

        # What the amount is about: the nearest line, going up, that names a school or program.
        line_start = answer.rfind("\n", 0, match.start()) + 1
        line = answer[line_start:].split("\n", 1)[0]
        about = next(
            (named for text in [line, *reversed(answer[:line_start].split("\n"))]
             if (named := named_subjects(text, self.program_names))),
            set(),
        )
        if about:
            records = [r for r in records if not r[0] or any(agree(a, b) for a in r[0] for b in about)]
            if not records:
                return "subject", "that amount belongs to a different school or program"

        stated = academic_years(answer)
        if any(
            years & stated if years and stated else self.current_year in years if years else not academic_years(line)
            for _, years in records
        ):
            return None
        years = sorted(set().union(*(years for _, years in records)))
        if not years:
            return "year", "its source does not say which academic year it is for"
        return "year", f"it is a {' and '.join(map(year_name, years))} price, so say so"

    def _has_number(self, number):
        return float(number) in {float(n) for n in re.findall(r"(?<![\d.])\d\.\d{1,2}(?!\d)", self.text)}

    def problems(self, answer):
        """[(figure as written, kind, reason)] in order, without repeats."""
        found = []
        for m in _AMOUNT.finditer(answer):
            if problem := self._amount_problem(m, answer):
                found.append((m.start(), (m[0], *problem)))
        for m in _DATE.finditer(answer):
            if _date(m) not in self.dates:
                found.append((m.start(), (m[0], "unknown", "not in any lookup result")))
        for m in _GPA.finditer(answer):
            if not self._has_number(m[1] or m[3]):
                found.append((m.start(), (f"GPA of {m[1] or m[3]}", "unknown", "not in any lookup result")))
        return list(dict.fromkeys(problem for _, problem in sorted(found)))

    def corrected(self, answer):
        """The answer with unsupported figures removed, and a note on prices from another year."""
        def check_amount(match):
            problem = self._amount_problem(match, answer)
            return "(amount not verified)" if problem and problem[0] != "year" else match[0]

        wrong_year = [(figure, reason) for figure, kind, reason in self.problems(answer) if kind == "year"]
        checked = _DATE.sub(self._check_date, _AMOUNT.sub(check_amount, answer))
        checked = _GPA.sub(
            lambda m: m[0] if self._has_number(m[1] or m[3]) else (m[2] or "") + "(GPA not verified)", checked
        )
        if checked != answer:
            checked += "\n\nI removed a figure I couldn't verify. Please confirm it with Fordham."
        for figure, reason in wrong_year:
            checked += f"\n\nNote on {figure}: {reason.removesuffix(', so say so')}."
        return checked

    def _check_date(self, match):
        month, day, year = _date(match)
        if (month, day, year) in self.dates:
            return match[0]
        written_out = match[1] or match[5]
        if written_out and (month, day, None) in self.undated:
            return re.sub(r",?\s\d{4}$", "", match[0])  # only the year was a guess
        return "(date not verified)"
