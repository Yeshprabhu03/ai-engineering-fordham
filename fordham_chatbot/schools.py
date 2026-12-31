"""Which school or program a page, a question or a line of an answer is about.

A subject is a set of labels, such as {"undergraduate", "rose_hill"} or {"gabelli", "MSBA"}. Two subjects agree
when one contains the other: "undergraduate" agrees with Rose Hill, but MSBA does not agree with MSF.
"""
import re

TUITION_URL = "https://www.fordham.edu/student-financial-services/tuition-and-payments/"

# key -> (name, official tuition page, subject)
SCHOOLS = {
    "undergraduate_rose_hill": (
        "Fordham College at Rose Hill (undergraduate)",
        "undergraduate-tuition/fordham-college-at-rose-hill",
        frozenset({"undergraduate", "rose_hill"}),
    ),
    "undergraduate_lincoln_center": (
        "Fordham College at Lincoln Center (undergraduate)",
        "undergraduate-tuition/fordham-college-at-lincoln-center",
        frozenset({"undergraduate", "lincoln_center"}),
    ),
    "undergraduate_gabelli": (
        "Gabelli School of Business (undergraduate)",
        "undergraduate-tuition/gabelli-school-of-business",
        frozenset({"undergraduate", "gabelli"}),
    ),
    "undergraduate_professional_studies": (
        "School of Professional and Continuing Studies (undergraduate)",
        "undergraduate-tuition/school-of-professional-and-continuing-studies",
        frozenset({"undergraduate", "professional_studies"}),
    ),
    "graduate_professional_studies": (
        "School of Professional and Continuing Studies (graduate)",
        "graduate-tuition/school-of-professional--continuing-studies-graduate-division",
        frozenset({"graduate", "professional_studies"}),
    ),
    "law": ("School of Law", "graduate-tuition/school-of-law", frozenset({"law"})),
    "arts_and_sciences": (
        "Graduate School of Arts and Sciences",
        "graduate-tuition/graduate-school-of-arts-and-sciences",
        frozenset({"arts_and_sciences"}),
    ),
    "education": (
        "Graduate School of Education",
        "graduate-tuition/graduate-school-of-education",
        frozenset({"education"}),
    ),
    "religion": (
        "Graduate School of Education, religion programs",
        "graduate-tuition/graduate-school-of-education-religion-programs",
        frozenset({"education", "religion"}),
    ),
    "social_service": (
        "Graduate School of Social Service",
        "graduate-tuition/graduate-school-of-social-service",
        frozenset({"social_service"}),
    ),
}

# The start of a page's address -> its subject, most specific first.
_PATHS = [(TUITION_URL.split(".edu/")[1] + path, subject) for _, path, subject in SCHOOLS.values()] + [
    ("gabelli-school-of-business/academic-programs-and-admissions/undergraduate", frozenset({"undergraduate", "gabelli"})),
    ("undergraduate-admission", frozenset({"undergraduate"})),
    ("school-of-law", frozenset({"law"})),
    ("graduate-school-of-arts-and-sciences", frozenset({"arts_and_sciences"})),
    ("graduate-school-of-education", frozenset({"education"})),
    ("graduate-school-of-social-service", frozenset({"social_service"})),
    ("school-of-professional-and-continuing-studies", frozenset({"professional_studies"})),
]
_PATHS.sort(key=lambda item: -len(item[0]))

_NAMES = [
    (r"\bundergraduates?\b(?! (?:degree|gpa|transcript|record|major|study|studies))", {"undergraduate"}),
    (r"\bfordham college at rose hill\b|\bFCRH\b", {"undergraduate", "rose_hill"}),
    (r"\bfordham college at lincoln center\b|\bFCLC\b", {"undergraduate", "lincoln_center"}),
    (r"\bfordham law\b|\blaw school\b|\bschool of law\b|\bJ\.?D\b|\bLL\.?M\b|\bjuris doctor\b", {"law"}),
    (r"\bGSAS\b|\bgraduate school of arts (?:and|&) sciences\b", {"arts_and_sciences"}),
    (r"\bGSE\b|\bschool of education\b", {"education"}),
    (r"\bGSS\b|\bMSW\b|\bschool of social (?:service|work)\b|\bmaster of social work\b", {"social_service"}),
    (r"\bPCS\b|\bschool of professional (?:and|&) continuing studies\b", {"professional_studies"}),
    (r"\bgabelli\b|\bMBA\b", {"gabelli"}),
]
_NAMES = [(re.compile(pattern, re.IGNORECASE), frozenset(subject)) for pattern, subject in _NAMES]


def agree(a, b):
    return a <= b or b <= a


def page_subject(url):
    """The subject of a page, or None when its address does not name a school."""
    path = str(url).split(".edu/")[-1].strip("/")
    return next((subject for start, subject in _PATHS if path == start or path.startswith(start + "/")), None)


def program_subject(code):
    return frozenset({"gabelli", code})


def named_subjects(text, program_names):
    """Every school or program that a piece of text names. program_names: code -> name, e.g. "MSF" -> "MS in Finance"."""
    found = {subject for pattern, subject in _NAMES if pattern.search(text)}
    online = re.search(r"\bonline\b", text, re.IGNORECASE)
    # Text that covers both versions, such as the heading row of a table.
    campus = re.search(r"\b(?:on-campus|in-person|full-time)\b|\|", text, re.IGNORECASE)
    for code, name in program_names.items():
        if code.endswith("-ONLINE"):
            continue  # found through the on-campus program of the same name
        field = re.sub(r"^(?:Online )?MS in ", "", name)
        if field != name:
            degree = r"\b(?:M\.?S\.?|Master(?:['’]?s)?(?: of Science)?)(?: \(MS\))?(?: degree)?(?: program)? in "
            named = re.search(degree + re.escape(field) + r"\b", text, re.IGNORECASE)
        else:
            named = re.search(r"\b" + re.escape(name).replace(r"\-", "[- ]") + r"\b", text, re.IGNORECASE)
        if not named and not re.search(rf"\b{code}\b", text):
            continue
        has_online = f"{code}-ONLINE" in program_names
        if not (has_online and online) or campus:
            found.add(program_subject(code))
        if has_online and online:
            found.add(program_subject(f"{code}-ONLINE"))
    return {s for s in found if not any(s < other for other in found)}


def academic_years(text):
    """Academic years written in the text, by their first year: "2026-27" -> {2026}."""
    pairs = re.findall(r"\b(20\d\d)\s?[-–—/]\s?(?:20)?(\d\d)\b", text)
    return {int(first) for first, second in pairs if (int(first) + 1) % 100 == int(second)}


def year_name(first):
    return f"{first}-{first + 1}"
