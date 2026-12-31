"""Which saved page answers a common question, and which pages to leave out of a search.

Search alone ranks some right answers below pages written for other people: a loan page for "what GPA do I need", or
an English program's fees for "how much are meal plans".
"""
import re

_SITE = "https://www.fordham.edu/"

_GRADUATE = re.compile(r"\bgrad(uate)?s?\b|\bmaster|\bM\.?S\b|\bMBA\b|\bph\.?d|\bdoctora", re.IGNORECASE)
_UNDERGRADUATE = re.compile(r"\bundergrad|\bfreshm[ae]n\b|\bfirst[- ]year\b|\bhigh school\b", re.IGNORECASE)

MENTAL_HEALTH = re.compile(
    r"mental health|suicid|self[- ]harm|(hurt|harm|kill)(ing)? myself|end my life|want to die|be alive|want to live|\btherap(y|ist)|"
    r"\bdepress(ed|ion)|\banxi(ety|ous)|panic attack|psychological services|counseling (center|services|office)",
    re.IGNORECASE,
)
# Someone who may be in danger now, who should see the emergency numbers first.
URGENT = re.compile(
    r"suicid|self[- ]harm|(hurt|harm|kill|cut)(ing)? myself|end my life|(want|going|wish i could) to die|be alive|"
    r"want to live|not safe|unsafe|overdos",
    re.IGNORECASE,
)
_DEGREE = re.compile(r"\bdegree|\bprogram|\bmaster|\bM\.?S|\bcourse|\bmajor|\bph\.?d|\btuition|\bbecome\b", re.IGNORECASE)


def for_graduates(text):
    return bool(_GRADUATE.search(text)) and not _UNDERGRADUATE.search(text)


def _admission_profile(query):
    return re.search(r"\bGPA\b|grade point|acceptance rate|class profile|SAT score|ACT score", query, re.IGNORECASE) and not (
        for_graduates(query)
        or re.search(r"transfer|scholarship|\blaw\b|\bJD\b|maintain|probation|standing|honors|loan|current", query, re.IGNORECASE)
    )


def _housing(query):
    return re.search(r"\bhousing\b|\bdorms?\b|residence hall|\bapartments?\b|on[- ]campus living|liv(e|ing) (costs? )?on[- ]campus|campus living", query, re.IGNORECASE) and (
        for_graduates(query) or re.search(r"cost|price|rates?\b|\brent|how much|expensive", query, re.IGNORECASE)
    )


# (when to use the page, its address, where the useful part starts, what to tell the model)
TOPIC_PAGES = [
    (
        _admission_profile,
        _SITE + "undergraduate-admission/why-fordham/admission-facts",
        "Academic Profile",
        "These are averages of admitted and enrolled students, not requirements. The page gives no minimum GPA, so say that.",
    ),
    (
        _housing,
        _SITE + "student-life/living-on-campus/housing-rates",
        "",
        "These are Fordham's room rates. Rates differ by hall, so give the range and say whether a meal plan is included. "
        "Say that some rates may be missing here, and link the page.",
    ),
    (
        lambda query: re.search(r"\bmeals?\b|\bdining\b|cafeteria", query, re.IGNORECASE),
        _SITE + "student-life/living-on-campus/meal-plans",
        "",
        "This page has no meal plan prices: say so and link its campusdish.com pages, where they are listed. Not everyone "
        "must have a plan. Required: Rose Hill residents, except in Walsh, Campbell, Salice and Conley Halls and off-campus "
        "housing; and first-year students in McKeon Hall at Lincoln Center. Optional for everyone else.",
    ),
    (
        lambda query: MENTAL_HEALTH.search(query) and not _DEGREE.search(query),
        _SITE + "student-life/safety-health-and-wellness/counseling-and-psychological-services/how-to-make-an-appointment",
        "",
        "",
    ),
]


# One Lincoln Center rate lost its room type when the page was saved, so it cannot be quoted.
_RATE_WITHOUT_ROOM = re.compile(r"\s*Housing\s+\$[\d,.]+ per semester\s*\$[\d,.]+ for the academic year")


def room_rates(page):
    return _RATE_WITHOUT_ROOM.sub("", page)


def graduate_sections(page):
    """Only the parts of the housing rates page that are headed as graduate housing."""
    parts = re.findall(r"^(?:\*\*|## )[^\n]*Graduate[^\n]*\n.*?(?=^\*\*|^## |^For those|\Z)", page, re.MULTILINE | re.DOTALL)
    years = re.findall(r"^## 20\d\d-20\d\d", page, re.MULTILINE)[:1]
    return "\n".join(years + [p.strip() for p in parts]) if parts else page


def leave_out(url, query):
    """True for a page that was replaced by newer data, or is for people the question is not about."""
    path = str(url).split(".edu/")[-1].strip("/")
    if "/academic-resources/esl/" in f"/{path}/":  # its fees are not the ones other students pay
        return not re.search(r"\bvia\b|\besl\b|\benglish\b", query, re.IGNORECASE)
    if re.search(r"-loan-", path):
        return not re.search(r"loan|borrow|debt|financ|\baid\b", query, re.IGNORECASE)
    if path.endswith(("/international-student-scholarships", "/deferred-action-for-childhood-arrivals-daca-student-scholarships")):
        return for_graduates(query)  # both list undergraduate awards only
    return False


# Older website copies of pages that the current admissions document replaces, such as a $140 application fee.
REPLACED = (
    "graduate-programs/graduate-admissions/graduate-admissions-requirements",
    "graduate-programs/graduate-admissions/graduate-admissions-deadlines-",
)
APPLYING = re.compile(
    r"\bappl(y|ying|ication)|\brequire|\bdocuments?\b|\bfee\b.*\bwaive|\brecommendation|\bessays?\b|\bGMAT\b|\bGRE\b|"
    r"\binterview|\btranscripts?\b",
    re.IGNORECASE,
)
