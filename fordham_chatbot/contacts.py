"""Offices a student can call or write to. Every number was copied from the Fordham page beside it, and
test_rag_search.py checks that it is still on that page in the saved data."""

_SITE = "https://www.fordham.edu/"
_GABELLI = _SITE + "gabelli-school-of-business/"
_WELLNESS = _SITE + "student-life/safety-health-and-wellness/counseling-and-psychological-services/"

# area -> [(office, phone, page, extra details)]
CONTACTS = {
    "gabelli_graduate": [
        (
            "Gabelli graduate admissions (future MS and MBA students)",
            "212-636-6200",
            _GABELLI + "academic-programs-and-admissions/graduate-programs/graduate-admissions/graduate-admissions-deadlines-/",
            "Email admissionsgb@fordham.edu. Offers free 25-minute one-on-one Zoom admissions counseling sessions.",
        ),
        (
            "Gabelli graduate academic advising (current MS and MBA students)",
            "212-636-6104",
            _GABELLI + "student-and-career-resources/graduate-student-success-center/graduate-academic-advising",
            "",
        ),
    ],
    "undergraduate": [
        (
            "Undergraduate admission (future students)",
            "718-817-4000",
            _SITE + "undergraduate-admission/admitted-students/spring-admitted-students",
            "",
        ),
        (
            "Gabelli undergraduate academic advising (current students)",
            "718-817-4100",
            _GABELLI + "student-and-career-resources/undergraduate-student-resources/academic-advising/transfer-student-advising",
            "",
        ),
        ("Fordham College at Rose Hill (current students)", "718-817-4700", _SITE + "commencement/contact", ""),
    ],
    "law": [
        (
            "Law School JD admissions",
            "212-636-6810",
            _SITE + "school-of-law/admissions/jd-admissions/contact-jd-admissions",
            "Monday to Friday, 9 a.m. to 5 p.m.",
        )
    ],
    "arts_and_sciences": [
        (
            "Graduate School of Arts and Sciences admissions",
            "718-817-4416",
            _SITE + "graduate-school-of-arts-and-sciences/admissions/how-to-apply",
            "9 a.m. to 5 p.m. on business days.",
        )
    ],
    "education": [
        (
            "Graduate School of Education admissions",
            "212-636-6400",
            _SITE + "graduate-school-of-education/admissions",
            "The page has a link to schedule a consultation.",
        )
    ],
    "social_service": [
        (
            "Graduate School of Social Service admissions",
            "212-636-6600",
            _SITE + "graduate-school-of-social-service/admissions/contact-admissions/meet-the-gss-admissions-team",
            "",
        )
    ],
    "professional_studies": [
        (
            "School of Professional and Continuing Studies admissions",
            "212-636-7333",
            _SITE + "school-of-professional-and-continuing-studies/admissions-and-aid/application",
            "",
        ),
        (
            "School of Professional and Continuing Studies academic advising",
            "212-636-6372",
            _SITE + "school-of-professional-and-continuing-studies/admissions-and-aid/application",
            "",
        ),
    ],
    "financial_aid_and_billing": [
        (
            office,
            phone,
            _SITE + "about/leadership-and-administration/administrative-offices/enrollment-group/contact-us",
            "",
        )
        for office, phone in (("Financial aid", "718-817-3800"), ("Student accounts (bills)", "718-817-4900"))
    ],
    "international_services": [
        (
            "Office for International Services (visas)",
            "718-817-3145",
            _SITE + "academics/academic-resources/international-services/faculty-staff-and-scholars",
            "",
        )
    ],
    "mental_health": [
        *(
            (
                f"Counseling and Psychological Services, {campus}",
                phone,
                _WELLNESS + "how-to-make-an-appointment",
                "Monday to Thursday 9 a.m. to 7 p.m., Friday 9 a.m. to 5 p.m. Same-day walk-ins for urgent situations.",
            )
            for campus, phone in (("Lincoln Center", "212-636-6225"), ("Rose Hill and Westchester", "718-817-3725"))
        ),
        (
            "Suicide & Crisis Lifeline",
            "988",
            _WELLNESS + "wellness-resources-for-students",
            "Call or text any time. In immediate danger, call 911.",
        ),
        *(
            (f"Public Safety, {campus}", phone, _WELLNESS + "wellness-resources-for-students", "Open 24/7.")
            for campus, phone in (("Rose Hill", "718-817-2222"), ("Lincoln Center", "212-636-6076"))
        ),
    ],
    "career": [
        (
            "Gabelli graduate career development (MS and MBA students)",
            "646-293-3937",
            _GABELLI + "academic-programs-and-admissions/graduate-programs/graduate-admissions/graduate-admissions-faqs",
            "",
        ),
        (
            "Career services (other students)",
            "212-636-6280",
            _SITE + "fordham-college-at-lincoln-center/undergraduate-research-and-internships/internships",
            "",
        ),
    ],
    "graduate_housing": [
        (
            "Graduate housing",
            "646-773-1936",
            _SITE + "student-life/living-on-campus/living-on-campus-at-lincoln-center/graduate-housing/contact-us",
            "",
        )
    ],
}

# When the student has not said what they study: the first office of each school.
SCHOOL_AREAS = (
    "gabelli_graduate", "undergraduate", "law", "arts_and_sciences", "education", "social_service",
    "professional_studies",
)
