"""Usage limit checks. Run from this folder with: python -m pytest test_usage_limits.py"""
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from usage_limits import UsageLimiter

TODAY, TOMORROW = date(2026, 12, 30), date(2026, 12, 31)


def test_one_visitor_is_capped_without_blocking_others():
    limiter = UsageLimiter(visitor_limit=2, daily_limit=10)
    assert [limiter.take("a", TODAY)[0] for _ in range(4)] == [True, True, False, False]
    assert limiter.take("b", TODAY)[0]


def test_everyone_together_is_capped():
    limiter = UsageLimiter(visitor_limit=2, daily_limit=3)
    assert [limiter.take(visitor, TODAY)[0] for visitor in "abcde"] == [True, True, True, False, False]
    assert "today" in limiter.take("f", TODAY)[1]


def test_refused_questions_do_not_use_up_the_daily_total():
    limiter = UsageLimiter(visitor_limit=1, daily_limit=2)
    for _ in range(5):
        limiter.take("a", TODAY)
    assert limiter.take("b", TODAY)[0]


def test_counts_start_again_the_next_day():
    limiter = UsageLimiter(visitor_limit=1, daily_limit=1)
    assert limiter.take("a", TODAY)[0] and not limiter.take("a", TODAY)[0]
    assert limiter.take("a", TOMORROW)[0]


def test_visitors_are_told_when_few_questions_are_left():
    limiter = UsageLimiter(visitor_limit=5, daily_limit=100)
    messages = [limiter.take("a", TODAY)[1] for _ in range(5)]
    assert messages[0] is None and messages[1] == "3 questions left today."
    assert messages[3:] == ["1 question left today.", "0 questions left today."]


def test_questions_at_the_same_moment_cannot_pass_the_cap():
    limiter = UsageLimiter(visitor_limit=1000, daily_limit=50)
    with ThreadPoolExecutor(16) as pool:
        allowed = list(pool.map(lambda i: limiter.take(i % 7, TODAY)[0], range(400)))
    assert sum(allowed) == 50
