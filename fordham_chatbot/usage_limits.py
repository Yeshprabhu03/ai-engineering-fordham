"""Caps on how many questions the public app answers, because every question costs OpenAI credit.

Counts live in memory only: nothing about a visitor is saved, and a restart of the app starts them again at zero.
"""
import threading

VISITOR_LIMIT = 20  # questions a day in one browser session
DAILY_LIMIT = 200  # questions a day from everyone together
MAX_QUESTION_CHARS = 500


class UsageLimiter:
    """One of these is shared by all visitors."""

    def __init__(self, visitor_limit=VISITOR_LIMIT, daily_limit=DAILY_LIMIT):
        self.visitor_limit, self.daily_limit = visitor_limit, daily_limit
        self._lock = threading.Lock()  # visitors are served at the same time
        self._day, self._total, self._visitors = None, 0, {}

    def take(self, visitor, day):
        """Use up one question. Returns (allowed, message to show or None)."""
        with self._lock:
            if day != self._day:
                self._day, self._total, self._visitors = day, 0, {}
            used = self._visitors.get(visitor, 0)
            if used >= self.visitor_limit:
                return False, (
                    f"You've reached today's limit of {self.visitor_limit} questions. Please come back tomorrow, "
                    "or visit [fordham.edu](https://www.fordham.edu)."
                )
            if self._total >= self.daily_limit:
                return False, (
                    "RamBot has answered all the questions it can today. Please come back tomorrow, "
                    "or visit [fordham.edu](https://www.fordham.edu)."
                )
            self._visitors[visitor] = used + 1
            self._total += 1
            left = min(self.visitor_limit - used - 1, self.daily_limit - self._total)
            if left > 3:
                return True, None
            return True, f"{left} question{'s' if left != 1 else ''} left today."
