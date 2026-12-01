"""Dates and study minutes, read from what a student types.

"my physics exam is on 15 Dec", "the test moved to next friday", "I can
study 90 minutes on weekdays". Only the forms students actually type; a
date it cannot read is None, and the router then asks the AI or the
student. Whatever is read is shown back for confirmation before anything
is saved, so a misreading is seen, not stored.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
DAYS = {
    "monday": 0, "mon": 0, "tuesday": 1, "tue": 1, "tues": 1, "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3, "thur": 3, "thurs": 3, "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5, "sunday": 6, "sun": 6,
}
_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_DAY = "|".join(sorted(DAYS, key=len, reverse=True))
_TH = r"(?:st|nd|rd|th)?"


def _ahead(day: int, month: int, year: int | None, today: date) -> date | None:
    """The date, in the year given, or else the next time it comes round."""
    try:
        if year is not None:
            return date(year if year > 100 else 2000 + year, month, day)
        when = date(today.year, month, day)
        return when if when >= today else date(today.year + 1, month, day)
    except ValueError:  # 31 Feb
        return None


def find_date(text: str, today: date) -> date | None:
    """The first date in the text, or None."""
    t = text.lower()

    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t)
    if m:
        return _ahead(int(m[3]), int(m[2]), int(m[1]), today)
    # 15 dec, 15th of december 2026
    m = re.search(rf"\b(\d{{1,2}}){_TH}\s+(?:of\s+)?({_MONTH})\b\.?(?:,?\s+(\d{{4}}))?", t)
    if m:
        return _ahead(int(m[1]), MONTHS[m[2]], int(m[3]) if m[3] else None, today)
    # dec 15, december 15th, 2026
    m = re.search(rf"\b({_MONTH})\.?\s+(\d{{1,2}}){_TH}\b(?:,?\s+(\d{{4}}))?", t)
    if m:
        return _ahead(int(m[2]), MONTHS[m[1]], int(m[3]) if m[3] else None, today)
    # 15/12, 15-12-2026: day first, as written in India
    # (A dot only with a year: "2.5" is a number, "15.12.2026" a date.)
    m = (re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", t)
         or re.search(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})\b", t))
    if m and 1 <= int(m[2]) <= 12:
        return _ahead(int(m[1]), int(m[2]), int(m[3]) if m[3] else None, today)

    if re.search(r"\b(today)\b", t):
        return today
    if re.search(r"\b(tomorrow|tmrw|tmr)\b", t):
        return today + timedelta(days=1)
    m = re.search(r"\bin\s+(\d{1,3}|a|one|two|three|four|five|six)\s+(day|week|month)s?\b", t)
    if m:
        words = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
        n = words.get(m[1]) or int(m[1])
        return today + timedelta(days=n * {"day": 1, "week": 7, "month": 30}[m[2]])
    # "friday", "next friday", "this friday": the coming one. "Next friday"
    # is used both ways; the date is shown back before anything is saved.
    m = re.search(rf"\b({_DAY})\b", t)
    if m:
        return today + timedelta(days=(DAYS[m[1]] - today.weekday()) % 7 or 7)
    return None


_UNIT = r"(minutes?|mins?|hours?|hrs?|h)\b"


def find_minutes(text: str) -> int | None:
    """Study time per day, in minutes: "90 minutes", "1.5 hours", "an hour"."""
    t = text.lower()
    if re.search(r"\bhalf an hour\b", t):
        return 30
    m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:and a half\s+)?" + _UNIT, t)
    if m:
        n = float(m[1]) + (0.5 if "and a half" in m[0] else 0)
        return round(n * 60) if m[2].startswith("h") else round(n)
    m = re.search(r"\b(an|one|two|three|four)\s+(and a half\s+)?" + _UNIT
                  + r"(\s+and a half)?", t)
    if m:
        n = {"an": 1, "one": 1, "two": 2, "three": 3, "four": 4}[m[1]]
        n += 0.5 if (m[2] or m[4]) else 0
        return round(n * 60) if m[3].startswith("h") else round(n)
    return None


def find_weekdays(text: str) -> list[int] | None:
    """Which days of the week (0 = Monday) a time is for; None if not said."""
    t = text.lower()
    if re.search(r"\b(every ?day|daily|all days|each day|per day|a day)\b", t):
        return list(range(7))
    if re.search(r"\b(weekdays|week days|school days|mon(day)?\s*(-|to)\s*fri(day)?)\b", t):
        return [0, 1, 2, 3, 4]
    if re.search(r"\b(weekends?|sat(urday)?\s*(and|&)\s*sun(day)?)\b", t):
        return [5, 6]
    found = sorted({DAYS[d] for d in re.findall(rf"\b({_DAY})s?\b", t)})
    return found or None
