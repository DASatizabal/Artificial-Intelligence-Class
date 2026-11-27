"""Appointment wait-time standards by plan type, and the scheduling calendar.

Requests arrive on Monday, Nov 30, 2026 (day 0). The planner offers new-patient slots at 10:00 and 14:00 on
business days (Monday to Friday) over the next 60 calendar days.

| Plan type          | Routine primary care  | Routine specialty      | Behavioral health (psychiatry) | Source                         |
|--------------------|-----------------------|------------------------|--------------------------------|--------------------------------|
| Medicaid (SMMC)    | 30 calendar days      | 60 calendar days       | 14 calendar days (initial)     | Florida AHCA SMMC contract     |
| Marketplace (QHP)  | 15 business days      | 30 business days       | 10 business days               | CMS FFE QHP wait-time standard |
| Medicare Advantage | 15 business days      | 30 business days       | 10 business days               | stand-in: CMS sets no federal MA appointment wait standard, so the QHP numbers are used and labeled |
"""
from datetime import date, timedelta

START = date(2026, 11, 30)          # Monday the requests arrive
HORIZON_DAYS = 60

STANDARDS = {
    "Medicaid": {"primary care": (30, "calendar"), "specialty": (60, "calendar"), "psychiatry": (14, "calendar")},
    "Marketplace": {"primary care": (15, "business"), "specialty": (30, "business"), "psychiatry": (10, "business")},
    "Medicare Advantage": {"primary care": (15, "business"), "specialty": (30, "business"), "psychiatry": (10, "business")},
}
SOURCE = {"Medicaid": "Florida AHCA SMMC", "Marketplace": "CMS QHP", "Medicare Advantage": "CMS QHP (stand-in)"}


def business_days():
    """Calendar-day offsets (1..60) that fall on Monday to Friday."""
    return [d for d in range(1, HORIZON_DAYS + 1) if (START + timedelta(days=d)).weekday() < 5]


def category(specialty):
    return specialty if specialty in ("primary care", "psychiatry") else "specialty"


def limit(plan, specialty):
    return STANDARDS.get(plan, STANDARDS["Marketplace"])[category(specialty)]


def wait(day, unit):
    """How long a member waits for an appointment on calendar-day offset `day`, in the standard's unit."""
    if unit == "calendar":
        return day
    return sum(1 for d in range(1, day + 1) if (START + timedelta(days=d)).weekday() < 5)


def on_time(day, plan, specialty):
    n, unit = limit(plan, specialty)
    return wait(day, unit) <= n


def date_of(day):
    return (START + timedelta(days=day)).isoformat()
