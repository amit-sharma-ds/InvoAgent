"""Indian time for people. Times are saved with their time zone; a web server's own clock is usually UTC,
five and a half hours behind, so a saved time is never shown as it is."""
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30), "IST")  # no daylight saving: no time zone database needed


def india_time(value):
    """A saved time ('2026-01-15T06:30:00+00:00') as Indian time (12:00), or None when there is none. A time
    saved without a zone is taken as Indian time."""
    try:
        when = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return when.replace(tzinfo=IST) if when.tzinfo is None else when.astimezone(IST)


def india_days(first, last):
    """The days in India from first to last ('2026-02-01') as (start, end) in UTC, the end being the midnight
    after the last day. None where there is no limit."""
    def midnight(day, after=0):
        return day and (datetime.fromisoformat(day).replace(tzinfo=IST) + timedelta(days=after)).astimezone(timezone.utc)
    return midnight(first), midnight(last, 1)


def india_now():
    return datetime.now(IST)
