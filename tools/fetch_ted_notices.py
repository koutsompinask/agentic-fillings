# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx"]
# ///
"""Fetch recent contract notices from the TED API and report how many link to documents.

Written to answer three questions:
1. How many recent Greek contract notices does TED have?
2. What metadata do we get (title, deadline, CPV codes)?
3. How many notices link directly to the tender documents,
   and how many only point to a portal homepage?

Run:  uv run fetch_ted_notices.py
"""

import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import httpx

SEARCH_URL = "https://api.ted.europa.eu/v3/notices/search"  # no API key needed
DATA_FILE = Path(__file__).parent / "cache" / "notices.json"  # gitignored, refetchable

# Expert query syntax, verified against the live API on 2026-12-11.
# cn-standard = contract notice (an open tender), GRC = Greece.
QUERY = (
    "buyer-country=GRC AND notice-type=cn-standard "
    "AND publication-date>=20261101 SORT BY publication-date DESC"
)
FIELDS = [
    "publication-number",
    "publication-date",
    "notice-title",  # dict: language code -> str
    "deadline-receipt-tender-date-lot",  # list, one per lot
    "document-url-lot",  # list, one per lot
    "classification-cpv",  # list, may contain duplicates
]
TARGET = 100  # notices to collect
PAGE_SIZE = 50  # API max: 250


def fetch_page(client: httpx.Client, page: int) -> dict:
    """POST one search page and return the parsed JSON body."""
    response = client.post(
        SEARCH_URL,
        json={"query": QUERY, "fields": FIELDS, "limit": PAGE_SIZE, "page": page},
    )
    response.raise_for_status()
    return response.json()


def fetch_notices(target: int) -> list[dict]:
    """Collect `target` notices across pages."""
    notices: list[dict] = []
    # Explicit timeout: a hung server should fail fast, not block forever.
    with httpx.Client(timeout=30.0) as client:
        page = 1
        while len(notices) < target:
            body = fetch_page(client, page)
            if page == 1:
                print(f"TED reports {body['totalNoticeCount']} matching notices")
            batch = body.get("notices", [])
            if not batch:
                break
            notices.extend(batch)
            page += 1
    return notices[:target]


def load_or_fetch() -> list[dict]:
    """Use the cached file if present, so re-runs don't hit the API
    (fair use) and the analysis works on a stable snapshot."""
    if DATA_FILE.exists():
        print(f"Using cached {DATA_FILE.name} (delete it to refetch)")
        return json.loads(DATA_FILE.read_text(encoding="utf-8"))
    notices = fetch_notices(TARGET)
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(notices, ensure_ascii=False, indent=2), encoding="utf-8")
    return notices


def pick_title(notice: dict) -> str:
    titles = notice.get("notice-title") or {}
    return titles.get("ell") or titles.get("eng") or "<no title>"


def _parse(url: str):
    # "www.promitheus.gov.gr" has no scheme, so urlparse puts it all in .path.
    return urlparse(url if "://" in url else f"http://{url}")


def _split(url: str) -> list[str]:
    # Some buyers paste several URLs into one field: "a.gr,https://b.gr".
    return [u.strip() for u in url.split(",") if u.strip()]


def is_deep_link(url: str) -> bool:
    """True if the URL identifies a specific tender, not a portal page.

    Data seen in the wild: generic paths (/esidisportal/, /TestPortal),
    unfilled placeholders (/search/XXXXXX, /search/......), so a non-empty
    path is not enough. Require a tender ID: 5+ digits, or an EU
    tender-details page.
    """
    for part in _split(url):
        target = _parse(part)
        if "tender-details" in target.path or re.search(r"\d{5,}", target.path + target.query):
            return True
    return False


def report(notices: list[dict]) -> None:
    print(f"\n{'number':<12} {'published':<10} {'deadline':<10} {'cpv':<8}  title")
    for n in notices:
        deadlines = sorted(n.get("deadline-receipt-tender-date-lot") or [])
        cpvs = n.get("classification-cpv") or ["-"]
        print(
            f"{n['publication-number']:<12} {n['publication-date'][:10]:<10} "
            f"{(deadlines[0][:10] if deadlines else '-'):<10} {cpvs[0]:<8}  "
            f"{pick_title(n)[:70]}"
        )

    deep = [n for n in notices if any(is_deep_link(u) for u in n.get("document-url-lot") or [])]
    print(f"\nDirect document link: {len(deep)}/{len(notices)} notices")
    for n in deep:
        links = sorted({u for u in n["document-url-lot"] if is_deep_link(u)})
        print(f"  {n['publication-number']}: {links[0]}")

    hosts = Counter(
        _parse(part).netloc.lower().removeprefix("www.")
        for n in notices
        for u in set(n.get("document-url-lot") or [])
        for part in _split(u)
    )
    print("\nDocument URL hosts:")
    for host, count in hosts.most_common():
        print(f"  {count:>3}  {host}")


if __name__ == "__main__":
    report(load_or_fetch())
