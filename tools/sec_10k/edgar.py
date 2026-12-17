"""Download the latest 10-K of chosen companies from SEC EDGAR.

EDGAR asks automated clients to declare who they are (a User-Agent with a contact address)
and to stay under 10 requests a second. The contact comes from the SEC_USER_AGENT
environment variable at run time and is never stored in the repository.
"""

import hashlib
import json
import os
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# CIK -> label used in file names and document codes.
COMPANIES: dict[int, str] = {
    320193: "apple",
    789019: "microsoft",
    19617: "jpmorgan",
    78003: "pfizer",
    104169: "walmart",
    34088: "exxonmobil",
    1318605: "tesla",
    21344: "cocacola",
    1018724: "amazon",
    12927: "boeing",
}
PAUSE_SECONDS = 0.35  # about 3 requests a second, well under the SEC limit of 10


@dataclass(frozen=True)
class Filing:
    company: str
    name: str
    cik: int
    filed: str
    report_date: str
    url: str


def user_agent() -> str:
    value = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in value:
        raise SystemExit(
            "Set SEC_USER_AGENT to '<project name> <your contact email>' (SEC fair-access policy)."
        )
    return value


def find_latest_10k(label: str, cik: int, submissions: dict[str, Any]) -> Filing:
    """Pick the most recent form 10-K from the `submissions` JSON (newest filings come first)."""
    recent = submissions["filings"]["recent"]
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            accession = recent["accessionNumber"][i].replace("-", "")
            document = recent["primaryDocument"][i]
            return Filing(
                company=label,
                name=submissions["name"],
                cik=cik,
                filed=recent["filingDate"][i],
                report_date=recent["reportDate"][i],
                url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}",
            )
    raise LookupError(f"no 10-K among the recent filings of CIK {cik}")


def _get(url: str, agent: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": agent, "Accept-Encoding": "identity"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - fixed https hosts
        body: bytes = response.read()
    time.sleep(PAUSE_SECONDS)
    return body


def fetch_all(raw_dir: Path, manifest_path: Path) -> list[dict[str, Any]]:
    """Download every company's latest 10-K into `raw_dir` and write the manifest."""
    agent = user_agent()
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, Any]] = []
    for cik, label in COMPANIES.items():
        submissions = json.loads(
            _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", agent)
        )
        filing = find_latest_10k(label, cik, submissions)
        body = _get(filing.url, agent)
        (raw_dir / f"{label}.htm").write_bytes(body)
        manifest.append(
            {**asdict(filing), "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        )
        print(
            f"{label:10} filed {filing.filed}  report {filing.report_date}  "
            f"{len(body) / 1e6:5.1f} MB"
        )
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest
