"""Shared paths, OpenReview clients, and text utilities for the ICLR corpus pipeline."""
import json
import os
import re
import time
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
FIG = DATA / "figures"
SEED = 2027

GROUPS = {
    "iclr2027_desk_rejected_llm": DATA / "llm-heavy",
    "human_era_pre2023": DATA / "human-written",
}

DESK_REJECTED_VENUEID = "ICLR.cc/2027/Conference/Desk_Rejected_Submission"
HUMAN_YEARS = [2018, 2019, 2020, 2021, 2022]
VALIDATION_2026 = DATA / "validation-iclr2026"

WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")

# First heading that ends the main body (also used for the page-limit check).
_AI = r"generative ai|ai|llms?|large language models?|ai tools?|ai assistants?"
BACKMATTER_RE = re.compile(
    r"^\s*(?:[A-Z]?\d*\.?\d*\s+)?(?:references|bibliography|acknowledge?ments?|appendix|appendices|"
    r"supplementary materials?|ethics statement|reproducibility statement|"
    # AI/LLM disclosure headings; a bare "Large Language Model" (e.g. a figure label) must not match
    rf"(?:{_AI}) (?:use |usage )?(?:statement|disclosure|declaration)|"
    rf"(?:statement on|disclosure of|declaration of) (?:the )?(?:use of )?(?:{_AI})(?: use| usage)?|"
    rf"(?:the )?(?:use|usage) of (?:{_AI}))(?:\s*\(llms?\))?\s*$",
    re.I,
)


def count_words(text: str) -> int:
    """The single word-counting rule used everywhere in the corpus."""
    return len(WORD_RE.findall(text))


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def val(content: dict, key: str, default=None):
    """Read a content field from either API v1 (raw value) or v2 ({'value': ...}) notes."""
    v = (content or {}).get(key, default)
    if isinstance(v, dict) and "value" in v:
        return v["value"]
    return v


def _credentials():
    user, pw = os.environ.get("OPENREVIEW_USERNAME"), os.environ.get("OPENREVIEW_PASSWORD")
    if not user or not pw:
        raise SystemExit("Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD (anonymous API access returns 403).")
    return user, pw


def client_v2():
    import openreview
    user, pw = _credentials()
    return openreview.api.OpenReviewClient(baseurl="https://api2.openreview.net", username=user, password=pw)


def client_v1():
    import openreview
    user, pw = _credentials()
    return openreview.Client(baseurl="https://api.openreview.net", username=user, password=pw)


def retry(fn, *args, tries=5, wait=5, **kwargs):
    for i in range(tries):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # network / rate-limit errors from openreview-py
            if i == tries - 1:
                raise
            print(f"  retry {i + 1}/{tries} after error: {str(e)[:200]}")
            time.sleep(wait * (2 ** i))


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def paper_text_url(variant: str, year: int) -> str:
    revision = quote(os.getenv("PAPER_TEXT_REVISION", "main"), safe="")
    return f"https://huggingface.co/datasets/woog/open-text-detector-papers/resolve/{revision}/{variant}/iclr-{year}.parquet"


def hf_headers() -> dict:
    token = os.getenv("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def fetch_omissions(year: int) -> Path:
    import requests

    revision = quote(os.getenv("PAPER_TEXT_REVISION", "main"), safe="")
    cache = DATA / "cache" / "omissions" / f"rev-{revision}"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / f"iclr-{year}.parquet"
    if destination.is_file() and destination.stat().st_size > 0:
        return destination

    def download():
        with NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            try:
                with requests.get(paper_text_url("omissions", year), headers=hf_headers(), stream=True, timeout=300) as response:
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size=1 << 22):
                        output.write(chunk)
                output.close()
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)

    retry(download, tries=5, wait=5)
    return destination
