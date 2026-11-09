"""Builds the evaluation set: ICLR 2025 submissions with their real decisions and human ratings.

Two public Hugging Face datasets, downloaded once into data/hf/ by `python data.py --fetch`:
  smallari/openreview-iclr2025-peer-reviews-RAW: 11,672 submissions (title, abstract, decision,
    the OpenReview reviews with 1-10 ratings).
  weathon/iclr_2025: 300 of those submissions as full text (markdown from the PDF).
Stage 1 fulltext(): joins the 300 full-text papers to their decision and the mean human rating,
strips the page markers, truncates the body to MAX_CHARS, writes data/papers.jsonl.
Stage 2 abstracts(): a balanced 200 accept / 200 reject sample of the other submissions as
abstract-only rows, data/abstracts.jsonl, seed 448.

Limits: ICLR 2025 reviews were public before these models' training cutoffs, so a model may
have seen some of these papers; the report treats scores as "agreement with the venue", not
as proof the agents can review unseen work. Truncation at MAX_CHARS (about 6k tokens) drops
appendices and sometimes the end of the experiments section.

Run: python data.py [--fetch]
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
HF = ROOT / "data" / "hf"
PARQUET = HF / "smallari" / "data" / "raw-00000-of-00001.parquet"
PAPERS = ROOT / "data" / "papers.jsonl"
ABSTRACTS = ROOT / "data" / "abstracts.jsonl"
MAX_CHARS = 40000          # ~10k tokens: the median paper is 38k chars, so most bodies fit whole
SEED = 448


def fetch():
    """Download both datasets into data/hf/ (idempotent; huggingface_hub caches)."""
    from huggingface_hub import hf_hub_download, snapshot_download
    hf_hub_download("smallari/openreview-iclr2025-peer-reviews-RAW", "data/raw-00000-of-00001.parquet",
                    repo_type="dataset", local_dir=HF / "smallari")
    snapshot_download("weathon/iclr_2025", repo_type="dataset", local_dir=HF / "weathon",
                      allow_patterns=["papers/*.txt", "ratings.csv"])


def clean(text):
    """Drop the OCR page markers and the 'Primary Area' header line; collapse blank runs."""
    text = re.sub(r"\{\d+\}-{10,}\n?", "", text)
    text = re.sub(r"^\*\*Primary Area:\*\*.*\n", "", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def human_mean(reviews):
    """Mean of the integer 'rating' fields in an OpenReview review list, or None."""
    rs = [r["rating"] for r in reviews if r.get("rating") is not None]
    return round(sum(rs) / len(rs), 2) if rs else None


def fulltext(df):
    """Write data/papers.jsonl: the 300 full-text papers with decision, label and human rating."""
    PAPERS.parent.mkdir(parents=True, exist_ok=True)
    if PAPERS.exists():
        return PAPERS
    meta = df.set_index("paper_id")
    rows = []
    for p in sorted((HF / "weathon" / "papers").glob("*.txt")):
        pid = p.stem
        if pid not in meta.index:
            continue
        m = meta.loc[pid]
        rows.append({"id": pid, "title": m["title"], "abstract": m["abstract"], "decision": m["decision"],
                     "label": int(m["label"]), "human_mean": human_mean(list(m["reviews"])),
                     "n_reviews": len(m["reviews"]), "text": clean(p.read_text(encoding="utf-8"))[:MAX_CHARS]})
    PAPERS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return PAPERS


def abstracts(df):
    """Write data/abstracts.jsonl: 200 accepts + 200 rejects, abstract only, not in the full-text set."""
    if ABSTRACTS.exists():
        return ABSTRACTS
    seen = {json.loads(l)["id"] for l in PAPERS.read_text(encoding="utf-8").splitlines()}
    pool = df[~df["paper_id"].isin(seen) & df["decision"].isin(["Accept", "Reject"])]
    rows = []
    for dec in ("Accept", "Reject"):
        for _, m in pool[pool["decision"] == dec].sample(200, random_state=SEED).iterrows():
            rows.append({"id": m["paper_id"], "title": m["title"], "abstract": m["abstract"], "decision": dec,
                         "label": int(m["label"]), "human_mean": human_mean(list(m["reviews"])),
                         "n_reviews": len(m["reviews"]), "text": f"# {m['title']}\n\n## ABSTRACT\n\n{m['abstract']}"})
    ABSTRACTS.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return ABSTRACTS


def load(path=PAPERS):
    """List of row dicts from a jsonl file."""
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        fetch()
    df = pd.read_parquet(PARQUET)
    fulltext(df)
    abstracts(df)
    rows = load()
    acc = sum(r["label"] for r in rows)
    print(f"papers.jsonl: {len(rows)} rows, {acc} accept / {len(rows) - acc} reject, "
          f"median text {int(pd.Series([len(r['text']) for r in rows]).median())} chars; "
          f"abstracts.jsonl: {len(load(ABSTRACTS))} rows")
