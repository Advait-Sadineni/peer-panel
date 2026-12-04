"""Live demo: the full reviewer panel on one paper, printed as a transcript while it runs.

Takes a paper id from data/papers.jsonl or any PDF path (text via pypdf, truncated like the
dataset), runs the four specialist reviewers, the discussion round and the area chair with
panel.run("panel_disc"), and prints each agent's output as it arrives: role, score, decision,
strengths, weaknesses, then who changed their mind and why, then the meta-review. For a
dataset paper it ends with the real ICLR decision and mean human rating for comparison.
--fast uses panel_fast (discussion skipped when the four scores agree). --condition picks
any other condition. The transcript is also saved to demo/<id>.json.

Limits: one paper takes 30-60 s on the free endpoint; a PDF with no extractable text (scanned)
gives an empty review. Not a verdict on the paper: see the report's evaluation section for
how often the panel agrees with the venue.

Run: python demo.py 06ZvHHBR0i            python demo.py path/to/paper.pdf [--fast]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

import data
import llm
import panel

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "demo"
con = Console()


def from_pdf(path):
    """Paper dict from a PDF: title = first non-empty line, text = first MAX_CHARS of extracted text."""
    from pypdf import PdfReader
    text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
    text = re.sub(r"[ \t]+", " ", text).strip()
    title = next((l.strip() for l in text.splitlines() if len(l.strip()) > 10), Path(path).stem)
    m = re.search(r"abstract\s*(.{200,1800}?)\n\s*\n", text, re.I | re.S)
    return {"id": Path(path).stem, "title": title[:200], "abstract": (m.group(1) if m else text[:1200]).strip(),
            "text": text[:data.MAX_CHARS], "label": None, "human_mean": None, "decision": None}


def narrating_chat(messages, **kw):
    """llm.chat that prints each agent's reply as soon as it lands (identified by its system prompt)."""
    system = messages[0]["content"]
    role = next((r for r in panel.ROLES if panel.ROLES[r] in system), None)   # every reviewer prompt embeds its role text; the chair's has none
    kind = "area chair" if "area chair" in system else ("discussion" if "program-committee discussion" in system else "review")
    t = time.time()
    text, usage = llm.chat(messages, **kw)
    d = panel.parse(text) or {}
    tag = f"[bold]{(role or kind).upper()}[/]" + (f" · {kind}" if role else "") + f" · {time.time() - t:.1f}s"
    if kind == "review":
        body = (f"[bold]score {d.get('score')}/10[/]  conf {d.get('confidence')}  → {d.get('decision')}\n\n{d.get('summary', '')}\n\n"
                + "\n".join(f"[green]+[/] {s}" for s in (d.get("strengths") or [])[:4]) + "\n"
                + "\n".join(f"[red]-[/] {w}" for w in (d.get("weaknesses") or [])[:4]))
    elif kind == "discussion":
        body = f"[bold]score {d.get('score')}/10[/]  changed: {d.get('changed')}  → {d.get('decision')}\n{d.get('reason', '')}"
    else:
        body = f"[bold]score {d.get('score')}/10  → {d.get('decision')}[/]\n\n{d.get('meta_review', '')}"
    con.print(Panel(body, title=tag, border_style="cyan" if kind == "review" else ("yellow" if kind == "discussion" else "magenta")))
    return text, usage


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paper", help="paper id from data/papers.jsonl, or a PDF path")
    ap.add_argument("--fast", action="store_true", help="use panel_fast (skip discussion on agreement)")
    ap.add_argument("--condition", default=None)
    args = ap.parse_args()
    if args.paper.lower().endswith(".pdf"):
        paper = from_pdf(args.paper)
    else:
        rows = {r["id"]: r for r in data.load()}
        if args.paper not in rows:
            raise SystemExit(f"{args.paper!r} is not in data/papers.jsonl and is not a .pdf")
        paper = rows[args.paper]
    cond = args.condition or ("panel_fast" if args.fast else "panel_disc")
    con.rule(f"[bold]{paper['title'][:90]}")
    con.print(f"condition [bold]{cond}[/] · model {llm.resolve(llm.FAST)} · {len(paper['text']):,} chars of paper text\n")
    t0 = time.time()
    out = panel.run(paper, cond, chat=narrating_chat)
    con.rule()
    if out["trace"].get("discussion_skipped"):
        con.print("[yellow]Discussion skipped: the four reviewers already agreed within one point.[/]")
    con.print(f"[bold]PANEL DECISION: {out['decision']}  score {out['score']}/10[/]   "
              f"{out['usage']['calls']} calls, {out['usage']['prompt_tokens'] + out['usage']['completion_tokens']:,} tokens, {time.time() - t0:.0f}s")
    if paper.get("decision"):
        con.print(f"[bold]ICLR 2025 ACTUAL: {paper['decision']}  mean human rating {paper['human_mean']}/10 ({paper['n_reviews']} reviewers)[/]")
    OUT.mkdir(exist_ok=True)
    (OUT / f"{paper['id']}.json").write_text(json.dumps({**out, "paper": {k: paper[k] for k in ("id", "title", "decision", "human_mean")}}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
