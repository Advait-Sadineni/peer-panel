"""Runs every condition over the evaluation set with caching, threads and a rate limit.

For each (condition, paper) it calls panel.run and writes runs/<set>/<condition>/<paper_id>.json
holding score, decision, usage and the full trace. Existing files are skipped, so the run
is resumable and re-running after a crash costs nothing. Eight worker threads share a
token bucket of RPM requests per minute (the free tier allows 40). A paper whose run
raises is logged to runs/<set>/errors.log and skipped; evaluate.py reports how many.

Limits: results depend on the endpoint's model ids on the day of the run; the model id
is recorded in every trace. Temperature 0 is not deterministic on this endpoint, so a
re-run of a deleted file can differ by a point.

Run: python run.py [--set papers|abstracts] [--conditions single,panel_disc,...] [--limit N] [--workers 8]
"""
import argparse
import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import data
import llm
import panel

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
RPM = 30            # the free tier says 40; 38 still drew 429s in the pilot (2026-11-09)


class Bucket:
    """Blocks so that at most rpm chat() calls start per 60 s window across threads."""
    def __init__(self, rpm):
        self.rpm, self.lock, self.stamps = rpm, threading.Lock(), []

    def wait(self):
        while True:
            with self.lock:
                now = time.time()
                self.stamps = [t for t in self.stamps if now - t < 60]
                if len(self.stamps) < self.rpm:
                    self.stamps.append(now)
                    return
                sleep = 60 - (now - self.stamps[0]) + 0.05
            time.sleep(sleep)


def throttled(bucket):
    """A chat() that waits on the bucket before each request."""
    def chat(messages, **kw):
        bucket.wait()
        return llm.chat(messages, **kw)
    return chat


def one(paper, condition, out_dir, chat):
    """Write out_dir/<paper_id>.json for one condition unless it exists; return the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{paper['id']}.json"
    if out.exists():
        return out
    res = panel.run(paper, condition, chat=chat)
    res.update(id=paper["id"], label=paper["label"], human_mean=paper["human_mean"], took_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="papers", choices=["papers", "abstracts"])
    ap.add_argument("--conditions", default=",".join(panel.CONDITIONS))
    ap.add_argument("--limit", type=int, default=0, help="first N papers only (0 = all)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rows = data.load(data.PAPERS if args.set == "papers" else data.ABSTRACTS)
    if args.limit:
        rows = rows[:args.limit]
    conds = args.conditions.split(",")
    chat = throttled(Bucket(RPM))
    base = RUNS / args.set
    errors = base / "errors.log"
    todo = [(p, c) for c in conds for p in rows if not (base / c / f"{p['id']}.json").exists()]
    print(f"{len(rows)} papers x {len(conds)} conditions; {len(todo)} to run, model {llm.resolve(llm.FAST)}", flush=True)
    done, failed, t0 = 0, 0, time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(one, p, c, base / c, chat): (p["id"], c) for p, c in todo}
        for f in as_completed(futs):
            pid, c = futs[f]
            try:
                f.result()
                done += 1
            except Exception:
                failed += 1
                base.mkdir(parents=True, exist_ok=True)
                with errors.open("a", encoding="utf-8") as fh:
                    fh.write(f"{time.strftime('%H:%M:%S')} {c} {pid}\n{traceback.format_exc()}\n")
            if (done + failed) % 20 == 0 or done + failed == len(todo):
                el = time.time() - t0
                print(f"{done + failed}/{len(todo)} done ({failed} failed) {el / 60:.1f} min, "
                      f"eta {el / max(1, done + failed) * (len(todo) - done - failed) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
