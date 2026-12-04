"""The reviewer panel: specialist reviewer agents, a discussion round, and an area chair.

A paper goes through one of five conditions, all built from the same three agent kinds:
  review(role)      one reviewer reads the paper through one lens (novelty, methodology,
                    experiments, clarity) or as a generalist; returns a structured review.
  discuss(role)     the same reviewer reads the other reviews and may revise its score.
  area_chair()      reads every review and the discussion, writes a meta-review, decides.
Conditions (see CONDITIONS): single = one generalist review; single_x4 = four generalist
samples at temperature 0.7 averaged (same call budget as the panel, no specialization);
panel = four specialists averaged, no talk; panel_disc = specialists + discussion + area
chair (the full system); panel_fast = panel_disc that skips the discussion when the four
scores already agree within SPREAD (the optimization: fewer calls, same decision rule).
Every agent returns JSON; parse() tolerates prose around it and clamps the score to 1-10.
`chat` is injected so tests run offline with a stub.

Limits: the paper text is truncated upstream (data.MAX_CHARS), so reviewers never see
appendices; a reviewer that outputs no parseable JSON after one retry scores 5 with
confidence 1 and is counted in the trace as "unparsed". Scores are the models' opinions
of venue fit, not ground truth about paper quality.

Run: python panel.py data/papers.jsonl <paper_id> [condition]   (prints one trace)
"""
import json
import re
import statistics
import sys

import llm

SCALE = ("Use the ICLR rating scale: 1 strong reject, 3 reject, 5 marginally below the acceptance "
         "threshold, 6 marginally above the acceptance threshold, 8 accept, 10 strong accept.")
ROLES = {
    "novelty": "You review for NOVELTY and significance only: is the contribution new relative to prior work the "
               "paper cites or should cite, and does it matter? Ignore writing quality and experimental details "
               "unless they bear on whether the idea is new.",
    "methodology": "You review METHODOLOGY only: is the method well defined, are the assumptions stated, are the "
                   "claims and any theory sound? Ignore novelty and presentation.",
    "experiments": "You review EXPERIMENTAL RIGOR only: baselines, datasets, ablations, statistical care, whether "
                   "the evidence supports the claims. Ignore novelty and presentation.",
    "clarity": "You review CLARITY and presentation only: structure, precision of definitions, figures and "
               "tables, reproducibility details. Ignore whether the idea is new.",
    "generalist": "You are a full reviewer: judge novelty, methodology, experiments and clarity together.",
}
REVIEW_JSON = ('Reply with JSON only, in this key order: {"score": <1-10 integer>, "confidence": <1-5 integer>, '
               '"decision": "Accept" or "Reject", "summary": "<2 sentences>", "strengths": ["<at most 4, one line each>"], '
               '"weaknesses": ["<at most 4, one line each>"]}')
SPREAD = 1          # panel_fast: skip discussion when max(score) - min(score) <= SPREAD
THRESHOLD = 6       # mean score >= 6 counts as Accept where no agent decides
CONDITIONS = ("single", "single_x4", "panel", "panel_disc", "panel_fast")


def parse(text):
    """First JSON object in text as a dict with score clamped to 1-10; None if there is none.

    A reply cut off mid-object (token limit) still yields a dict when "score" and "decision"
    appear before the cut; it is marked truncated=True and keeps whatever text was there."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    d = None
    if m:
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            try:
                d = json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0)))   # trailing commas
            except json.JSONDecodeError:
                d = None
    if not isinstance(d, dict):
        s = re.search(r'"score"\s*:\s*"?(\d+(?:\.\d+)?)', text)
        dec = re.search(r'"decision"\s*:\s*"(Accept|Reject)', text, re.I)
        if not (s and dec):
            return None
        c = re.search(r'"confidence"\s*:\s*"?(\d)', text)
        d = {"score": s.group(1), "decision": dec.group(1), "confidence": int(c.group(1)) if c else 3,
             "summary": text[text.find('"summary"') + 11:][:400].strip(' ":'), "strengths": [], "weaknesses": [], "truncated": True}
    try:
        d["score"] = min(10, max(1, int(round(float(d.get("score", 5))))))
    except (TypeError, ValueError):
        d["score"] = 5
    d["decision"] = "Accept" if str(d.get("decision", "")).lower().startswith("acc") else "Reject"
    return d


def ask(chat, system, user, model, temperature, usage, retry=True):
    """One agent turn: call chat, parse JSON, retry once asking for JSON only; count tokens into usage."""
    text, u = chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                   model=model, temperature=temperature)
    usage["calls"] += 1
    usage["prompt_tokens"] += u["prompt_tokens"]
    usage["completion_tokens"] += u["completion_tokens"]
    d = parse(text)
    if d is None and retry:
        return ask(chat, system, user + "\n\nReturn only the JSON object, nothing else.", model, temperature,
                   usage, retry=False)
    if d is None:
        usage["unparsed"] += 1
        d = {"summary": text[:300], "strengths": [], "weaknesses": [], "score": 5, "confidence": 1,
             "decision": "Reject", "unparsed": True}
    return d


def review(chat, paper, role, model, usage, temperature=0.0):
    """One reviewer's structured review of the paper."""
    system = f"You are a reviewer for a top machine-learning conference. {ROLES[role]} {SCALE} {REVIEW_JSON}"
    user = f"Review this submission.\n\n{paper['text']}"
    d = ask(chat, system, user, model, temperature, usage)
    for k, empty in (("summary", ""), ("strengths", []), ("weaknesses", [])):
        d[k] = d.get(k) or empty                                    # valid JSON can still omit a field (a reviewer with no weaknesses to list)
    d["role"] = role
    return d


def discuss(chat, paper, own, others, model, usage):
    """The reviewer re-reads the others' reviews and returns a revised score with a reason."""
    system = (f"You are the {own['role']} reviewer in a program-committee discussion. {ROLES[own['role']]} {SCALE} "
              "You may keep or change your score. Change it only for a concrete reason another reviewer raised "
              "that your own lens missed. Reply with JSON only: "
              '{"score": <1-10>, "decision": "Accept" or "Reject", "confidence": <1-5>, "changed": true/false, '
              '"reason": "<1-2 sentences>"}')
    user = (f"Paper title: {paper['title']}\n\nYour review:\n{json.dumps(own, indent=1)}\n\n"
            f"Other reviewers:\n{json.dumps(others, indent=1)}")
    d = ask(chat, system, user, model, 0.0, usage)
    d["role"] = own["role"]
    return d


def area_chair(chat, paper, reviews, discussion, model, usage):
    """Meta-review and final decision from all reviews and the discussion round."""
    system = ("You are the area chair. Weigh the reviewers' arguments, not just their scores; a single fatal "
              f"flaw outweighs several minor strengths. {SCALE} Reply with JSON only: "
              '{"score": <1-10>, "decision": "Accept" or "Reject", "meta_review": "<4-6 sentences>"}')
    user = (f"Paper title: {paper['title']}\nAbstract: {paper['abstract']}\n\nReviews:\n{json.dumps(reviews, indent=1)}"
            + (f"\n\nDiscussion round:\n{json.dumps(discussion, indent=1)}" if discussion else ""))
    return ask(chat, system, user, model, 0.0, usage)


def run(paper, condition, chat=llm.chat, model=llm.FAST, ac_model=None):
    """Run one condition on one paper -> {score, decision, usage, trace}."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "unparsed": 0}
    trace = {"condition": condition, "model": model}
    if condition == "single":
        r = review(chat, paper, "generalist", model, usage)
        trace["reviews"] = [r]
        return {"score": r["score"], "decision": r["decision"], "usage": usage, "trace": trace}
    if condition == "single_x4":
        rs = [review(chat, paper, "generalist", model, usage, temperature=0.7) for _ in range(4)]
        trace["reviews"] = rs
        score = statistics.mean(r["score"] for r in rs)
        votes = sum(r["decision"] == "Accept" for r in rs)
        return {"score": score, "decision": "Accept" if votes * 2 > len(rs) or (votes * 2 == len(rs) and score >= THRESHOLD) else "Reject",
                "usage": usage, "trace": trace}
    rs = [review(chat, paper, role, model, usage) for role in ("novelty", "methodology", "experiments", "clarity")]
    trace["reviews"] = rs
    if condition == "panel":
        score = statistics.mean(r["score"] for r in rs)
        votes = sum(r["decision"] == "Accept" for r in rs)
        return {"score": score, "decision": "Accept" if votes * 2 > len(rs) or (votes * 2 == len(rs) and score >= THRESHOLD) else "Reject",
                "usage": usage, "trace": trace}
    scores = [r["score"] for r in rs]
    discussion = []
    trace["discussion_skipped"] = condition == "panel_fast" and max(scores) - min(scores) <= SPREAD
    if not trace["discussion_skipped"]:
        for i, own in enumerate(rs):
            others = [{k: r[k] for k in ("role", "score", "decision", "weaknesses", "strengths")} for j, r in enumerate(rs) if j != i]
            discussion.append(discuss(chat, paper, {k: own[k] for k in ("role", "score", "decision", "summary", "strengths", "weaknesses")}, others, model, usage))
        trace["discussion"] = discussion
    final = [{"role": d["role"], "score": d["score"], "decision": d["decision"], "reason": d.get("reason", "")} for d in discussion] or \
            [{"role": r["role"], "score": r["score"], "decision": r["decision"]} for r in rs]
    ac = area_chair(chat, paper, rs, discussion, ac_model or model, usage)
    trace["area_chair"] = ac
    trace["final_scores"] = final
    return {"score": ac["score"], "decision": ac["decision"], "usage": usage, "trace": trace}


if __name__ == "__main__":
    import data
    rows = {r["id"]: r for r in data.load(sys.argv[1])}
    out = run(rows[sys.argv[2]], sys.argv[3] if len(sys.argv) > 3 else "panel_disc")
    print(json.dumps(out, indent=1)[:6000])
