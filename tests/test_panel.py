"""Tests for the panel logic. No network: chat() is a stub that returns canned JSON.

Run:  python -m pytest tests -q
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel  # noqa: E402

PAPER = {"id": "x", "title": "T", "abstract": "A", "text": "# T\n\nbody", "label": 1, "human_mean": 6.0}


class Stub:
    """Stands in for llm.chat: returns the next canned reply and records every call's system prompt."""
    def __init__(self, replies):
        self.replies, self.systems = list(replies), []

    def __call__(self, messages, **kw):
        self.systems.append(messages[0]["content"])
        return self.replies.pop(0), {"prompt_tokens": 10, "completion_tokens": 5}


def rev(score, decision="Accept"):
    return f'{{"summary": "s", "strengths": ["a"], "weaknesses": ["b"], "score": {score}, "confidence": 3, "decision": "{decision}"}}'


def test_parse_tolerates_prose_and_clamps():
    d = panel.parse('Sure! Here it is:\n{"score": 14, "decision": "accept", "summary": "ok"}\nDone.')
    assert d["score"] == 10 and d["decision"] == "Accept"
    assert panel.parse("no json here") is None
    assert panel.parse('{"score": "bad", "decision": "Reject",}')["score"] == 5     # trailing comma + bad score


def test_parse_recovers_score_from_truncated_json():
    d = panel.parse('```json\n{"score": 8, "confidence": 4, "decision": "Accept", "summary": "The paper proposes a long thing that gets cut off he')
    assert d["score"] == 8 and d["decision"] == "Accept" and d["truncated"] is True and d["strengths"] == []
    assert panel.parse('{"summary": "cut before the score') is None


def test_single_uses_generalist_and_one_call():
    chat = Stub([rev(8)])
    out = panel.run(PAPER, "single", chat=chat)
    assert out["score"] == 8 and out["decision"] == "Accept" and out["usage"]["calls"] == 1
    assert "full reviewer" in chat.systems[0]


def test_panel_disc_runs_four_reviews_four_discussions_one_chair():
    chat = Stub([rev(8), rev(3, "Reject"), rev(6), rev(5, "Reject"),
                 *['{"score": %d, "confidence": 3, "changed": false, "reason": "r", "decision": "Reject"}' % s for s in (6, 3, 5, 5)],
                 '{"meta_review": "m", "score": 4, "decision": "Reject"}'])
    out = panel.run(PAPER, "panel_disc", chat=chat)
    assert out["usage"]["calls"] == 9 and out["decision"] == "Reject" and out["score"] == 4
    assert [r["role"] for r in out["trace"]["reviews"]] == ["novelty", "methodology", "experiments", "clarity"]
    assert out["trace"]["discussion_skipped"] is False
    assert "area chair" in chat.systems[-1]


def test_review_missing_weaknesses_does_not_crash_the_discussion():
    chat = Stub(['{"score": 8, "confidence": 4, "decision": "Accept", "summary": "s", "strengths": ["a"]}',   # no weaknesses key (seen live on E4Fk3YuG56)
                 '{"score": 5, "decision": "Reject", "weaknesses": null}', rev(8), rev(8),
                 *['{"score": 8, "changed": false, "reason": "r", "decision": "Accept"}'] * 4,
                 '{"meta_review": "m", "score": 8, "decision": "Accept"}'])
    out = panel.run(PAPER, "panel_disc", chat=chat)
    assert out["usage"]["calls"] == 9 and out["decision"] == "Accept"
    assert [r["weaknesses"] for r in out["trace"]["reviews"][:2]] == [[], []] and out["trace"]["reviews"][1]["summary"] == ""


def test_panel_fast_skips_discussion_when_scores_agree():
    chat = Stub([rev(6), rev(6), rev(7), rev(6), '{"meta_review": "m", "score": 6, "decision": "Accept"}'])
    out = panel.run(PAPER, "panel_fast", chat=chat)
    assert out["trace"]["discussion_skipped"] is True and out["usage"]["calls"] == 5


def test_unparsed_reply_retries_once_then_defaults():
    chat = Stub(["garbage", "still garbage"])
    out = panel.run(PAPER, "single", chat=chat)
    assert out["usage"]["calls"] == 2 and out["usage"]["unparsed"] == 1 and out["score"] == 5


def test_panel_majority_vote_tie_breaks_on_mean():
    chat = Stub([rev(8), rev(8), rev(3, "Reject"), rev(3, "Reject")])
    out = panel.run(PAPER, "panel", chat=chat)
    assert out["score"] == 5.5 and out["decision"] == "Reject"
