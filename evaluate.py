"""Scores every condition against the real ICLR decisions and human ratings; writes tables and figures.

Reads runs/<set>/<condition>/*.json (from run.py) and, per condition, computes on the papers
that every condition finished: accuracy and macro-F1 of Accept/Reject against the venue
decision, AUROC of the score as an accept probability, Spearman correlation and MAE of the
score against the mean human rating, and cost (calls, tokens, unparsed replies, discussion
skips). Paired bootstrap (2,000 resamples, seed 448) gives a 95% CI on the accuracy and
Spearman gain of each condition over `single`. Figures go to results/<set>/fig*.png; the
tables to results/<set>/results.md and metrics.json.

Limits: 300 papers gives a CI of roughly +/-5 points on accuracy, so differences under
that are noise and the tables say so. The human rating is itself noisy (3-5 reviewers), so
Spearman is bounded well below 1 even for a perfect reviewer.

Run: python evaluate.py [--set papers|abstracts]
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

import panel

ROOT = Path(__file__).resolve().parent
SEED = 448


def load(set_name):
    """{condition: {paper_id: result}} for every condition folder under runs/<set>/."""
    out = {}
    for d in sorted((ROOT / "runs" / set_name).glob("*/")):
        if d.is_dir():
            out[d.name] = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in d.glob("*.json")}
    return out


def metrics(res, ids):
    """Metric dict for one condition over the given paper ids."""
    y = np.array([res[i]["label"] for i in ids])
    pred = np.array([res[i]["decision"] == "Accept" for i in ids]).astype(int)
    score = np.array([res[i]["score"] for i in ids], dtype=float)
    human = np.array([res[i]["human_mean"] for i in ids], dtype=float)
    u = [res[i]["usage"] for i in ids]
    skipped = [res[i]["trace"].get("discussion_skipped", False) for i in ids]
    return {"n": len(ids), "accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "accept_rate": pred.mean(), "auroc": roc_auc_score(y, score) if len(set(y)) > 1 else float("nan"),
            "spearman": spearmanr(score, human).correlation, "mae_vs_human": np.abs(score - human).mean(),
            "calls": np.mean([x["calls"] for x in u]), "prompt_tokens": np.mean([x["prompt_tokens"] for x in u]),
            "completion_tokens": np.mean([x["completion_tokens"] for x in u]),
            "unparsed": sum(x["unparsed"] for x in u), "discussion_skipped": float(np.mean(skipped))}


def bootstrap_gain(a, b, ids, stat, n=2000):
    """(mean gain, lo, hi): paired bootstrap of stat(b) - stat(a) over resampled paper ids."""
    rng = random.Random(SEED)
    gains = []
    for _ in range(n):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        gains.append(stat(b, s) - stat(a, s))
    gains.sort()
    return float(np.mean(gains)), gains[int(0.025 * n)], gains[int(0.975 * n)]


def acc(res, ids):
    return np.mean([(res[i]["decision"] == "Accept") == bool(res[i]["label"]) for i in ids])


def rho(res, ids):
    s = [res[i]["score"] for i in ids]
    h = [res[i]["human_mean"] for i in ids]
    return spearmanr(s, h).correlation if len(set(s)) > 1 else 0.0


def discussion_shifts(res, ids):
    """Per-reviewer score changes in the discussion round: list of (before, after, role)."""
    out = []
    for i in ids:
        t = res[i]["trace"]
        for r, d in zip(t.get("reviews", []), t.get("discussion", [])):
            out.append((r["score"], d["score"], r["role"]))
    return out


def figures(runs, ids, m, out):
    """Write fig1 (metrics per condition), fig2 (scores vs human), fig3 (cost vs accuracy), fig4 (discussion shifts)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conds = [c for c in panel.CONDITIONS if c in m]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(conds))
    for k, (key, lab) in enumerate([("accuracy", "accuracy"), ("macro_f1", "macro-F1"), ("auroc", "AUROC")]):
        ax.bar(x + (k - 1) * 0.26, [m[c][key] for c in conds], 0.26, label=lab)
    ax.set_xticks(x, conds)
    ax.set_ylim(0.4, 1.0)
    ax.axhline(max(m[c]["accept_rate"] for c in conds) * 0 + (1 - np.mean([runs[conds[0]][i]["label"] for i in ids])), ls="--", c="grey", lw=1, label="always Reject")
    ax.legend(ncol=4, fontsize=8)
    ax.set_title("Agreement with the real ICLR 2025 decision")
    fig.tight_layout(); fig.savefig(out / "fig1_metrics.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, c in zip(axes, ["single", "panel_disc"]):
        if c not in runs:
            continue
        h = [runs[c][i]["human_mean"] for i in ids]
        s = [runs[c][i]["score"] for i in ids]
        ax.scatter(h, np.array(s) + np.random.default_rng(SEED).uniform(-0.15, 0.15, len(s)), s=12, alpha=0.6)
        ax.set_title(f"{c}: Spearman {m[c]['spearman']:.2f}")
        ax.set_xlabel("mean human rating")
        ax.plot([1, 10], [1, 10], c="grey", lw=1, ls="--")
    axes[0].set_ylabel("system score")
    fig.tight_layout(); fig.savefig(out / "fig2_scores_vs_human.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for c in conds:
        tok = (m[c]["prompt_tokens"] + m[c]["completion_tokens"]) / 1000
        ax.scatter(tok, m[c]["accuracy"], s=50)
        ax.annotate(c, (tok, m[c]["accuracy"]), xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax.set_xlabel("tokens per paper (thousands)"); ax.set_ylabel("accuracy")
    ax.set_title("Cost against accuracy")
    fig.tight_layout(); fig.savefig(out / "fig3_cost_vs_accuracy.png", dpi=160); plt.close(fig)

    if "panel_disc" in runs:
        sh = discussion_shifts(runs["panel_disc"], ids)
        fig, ax = plt.subplots(figsize=(6, 4))
        d = [a - b for b, a, _ in sh]
        ax.hist(d, bins=np.arange(-5.5, 6.5, 1), color="tab:blue")
        ax.set_xlabel("score change after discussion (after - before)"); ax.set_ylabel("reviewer-paper pairs")
        changed = np.mean([x != 0 for x in d]) if d else 0
        ax.set_title(f"Discussion round: {changed:.0%} of reviewers changed their score")
        fig.tight_layout(); fig.savefig(out / "fig4_discussion_shifts.png", dpi=160); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="papers")
    args = ap.parse_args()
    runs = load(args.set)
    if not runs:
        raise SystemExit(f"no runs under runs/{args.set}")
    ids = sorted(set.intersection(*(set(r) for r in runs.values())))
    m = {c: metrics(r, ids) for c, r in runs.items()}
    gains = {}
    if "single" in runs:
        for c in runs:
            if c != "single":
                gains[c] = {"accuracy": bootstrap_gain(runs["single"], runs[c], ids, acc),
                            "spearman": bootstrap_gain(runs["single"], runs[c], ids, rho)}
    out = ROOT / "results" / args.set
    out.mkdir(parents=True, exist_ok=True)
    figures(runs, ids, m, out)
    base_rate = 1 - np.mean([runs[next(iter(runs))][i]["label"] for i in ids])
    lines = [f"# Results: {args.set} ({len(ids)} papers finished by every condition; always-Reject baseline = {base_rate:.3f})", "",
             "| condition | acc | macro-F1 | AUROC | Spearman vs human | MAE vs human | accept rate | calls | tokens/paper | unparsed | disc. skipped |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in [c for c in panel.CONDITIONS if c in m] + [c for c in m if c not in panel.CONDITIONS]:
        x = m[c]
        lines.append(f"| {c} | {x['accuracy']:.3f} | {x['macro_f1']:.3f} | {x['auroc']:.3f} | {x['spearman']:.3f} | {x['mae_vs_human']:.2f} | "
                     f"{x['accept_rate']:.2f} | {x['calls']:.1f} | {(x['prompt_tokens'] + x['completion_tokens']) / 1000:.1f}k | {x['unparsed']} | {x['discussion_skipped']:.0%} |")
    if gains:
        lines += ["", "## Paired bootstrap gain over `single` (95% CI, 2,000 resamples)", "", "| condition | accuracy gain | Spearman gain |", "|---|---|---|"]
        for c, g in gains.items():
            lines.append(f"| {c} | {g['accuracy'][0]:+.3f} [{g['accuracy'][1]:+.3f}, {g['accuracy'][2]:+.3f}] | "
                         f"{g['spearman'][0]:+.3f} [{g['spearman'][1]:+.3f}, {g['spearman'][2]:+.3f}] |")
    if "panel_disc" in runs:
        sh = discussion_shifts(runs["panel_disc"], ids)
        d = [a - b for b, a, _ in sh]
        up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
        lines += ["", f"Discussion round ({len(d)} reviewer-paper pairs): {up} raised, {down} lowered, {len(d) - up - down} kept; "
                      f"mean shift {np.mean(d) if d else 0:+.2f}."]
        for role in ("novelty", "methodology", "experiments", "clarity"):
            dd = [a - b for b, a, r in sh if r == role]
            if dd:
                lines.append(f"- {role}: changed {np.mean([x != 0 for x in dd]):.0%}, mean shift {np.mean(dd):+.2f}")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"metrics": m, "gains": gains, "n": len(ids)}, indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
