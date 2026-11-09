"""Builds the project report: report/report.html from the template plus live numbers, then report.pdf.

Reads results/papers/metrics.json and results/papers/results.md (from evaluate.py), fills the
{{...}} placeholders in report/template.html (metric values, the results table, the bootstrap
table, the discussion statistics), copies the four figures in as data URIs so the HTML is
self-contained, and prints it to PDF with headless Chrome (A4, background graphics on).

Limits: the prose in template.html was written against one run's numbers; if a re-run moves
a result across a claim ("the panel beats single by X"), the sentence must be re-read, the
placeholders only keep the digits honest. Needs Chrome at CHROME.

Run: python report/build.py
"""
import base64
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "papers"
HERE = Path(__file__).resolve().parent
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def data_uri(path):
    """PNG file -> data: URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def md_table(md_lines):
    """Markdown pipe-table lines -> HTML table."""
    rows = [l.strip().strip("|").split("|") for l in md_lines if l.startswith("|") and not re.match(r"^\|[-| ]+\|$", l.strip())]
    head, body = rows[0], rows[1:]
    h = "".join(f"<th>{c.strip()}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c.strip().replace('`', '')}</td>" for c in r) + "</tr>" for r in body)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def main():
    m = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
    md = (RES / "results.md").read_text(encoding="utf-8").splitlines()
    tables = []
    block = []
    for l in md + [""]:
        if l.startswith("|"):
            block.append(l)
        elif block:
            tables.append(md_table(block))
            block = []
    disc = [l for l in md if l.startswith("Discussion round") or l.startswith("- ")]
    html = (HERE / "template.html").read_text(encoding="utf-8")
    vals = {"n": m["n"], "results_table": tables[0], "gains_table": tables[1] if len(tables) > 1 else "",
            "discussion_lines": "<br>".join(disc)}
    for c, x in m["metrics"].items():
        for k, v in x.items():
            vals[f"{c}.{k}"] = f"{v:.3f}" if isinstance(v, float) and k not in ("calls", "prompt_tokens", "completion_tokens") else (f"{v:,.0f}" if isinstance(v, float) else v)
        vals[f"{c}.tokens_k"] = f"{(x['prompt_tokens'] + x['completion_tokens']) / 1000:.0f}"
        vals[f"{c}.acc_pct"] = f"{x['accuracy'] * 100:.1f}"
    for c, g in m["gains"].items():
        vals[f"{c}.gain_acc"] = f"{g['accuracy'][0] * 100:+.1f} points (95% CI {g['accuracy'][1] * 100:+.1f} to {g['accuracy'][2] * 100:+.1f})"
        vals[f"{c}.gain_rho"] = f"{g['spearman'][0]:+.3f} (95% CI {g['spearman'][1]:+.3f} to {g['spearman'][2]:+.3f})"
    for i in range(1, 5):
        p = next(RES.glob(f"fig{i}_*.png"), None)
        vals[f"fig{i}"] = data_uri(p) if p else ""
    missing = set(re.findall(r"\{\{([^}]+)\}\}", html)) - set(vals)
    if missing:
        raise ValueError(f"template placeholders with no value: {sorted(missing)!r}")
    html = re.sub(r"\{\{([^}]+)\}\}", lambda mm: str(vals[mm.group(1)]), html)
    out = HERE / "report.html"
    out.write_text(html, encoding="utf-8")
    pdf = HERE / "report.pdf"
    subprocess.run([str(CHROME), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out.resolve().as_uri()], check=True, capture_output=True, timeout=120)
    print(f"wrote {out} and {pdf} ({pdf.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
