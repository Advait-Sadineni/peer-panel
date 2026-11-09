# peer-panel

Does a panel of specialised reviewer agents that argue with each other review papers better than one reviewer? Measured against the real ICLR 2025 decisions and human ratings.

CMPSC 448 final project, Penn State, Fall 2026. Advait Sadineni.

## What it does

Four reviewer agents each read a submission through one lens (novelty, methodology, experimental rigor, clarity), write a structured review with a 1–10 score, then read each other's reviews and may revise their score with a stated reason. An area-chair agent reads everything and decides Accept or Reject with a meta-review. Five conditions share the same code:

| condition | what runs | calls/paper |
|---|---|---|
| `single` | one generalist reviewer | 1 |
| `single_x4` | four generalist samples (T=0.7), averaged: same budget as the panel, no specialisation | 4 |
| `panel` | four specialists, averaged, no discussion | 4 |
| `panel_disc` | specialists + discussion round + area chair (the full system) | 9 |
| `panel_fast` | `panel_disc` that skips the discussion when the four scores already agree within one point | 5–9 |

Evaluation set: 300 ICLR 2025 submissions with full text, the venue's real decision and the mean human reviewer rating (from two public Hugging Face datasets, see `data.py`). Metrics: accuracy and macro-F1 against the decision, AUROC of the score, Spearman correlation with the human rating, tokens per paper. Paired bootstrap CIs on every gain over `single`.

Models: NVIDIA's free OpenAI-compatible endpoint (`nvidia/nemotron-3.5-lightning-30b-a3b`). No paid API.

## Run it

```
set NVIDIA_API_KEY=...
python data.py --fetch           # downloads the datasets, builds data/papers.jsonl (300) and data/abstracts.jsonl (400)
python run.py                    # all conditions, resumable, ~3 h at 38 requests/min
python evaluate.py               # results/papers/results.md + fig1..fig4
python demo.py 06ZvHHBR0i        # live transcript of the panel on one paper
python demo.py some_paper.pdf    # or any PDF
python -m pytest tests -q        # offline tests
```

## Layout

```
llm.py        chat client with model-id resolution, retries, reasoning-model fallback
data.py       dataset build (join, clean, truncate, balanced abstract sample)
panel.py      the agents and the five conditions (pure functions; chat() injected)
run.py        cached, threaded, rate-limited batch runner -> runs/<set>/<condition>/<id>.json
evaluate.py   metrics, bootstrap CIs, figures -> results/<set>/
demo.py       narrated single-paper run for the in-person demo
report/       the project report (HTML -> PDF)
```

## Limits

ICLR 2025 reviews were public before these models' training data was collected, so agreement with the venue is not proof that the agents can review unseen work. Paper text is cut at 40k characters (appendices are dropped). The human rating is a mean of 3–5 noisy reviewers, which bounds the achievable correlation.
