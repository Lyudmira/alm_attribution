"""
Step 3: attribute every test text to the author whose model gives it the lowest mean per-token
cross-entropy (the ALMs decision rule). For each test text, every author is represented by a
model that never saw the text's source work.

Writes <results>/scores.csv (every loss), attribution.csv (one row per text and window) and
report.txt (tables and a summary per label).

Usage: python attribute.py <work dir> <results dir>
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def mean_loss(model, ids, window):
    batch = max(1, 16384 // window)   # bounds the memory of one batch of logits
    total, n = 0.0, 0
    chunks = [ids[i:i + window] for i in range(0, len(ids), window)]
    full = [c for c in chunks if len(c) == window]
    rest = [c for c in chunks if 1 < len(c) < window]
    for i in range(0, len(full), batch):
        x = torch.tensor(full[i:i + batch], device=model.device)
        predicted = x.size(0) * (window - 1)       # each sequence predicts all tokens but its first
        total += model(input_ids=x, labels=x).loss.item() * predicted
        n += predicted
    for c in rest:
        x = torch.tensor([c], device=model.device)
        total += model(input_ids=x, labels=x).loss.item() * (len(c) - 1)
        n += len(c) - 1
    return total / n


def main(work_dir, results_dir):
    work_dir, results_dir = Path(work_dir), Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    plan = json.loads((work_dir / "plan.json").read_text(encoding="utf-8"))
    cfg, evals = plan["config"], plan["evals"]
    jobs = {j["job"] for j in plan["jobs"]}
    authors = sorted({j["author"] for j in plan["jobs"]})

    def model_for(author, fold):
        job = f"{author}~fold{fold}"
        return job if job in jobs else author

    needed = defaultdict(list)                         # model -> evals it must score
    for e in evals:
        for a in authors:
            needed[model_for(a, e["fold"])].append(e)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for job, todo in sorted(needed.items()):
        path = work_dir / "models" / job
        if not (path / "DONE").exists():
            sys.exit(f"Model {job} is not trained yet")
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
        for e in todo:
            ids = tokenizer((work_dir / "eval" / e["eval_file"]).read_text(encoding="utf-8"), add_special_tokens=False)["input_ids"]
            ids = ids[: cfg["max_eval_tokens"]] if cfg["max_eval_tokens"] else ids
            for w in cfg["windows"]:
                rows.append({**{k: e[k] for k in ("test_file", "label", "work", "fold")}, "author": job.split("~")[0],
                             "model": job, "window": w, "tokens": len(ids), "loss": mean_loss(model, ids, w)})
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    scores = pd.DataFrame(rows)
    scores.to_csv(results_dir / "scores.csv", index=False)

    attributions, report = [], []
    for w in cfg["windows"]:
        report.append(f"=== window {w} tokens: mean cross-entropy per author (lower = more like that author) ===")
        report.append(f"{'test text':48s} " + " ".join(f"{a[:10]:>10s}" for a in authors) + "  -> attributed (margin over 2nd)")
        for e in evals:
            s = scores[(scores.test_file == e["test_file"]) & (scores.window == w)].set_index("author")["loss"]
            ranked = s.sort_values()
            best, second = ranked.index[0], ranked.index[1]
            margin = ranked.iloc[1] - ranked.iloc[0]
            correct = (best == e["label"]) if e["label"] in authors else None
            attributions.append({"test_file": e["test_file"], "label": e["label"], "window": w, "attributed": best,
                                 "runner_up": second, "margin": margin, "correct": correct})
            mark = "" if correct is None else ("  ok" if correct else "  WRONG")
            report.append(f"{e['test_file'][:48]:48s} " + " ".join(f"{s[a]:10.3f}" for a in authors)
                          + f"  -> {best} (+{margin:.3f}){mark}")
        report.append("\nsummary by label:")
        for label in sorted({e["label"] for e in evals}):
            got = Counter(a["attributed"] for a in attributions if a["window"] == w and a["label"] == label)
            line = f"  {label or '(no label)':24s} " + ", ".join(f"{a}: {n}" for a, n in got.most_common())
            if label in authors:
                line += f"   accuracy {got[label]}/{sum(got.values())}"
            report.append(line)
        report.append("")
    pd.DataFrame(attributions).to_csv(results_dir / "attribution.csv", index=False)
    (results_dir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
