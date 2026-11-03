"""
Step 1: read a data folder, normalize the texts, plan the author models and write their training
texts and the evaluation texts.

Data folder:
  config.json                optional, overrides common.DEFAULTS
  authors/<author>/*.txt     training texts, one file per work
  test/<label>/*.txt         texts to attribute; <label> is an author name to score accuracy, or anything else

Leakage control: a file's source work is its name up to the first dot. No model used to judge a
test text is trained on any text of that text's source work. Test source works are split into
folds; an author whose training texts include test source works gets one model per affected fold
(trained without that fold's works) in addition to, where still needed, a model on all its texts.

Usage: python prepare.py <data dir> <work dir>
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from common import load_config, source_work
from text import normalize, select, select_budget


def fingerprint(data_dir, config):
    h = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for p in sorted(data_dir.rglob("*.txt")):
        h.update(str(p.relative_to(data_dir)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def main(data_dir, work_dir):
    data_dir, work_dir = Path(data_dir), Path(work_dir)
    config = load_config(data_dir)
    fp = fingerprint(data_dir, config)
    fp_file = work_dir / "fingerprint.txt"
    if fp_file.exists():
        if fp_file.read_text().strip() == fp:
            print(f"Inputs unchanged since the last run; keeping {work_dir}")
            return
        trained = list((work_dir / "models").glob("*/DONE")) if (work_dir / "models").exists() else []
        if trained and os.environ.get("FORCE") != "1":
            sys.exit(f"Data or config changed but {work_dir} already has {len(trained)} trained models. "
                     f"Use another output folder, or set FORCE=1 to delete them and start over.")
        shutil.rmtree(work_dir)

    norm = lambda p: normalize(p.read_text(encoding="utf-8"), config["normalize"], config["strip_markdown"])
    authors = {d.name: sorted(d.glob("*.txt")) for d in sorted((data_dir / "authors").iterdir()) if d.is_dir()}
    authors = {a: files for a, files in authors.items() if files}
    tests = sorted((data_dir / "test").rglob("*.txt"))
    if len(authors) < 2 or not tests:
        sys.exit("Need at least two folders with .txt files under authors/ and at least one .txt file under test/")

    test_works = sorted({source_work(p) for p in tests})
    k = len(test_works) if config["folds"] == "loo" else max(1, min(int(config["folds"]), len(test_works)))
    fold_of = {w: i % k + 1 for i, w in enumerate(test_works)}

    jobs = []
    for author, files in authors.items():
        conflict_folds = sorted({fold_of[source_work(f)] for f in files if source_work(f) in fold_of})
        variants = [(f"{author}~fold{f}", f) for f in conflict_folds]
        if len(conflict_folds) < k:
            variants.insert(0, (author, None))       # some folds need a model that saw all texts
        for job, fold in variants:
            use = [f for f in files if fold is None or fold_of.get(source_work(f)) != fold]
            if not use:
                sys.exit(f"Author {author} has no training text left once fold {fold} is excluded")
            paras, words = select_budget([norm(f) for f in use], config["max_words_per_work"],
                                         config["max_words_per_author"], config["chapter_tolerance"])
            (work_dir / "train").mkdir(parents=True, exist_ok=True)
            (work_dir / "train" / f"{job}.txt").write_text("\n\n".join(paras) + "\n", encoding="utf-8")
            jobs.append({"job": job, "author": author, "fold": fold, "words": sum(words),
                         "works": {f.name: w for f, w in zip(use, words)}})
            print(f"{job:30s} {sum(words):7d} words from {len(use)} works")

    evals = []
    (work_dir / "eval").mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(tests):
        paras, words = select(norm(p))
        rel = p.relative_to(data_dir / "test")
        label = rel.parts[0] if len(rel.parts) > 1 else ""
        name = f"{i:03d}_{p.name}"
        (work_dir / "eval" / name).write_text("\n\n".join(paras) + "\n", encoding="utf-8")
        evals.append({"eval_file": name, "test_file": rel.as_posix(), "label": label,
                      "work": source_work(p), "fold": fold_of[source_work(p)], "words": words})

    (work_dir / "plan.json").write_text(json.dumps(
        {"config": config, "folds": fold_of, "jobs": jobs, "evals": evals}, indent=1, ensure_ascii=False), encoding="utf-8")
    fp_file.write_text(fp)
    print(f"{len(jobs)} author models to train, {len(evals)} test texts, {k} folds over {len(test_works)} test works")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
