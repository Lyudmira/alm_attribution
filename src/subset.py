"""
Build a data folder that keeps only some candidate authors of another one, for experiments that vary
the set of candidates (e.g. with zero, one or two of the translator authors). The test folder and
config.json are copied unchanged, so every variant scores the same test texts with the same settings;
models of authors with identical training texts can then be reused between variants.

Usage: python subset.py <data folder> <new data folder> [author ...]
  python src/subset.py template_a2 data/a2_t1 cather hemingway james twain wharton claude
"""

import shutil
import sys
from pathlib import Path


def main(src, dest, authors):
    src, dest = Path(src), Path(dest)
    known = sorted(p.name for p in (src / "authors").iterdir() if p.is_dir())
    unknown = [a for a in authors if a not in known]
    if unknown:
        sys.exit(f"Not authors of {src}: {', '.join(unknown)} (available: {', '.join(known)})")
    if dest.exists():
        sys.exit(f"{dest} already exists")
    shutil.copytree(src / "test", dest / "test")
    for author in authors:
        shutil.copytree(src / "authors" / author, dest / "authors" / author)
    if (src / "config.json").exists():
        shutil.copy2(src / "config.json", dest / "config.json")
    print(f"{dest}: {len(authors)} of {len(known)} authors ({', '.join(authors)}), test folder unchanged")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
