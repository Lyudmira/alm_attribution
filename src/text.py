"""Text normalization, heading removal and budgeted selection of paragraphs."""

import re

# ---------- normalization ----------

MARKDOWN = [
    (re.compile(r"^#{1,6}[ \t]+", re.M), ""),                                     # headings
    (re.compile(r"^[ \t]*(?:-{3,}|\*{3,}|_{3,})[ \t]*$", re.M), ""),              # horizontal rules
    (re.compile(r"\*\*(?=\S)(.+?)(?<=\S)\*\*"), r"\1"),                           # bold
    (re.compile(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])"), r"\1"),            # italic
]

INVISIBLE = "⁠﻿​‌‍­"
SPECIAL_SPACES = "      "
DOUBLE_QUOTES = "“”„‟″"
SINGLE_QUOTES = "‘’‚‛′"

EN_RULES = [
    (re.compile(r"(?<=[0-9])–(?=[0-9])"), "-"),                              # 1880–1890 -> 1880-1890
    (re.compile(r" *(?:-{2,}|[—―⸺⸻]+|–) *"), "—"),   # every dash form -> —, no spaces
    (re.compile("[‑‒]"), "-"),                                          # non-breaking / figure hyphen
    (re.compile(r"\.(?: \.){2,}"), lambda m: "." * m.group(0).count(".")),        # ". . ." -> "..."
    (re.compile("…"), "..."),
    (re.compile(r"(?<!\w)_(?=[^\s_])([^_\n]*?[^\s_])_(?!\w)"), r"\1"),            # _italic_ markers
    (re.compile(r"[ ]+(?=\.\.\.)"), ""),                                          # "word ..." -> "word..."
    (re.compile(r'(?:^|(?<=\s))" (?=\')', re.M), '"'),                            # space inside nested quotes
]


def normalize(text, mode="en", strip_markdown=True):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if strip_markdown:
        for pattern, repl in MARKDOWN:
            text = pattern.sub(repl, text)
    if mode == "en":
        text = text.translate({ord(c): None for c in INVISIBLE})
        text = text.translate({ord(c): " " for c in SPECIAL_SPACES})
        text = text.translate({ord(c): '"' for c in DOUBLE_QUOTES})
        text = text.translate({ord(c): "'" for c in SINGLE_QUOTES})
        for pattern, repl in EN_RULES:
            text = pattern.sub(repl, text)
    elif mode != "none":
        raise ValueError(f"Unknown normalize mode: {mode}")
    # One paragraph per block, blocks separated by one blank line; lines inside a block (verse) kept
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]
    blocks, current = [], []
    for line in lines + [""]:
        if line:
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    return blocks


# ---------- headings ----------

NUMBER = re.compile(r"^(?:(?:CHAPTER|Chapter|chapter)\s+)?[IVXLC\d]+\.?$")
WORD_CHAPTER = re.compile(r"^(?:CHAPTER|Chapter)\s+[A-Z][a-z]+(?:-[a-z]+)?$")        # "Chapter One"
DIVISION = re.compile(r"^(?:BOOK|Book|PART|Part)\s+[IVXLC\d]+\.?$|^(?:Prologue|Epilogue|PROLOGUE|EPILOGUE)$")
CJK_CHAPTER = re.compile(r"^第[0-9０-９一二三四五六七八九十百千零〇两]+[章回节卷部篇]")


def _title_like(p):
    return len(p) < 80 and p[0] not in "\"'—“‘「" and not p.rstrip().endswith(
        (".", "!", "?", '"', "'", ":", ";", ",", "—", "。", "！", "？", "”", "’", "：", "；", "，"))


def heading_flags(paras):
    """True for chapter numbers, Book/Part lines, all-caps titles, and titles right after a heading or at the start."""
    flags = [False] * len(paras)
    for i, p in enumerate(paras):
        if NUMBER.match(p) or WORD_CHAPTER.match(p) or DIVISION.match(p) or CJK_CHAPTER.match(p):
            flags[i] = True
        elif p.isupper() and len(p) < 60 and _title_like(p):
            flags[i] = True
        elif (i == 0 or flags[i - 1]) and _title_like(p):
            flags[i] = True
    return flags


CJK = re.compile("[㐀-䶿一-鿿豈-﫿]")


def word_count(p):
    """Whitespace-separated words; for mainly CJK text, the number of CJK characters."""
    cjk = len(CJK.findall(p))
    return cjk if cjk > len(p) * 0.3 else len(p.split())


def select(paras, quota=None, tolerance=0.2):
    """Paragraphs without headings; after `quota` words stop at the next heading, or at a
    paragraph end once `quota * (1 + tolerance)` is reached."""
    kept, words = [], 0
    for p, heading in zip(paras, heading_flags(paras)):
        if quota is not None and words >= quota and (heading or words >= quota * (1 + tolerance)):
            break
        if not heading:
            kept.append(p)
            words += word_count(p)
    return kept, words


def select_budget(works, per_work, total, tolerance=0.2):
    """Draw up to `total` words evenly from `works` (lists of paragraphs), at most `per_work` each.
    Each work's quota is recomputed from what is left, so overshoot in one work is absorbed by the next."""
    out, details, left = [], [], total
    for i, paras in enumerate(works):
        quota = min(per_work, left / (len(works) - i))
        kept, words = select(paras, quota, tolerance)
        out.extend(kept)
        details.append(words)
        left -= words
    return out, details
