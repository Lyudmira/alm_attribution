"""Text normalization, heading removal and budgeted selection of paragraphs."""

import re
import unicodedata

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


HAN = "㐀-䶿一-鿿豈-﫿"
# 著 used for the particle 着 in older and traditional texts; these words keep 著
ZHU_WORDS = re.compile("著(?=[名作者述称录书])|(?<=[原名巨专论编译合显卓昭土撰遗])著")
HALF_TO_FULL = {",": "，", ";": "；", ":": "：", "?": "？", "!": "！", "(": "（", ")": "）"}
ZH_RULES = [
    (re.compile("[⼀-⿟⺀-⻿]"), lambda m: unicodedata.normalize("NFKC", m.group(0))),  # radicals used as characters
    (re.compile("(?:[—―─⸺⸻]{2,}|-{2,})"), "——"),         # every long-dash form -> ——
    (re.compile(r"(?:…+|\.{3,}|。{3,})"), "……"),                             # every ellipsis form -> ……
    (re.compile(f"(?<=[{HAN}])[,;:?!()]|[,;:?!()](?=[{HAN}])"), lambda m: HALF_TO_FULL[m.group(0)]),
    (re.compile(f"(?<=[{HAN}，。；：？！、）\"'])[ 　\t]+|[ 　\t]+(?=[{HAN}，。；：？！、（\"'])"), ""),  # spaces around Chinese
]


def normalize_zh(text):
    from opencc import OpenCC
    text = OpenCC("t2s").convert(text)
    text = text.translate({ord(c): None for c in INVISIBLE})
    text = text.translate({ord(c): " " for c in SPECIAL_SPACES})
    text = text.translate({ord(c): '"' for c in DOUBLE_QUOTES + "「」"})
    text = text.translate({ord(c): "'" for c in SINGLE_QUOTES + "『』"})
    # Keep 著 only in words like 著名 and 原著; everywhere else it is the particle 着
    keep = ""
    text = ZHU_WORDS.sub(keep, text).replace("著", "着").replace(keep, "著")
    for pattern, repl in ZH_RULES:
        text = pattern.sub(repl, text)
    return text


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
    elif mode == "zh":
        text = normalize_zh(text)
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
CJK_CHAPTER = re.compile(r"^第[0-9０-９一二三四五六七八九十百千零〇两]+[章回节卷部篇]|^[（(]?[一二三四五六七八九十百]+[)）]?[、.．]?$|^[（(]\d+[)）]$")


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
    Works are served from shortest to longest and each quota is recomputed from what is left, so what
    a short work cannot use, or a chapter end overshoots, passes on to the longer works."""
    sizes = [select(paras)[1] for paras in works]
    kept_by_work, details = [None] * len(works), [0] * len(works)
    left = total
    for n, i in enumerate(sorted(range(len(works)), key=sizes.__getitem__)):
        quota = min(per_work, left / (len(works) - n))
        kept_by_work[i], details[i] = select(works[i], quota, tolerance)
        left -= details[i]
    return [p for kept in kept_by_work for p in kept], details
