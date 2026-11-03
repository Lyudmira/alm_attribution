"""Configuration, file conventions and model loading shared by all steps."""

import json
from pathlib import Path

DEFAULTS = {
    # text selection
    "normalize": "en",              # "en"/"zh": unify typography of English/Chinese text (zh also converts to simplified); "none": as is
    "strip_markdown": True,         # remove Markdown headings, rules, bold/italic markers
    "max_words_per_work": 30000,    # take the first N words of each work, extended to the end of its chapter
    "max_words_per_author": 90000,  # total per author model, shared evenly across its works
    "chapter_tolerance": 0.2,       # cut at the paragraph end if no heading follows within this fraction
    # leakage control
    "folds": 3,                     # number of folds over test source works, or "loo" for one per work
    # training (ALMs settings)
    "base_model": "gpt2",
    "epochs": 100,
    "total_updates": None,          # same number of optimizer updates for every model, each on a full
                                    # batch_size x gradient_accumulation_steps blocks; overrides epochs
    "block_size": 128,
    "learning_rate": 2e-5,
    "weight_decay": 0.01,
    "batch_size": 8,
    "gradient_accumulation_steps": 64,
    "eval_fraction": 0.2,
    "seed": 0,
    # attribution
    "windows": [128, 1024],
    "max_eval_tokens": 40000,       # score only the first N tokens of each test text (null: all)
}


def load_config(data_dir):
    config = dict(DEFAULTS)
    path = Path(data_dir) / "config.json"
    if path.exists():
        user = json.loads(path.read_text(encoding="utf-8"))
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown keys in {path}: {sorted(unknown)}")
        config.update(user)
    return config


def source_work(path):
    """Source-work id of a text file: its name up to the first dot (x.txt, x.rt.txt -> x)."""
    return Path(path).name.split(".", 1)[0]


def from_pretrained_cached(cls, name, **kwargs):
    """Load from the local Hugging Face cache without contacting the Hub; download only if not cached."""
    try:
        return cls.from_pretrained(name, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(name, **kwargs)


# Characters that some vocabularies (e.g. character-level BERT vocabularies used by Chinese GPT-2
# models) map to the unknown token although they carry style: punctuation such as “ ” — …,
# symbols and Latin letters. Byte-level tokenizers such as GPT-2's have no unknown token.
EXTRA_CHAR_RANGES = [(0x21, 0x7E), (0xA1, 0xFF), (0x2010, 0x205E), (0x3001, 0x303F), (0xFF01, 0xFF65)]


def load_tokenizer(name):
    from transformers import AddedToken, AutoTokenizer
    tokenizer = from_pretrained_cached(AutoTokenizer, name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    unk = tokenizer.unk_token_id
    encode = lambda s: tokenizer(s, add_special_tokens=False)["input_ids"]
    missing = [chr(c) for a, b in EXTRA_CHAR_RANGES for c in range(a, b + 1) if encode(chr(c)) == [unk]]
    if encode("a\nb") == encode("a b"):          # line breaks are dropped by this tokenizer
        missing.insert(0, "\n")
    if missing:                                  # byte-level tokenizers such as GPT-2's lose nothing
        tokenizer.add_tokens([AddedToken(ch, normalized=False) for ch in missing])
    tokenizer.model_max_length = int(1e9)
    return tokenizer
