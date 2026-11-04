# alm_attribution

Authorship attribution with authorial language models: one language model is trained per
candidate author, and each test text is attributed to the author whose model predicts it best
(lowest mean cross-entropy). The method follows Huang, Murakami & Grieve, "Attributing authorship
via the perplexity of authorial language models", PLOS One 2025; the code here is a standalone
implementation. The project does not know or care who the authors are: an author is a folder of
texts, written by a person or produced by a model.

## Run

```bash
bash run.sh template_a1                  # output: output/template_a1/
bash run.sh path/to/data [output dir]    # default output: output/<data folder name>/
nohup bash run.sh template_a2 > a2.log 2>&1 &
```

Bundled data folders (public-domain novels and a model's translations of them):

| folder | candidate authors | test texts | models |
|---|---|---|---|
| `template_a1` | 5 novelists, 3 works each; `claude`: English round-trip translations (en→zh→en) of 5 novels | the 5 originals, their round-trips, English translations (zh→en) of 6 Chinese works, 1 further novel | 11 (`"folds": "loo"`) |
| `template_a2` | same novelists; `claude`, `minimax` (MiniMax M3) and `nemotron` (Nemotron 3.5 Super VL): each model's round-trips plus its zh→en translations | the 5 originals, the three translators' round-trips and zh→en translations, 1 further novel | 14 (`"folds": 3`) |
| `template_b2` | 6 Chinese authors; `claude`, `minimax` (MiniMax M3) and `nemotron`: each model's Chinese round-trips (zh→en→zh) of 6 works plus Chinese translations (en→zh) of 5 novels; 70,000 characters per author model | the 6 originals, and the three translators' round-trips and en→zh translations | 15 (`"folds": 3`, `"normalize": "zh"`, Chinese GPT-2, `"total_updates": 100`) |

Each model takes roughly 10 minutes on a laptop RTX 3500 Ada.

Linux with a CUDA GPU and Python 3.10+. The first run creates `.venv` from `requirements.txt` and
downloads the base model once; later runs load it from the local cache without network access.
Re-running with unchanged inputs resumes: finished models are skipped. If the data or config
change, use a new output folder or set `FORCE=1` to start over.

## Data folder

```
<data>/
  config.json                 optional; any subset of the keys below
  authors/<author>/<work>.txt  training texts of each candidate author, one file per work
  test/<label>/<text>.txt      texts to attribute; if <label> is an author name, accuracy is reported
```

`template_a1/` and `template_a2/` are complete examples. Texts are UTF-8 plain text with paragraphs separated by blank
lines. Headings, Markdown and (with `"normalize": "en"`) typographic differences between
transcriptions are removed automatically; front matter such as title pages, prefaces and notes
should be removed beforehand.

**Source works and leakage.** A file's source work is its name up to the first dot:
`novel.txt`, `novel.rt.txt` and `novel.out.txt` all belong to `novel`. A test text is never
judged by a model trained on any text of its own source work. Test source works are split into
folds (`folds`); an author whose training texts include test source works gets a model per
affected fold, trained without that fold's works. For example, with an original in
`test/x/novel.txt` and a machine-translated version in `test/y/novel.rt.txt`, an author folder
may contain round-trip translations of *other* works named `<work>.rt.txt`, including
`novel.rt.txt` itself; it is excluded automatically wherever `novel` is judged.

## Settings (`config.json`, defaults in `src/common.py`)

| key | default | meaning |
|---|---|---|
| `normalize` | `"en"` | `"en"`: unify English typography (quotes, dashes, ellipses, italics markers, special spaces). `"zh"`: convert to simplified, 著 used as a particle to 着, one form of quotes, long dashes and ellipses, full-width punctuation, no spaces around Chinese. `"none"` keeps text as is |
| `strip_markdown` | `true` | remove Markdown headings, rules and emphasis markers |
| `max_words_per_work` | 30000 | first N words of each work, extended to the end of its chapter |
| `max_words_per_author` | 90000 | words per author model, shared evenly across its works; shorter works are served first and what they cannot use passes to longer ones |
| `chapter_tolerance` | 0.2 | without a following heading, cut at a paragraph end after N × 1.2 words |
| `folds` | 3 | folds over test source works, or `"loo"` (one per work) |
| `base_model` | `"gpt2"` | Hugging Face causal language model to fine-tune (e.g. a Chinese GPT-2 for Chinese) |
| `epochs`, `block_size`, `learning_rate`, `weight_decay`, `batch_size`, `gradient_accumulation_steps`, `eval_fraction`, `seed` | 100, 128, 2e-5, 0.01, 8, 64, 0.2, 0 | training, as in the ALMs paper |
| `total_updates` | `null` | if set, overrides `epochs`: every model gets exactly this many optimizer updates, each on a full `batch_size` × `gradient_accumulation_steps` blocks (the corpus repeats as needed). Without it the number of updates depends on corpus size (one per 512 blocks, rounded up, per epoch), and models with fewer updates score systematically lower losses on all texts, which biases attribution when corpora differ in size |
| `windows` | [128, 1024] | token windows used for scoring |
| `max_eval_tokens` | 40000 | score only the first N tokens of each test text (`null`: all) |

Words are whitespace-separated words, or characters for mainly Chinese/Japanese text. For
tokenizers with an unknown token (e.g. character-level BERT vocabularies), characters that would
map to it in the punctuation, symbol and Latin ranges, and line breaks, are added to the vocabulary.

## Output

`<output>/results/report.txt` (tables and a summary per label), `attribution.csv` (one row per
text and window: attributed author, runner-up, margin), `scores.csv` (every loss);
`<output>/work/` holds the plan, the selected training texts and the models.

## Steps

| file | step |
|---|---|
| `src/prepare.py` | read the data folder, normalize, plan models and folds, select training texts |
| `src/train.py` | train one model per author (and per affected fold) |
| `src/attribute.py` | score test texts and attribute them |
| `src/text.py`, `src/common.py` | normalization, heading removal, budgets; configuration and model loading |
| `src/subset.py` | copy a data folder keeping only some candidate authors (same test texts and config), for experiments that vary the candidates |

`TRAIN_WORKERS=N bash run.sh ...` trains N models at once on one GPU (default 1); small models such as
`gpt2` leave most of a large GPU idle when trained one at a time. Recorded runs are in `runs/` (see
`runs/README.md`).
