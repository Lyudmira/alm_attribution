# Recorded runs

Each folder holds one run on an RTX 5090: `report.txt`, `attribution.csv`, `scores.csv` (results),
`plan.json` (full configuration, folds, jobs), `fingerprint.txt`, `models/<job>.eval_losses.json` and
`models/<job>.log` (evaluation loss per epoch or step, training log or where a reused model came from),
`run.log`, `monitor.csv` (GPU and CPU samples, where recorded) and `environment.txt` (data, command,
times, versions, which models were trained and which reused). Trained models are not included.

A model is reused only when its training text is byte-identical and the settings are the same, so a
reused model is the model that run would have trained.

## Candidate-author experiments

The `_t<k>` runs score the same test texts (all originals plus every translator's texts) with only
some translators among the candidate authors. Each is rebuilt with `src/subset.py`; the command is in
its `environment.txt`.

| run | candidate translators | data |
|---|---|---|
| `a2_t0_rtx5090` | none | `template_a2`, 5 novelists |
| `a2_t1_rtx5090` | claude | |
| `a2_t2_rtx5090` | claude, minimax | |
| `a2_t2n_rtx5090` | claude, nemotron | |
| `a2_t3_rtx5090` | claude, minimax, nemotron | all of `template_a2` |
| `b2_t0_rtx5090` | none | `template_b2`, 6 Chinese authors |
| `b2_t1_rtx5090` | claude | |
| `b2_t2_rtx5090` | claude, minimax | |
| `b2_t2n_rtx5090` | claude, nemotron | |
| `b2_t3_rtx5090` | claude, minimax, nemotron | all of `template_b2` (`"total_updates": 100`) |

Texts attributed to their own author, at the 128 / 1024-token windows (originals: 6 per run;
each translator: 11 texts; – means that translator is not a candidate):

| run | originals | claude | minimax | nemotron |
|---|---|---|---|---|
| a2_t0 | 6 / 6 | – | – | – |
| a2_t1 | 6 / 6 | 8 / 9 | – | – |
| a2_t2 | 6 / 6 | 8 / 8 | 4 / 7 | – |
| a2_t2n | 6 / 6 | 7 / 8 | – | 9 / 11 |
| a2_t3 | 6 / 6 | 7 / 8 | 0 / 3 | 9 / 11 |
| b2_t0 | 6 / 6 | – | – | – |
| b2_t1 | 6 / 6 | 6 / 9 | – | – |
| b2_t2 | 6 / 6 | 2 / 4 | 7 / 7 | – |
| b2_t2n | 6 / 6 | 1 / 6 | – | 9 / 11 |
| b2_t3 | 6 / 6 | 1 / 4 | 5 / 6 | 9 / 11 |

A translator's texts are drawn to whichever translators are candidates: with only `claude`, most of the
other two translators' texts go to `claude`; in B2, `minimax` draws most of `nemotron`'s texts and half
of `claude`'s. `nemotron`'s texts are recognised whenever it is a candidate.

## Other runs

| run | note |
|---|---|
| `template_a1_rtx5090` | `template_a1`, before the change to `select_budget`; 15/17 at both windows |
| `template_a2_minimax_rtx5090` | `template_a2` with claude and minimax, 28 test texts (no nemotron texts yet); same models and scores as `a2_t2_rtx5090` |
| `b2_u200_overfit_rtx5090` | `template_b2` with claude and nemotron and `"total_updates": 200`. Every update uses 512 blocks and each corpus has about 510, so the corpus is seen about 200 times (A2: about 100). Evaluation loss reaches its minimum after 40-80 passes and rises by 0.13-0.30 by the end; the translator models end above their first evaluation (after 4 updates). With `"total_updates": 100` (`b2_t3_rtx5090`) the rise is at most 0.016. |
