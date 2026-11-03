"""
Step 2: train one authorial language model per planned job (ALMs; Huang, Murakami & Grieve,
PLOS One 2025): the base model is further trained on the author's text, split 80/20 at random
into training and evaluation paragraphs and concatenated into fixed-size blocks.

A model is finished when <work>/models/<job>/DONE exists; finished models are skipped, so an
interrupted run resumes where it stopped.

Usage: python train.py <work dir>
"""

import json
import math
import random
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments

from common import from_pretrained_cached, load_tokenizer


def blocks(tokenizer, paras, size):
    ids = [t for p in paras for t in tokenizer(p, add_special_tokens=False)["input_ids"]]
    return [{"input_ids": ids[i:i + size]} for i in range(0, len(ids) - size + 1, size)]


class Repeated(torch.utils.data.Dataset):
    """Blocks repeated evenly up to `length` items, so that every optimizer update is a full one."""

    def __init__(self, items, length):
        self.items, self.length = items, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.items[i % len(self.items)]


def train_job(job, work_dir, cfg):
    out = work_dir / "models" / job
    if (out / "DONE").exists():
        print(f"[{job}] already trained, skipping", flush=True)
        return
    if out.exists():
        shutil.rmtree(out)                       # leftover of an interrupted run
    paras = [p for p in (work_dir / "train" / f"{job}.txt").read_text(encoding="utf-8").split("\n\n") if p.strip()]
    random.Random(cfg["seed"]).shuffle(paras)
    n_eval = max(1, round(len(paras) * cfg["eval_fraction"]))
    tokenizer = load_tokenizer(cfg["base_model"])
    train_set = blocks(tokenizer, paras[n_eval:], cfg["block_size"])
    eval_set = blocks(tokenizer, paras[:n_eval], cfg["block_size"])
    model = from_pretrained_cached(AutoModelForCausalLM, cfg["base_model"])
    if model.get_input_embeddings().num_embeddings < len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    print(f"[{job}] {len(paras)} paragraphs, {len(train_set)} training blocks, {len(eval_set)} evaluation blocks", flush=True)
    updates = cfg["total_updates"]
    if updates:   # same updates and same number of blocks seen for every model, whatever its corpus size
        accumulation = cfg["batch_size"] * cfg["gradient_accumulation_steps"]
        every = max(1, updates // 50)
        schedule = dict(num_train_epochs=1, eval_strategy="steps", eval_steps=every,
                        logging_strategy="steps", logging_steps=every)
        train_data = Repeated(train_set, updates * accumulation)
    else:
        schedule = dict(num_train_epochs=cfg["epochs"], eval_strategy="epoch", logging_strategy="epoch")
        train_data = train_set
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(
            output_dir=tmp, save_strategy="no", **schedule,
            learning_rate=cfg["learning_rate"], weight_decay=cfg["weight_decay"],
            per_device_train_batch_size=cfg["batch_size"], per_device_eval_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            fp16=torch.cuda.is_available(), report_to=[], seed=cfg["seed"], disable_tqdm=True)
        trainer = Trainer(model=model, args=args, train_dataset=train_data, eval_dataset=eval_set,
                          data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
                          processing_class=tokenizer)
        trainer.train()
        trainer.save_model(out)
        losses = [h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h]
    (out / "eval_losses.json").write_text(json.dumps({"training_blocks": len(train_set), "evaluation_blocks": len(eval_set),
                                                      "optimizer_steps": trainer.state.global_step,
                                                      "eval_loss_by_epoch": losses}, indent=1), encoding="utf-8")
    (out / "DONE").write_text("")
    print(f"[{job}] evaluation loss {losses[0]:.3f} -> {losses[-1]:.3f} (perplexity {math.exp(losses[-1]):.2f})", flush=True)
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(work_dir):
    work_dir = Path(work_dir)
    plan = json.loads((work_dir / "plan.json").read_text(encoding="utf-8"))
    for i, job in enumerate(plan["jobs"], 1):
        print(f"--- model {i}/{len(plan['jobs'])}", flush=True)
        train_job(job["job"], work_dir, plan["config"])


if __name__ == "__main__":
    main(sys.argv[1])
