import os
import gc
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "stabilityai/stablelm-2-1_6b",
]

TASKS = ["SST2", "QQP", "MNLI", "AGNews", "BoolQ", "PIQA", "COLA"]
# TASKS = ["COLA"]

LR_CANDIDATES = [1e-5, 2e-5, 5e-5, 1e-4]

DATA_DIR     = "datasets"
RESULTS_DIR  = "lr_sweep_results"
TOKEN_CSV    = "token_analysis.csv"
BEST_LR_CSV  = "best_lr.csv"
os.makedirs(RESULTS_DIR, exist_ok=True)

EPOCHS       = 5
BATCH_SIZE   = 8
WARMUP_RATIO = 0.05

OPTIMIZER_KWARGS = dict(betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

LABEL_CANDIDATES = {
    "SST2":   ["positive", "negative"],
    "COLA":   ["acceptable", "unacceptable"],
    "QQP":    ["duplicate", "different"],
    "MNLI":   ["entailment", "neutral", "contradiction"],
    "AGNews": ["world", "sports", "business", "technology"],
    "BoolQ":  ["true", "false"],
    "PIQA":   ["first", "second"],
}

PROMPTS = {
    "SST2":   lambda row: f"Sentence: {row['Sample']}\nSentiment:",
    "COLA":   lambda row: f"Sentence: {row['Sample']}\nGrammaticality:",
    "QQP":    lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nRelationship:",
    "MNLI":   lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nRelationship:",
    "AGNews": lambda row: f"Article: {row['Sample']}\nTopic:",
    "BoolQ":  lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer:",
    "PIQA":   lambda row: f"Goal: {row['goal']}\nSolution 1: {row['sol1']}\nSolution 2: {row['sol2']}\nAnswer:",
}

class TaskDataset(Dataset):
    def __init__(self, df, task, tokenizer, max_len, label_token_ids):
        self.df              = df.reset_index(drop=True)
        self.task            = task
        self.tokenizer       = tokenizer
        self.max_len         = max_len
        self.label_token_ids = label_token_ids

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row        = self.df.iloc[idx]
        prompt     = PROMPTS[self.task](row)
        enc        = self.tokenizer(
            prompt,
            max_length=self.max_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        label_text = str(row["Label_Text"]).lower()
        label_id   = self.label_token_ids[label_text]
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label_token_id": torch.tensor(label_id, dtype=torch.long),
            "label_idx":      torch.tensor(list(LABEL_CANDIDATES[self.task]).index(label_text), dtype=torch.long),
        }

def get_label_token_ids(tokenizer, task):
    return {
        label: tokenizer.encode(label, add_special_tokens=False)[0]
        for label in LABEL_CANDIDATES[task]
    }

def get_max_len(model_name, task):
    short = model_name.split("/")[-1]
    df    = pd.read_csv(TOKEN_CSV)
    row   = df[(df["model"] == short) & (df["task"] == task)]
    return int(row["p95"].values[0])

def evaluate(model, loader, label_token_ids, task, device):
    model.eval()
    cand_ids       = [label_token_ids[l] for l in LABEL_CANDIDATES[task]]
    correct, total = 0, 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="    Evaluating", leave=False):
            logits     = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device)
            ).logits[:, -1, :]
            preds      = logits[:, cand_ids].argmax(dim=-1)
            correct   += (preds == batch["label_idx"].to(device)).sum().item()
            total     += len(batch["label_idx"])
    model.train()
    return correct / total

def run_lr(model, tokenizer, model_name, task, lr, train_dl, val_dl, label_token_ids, device):
    total_steps  = len(train_dl) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    optimizer    = AdamW(model.parameters(), lr=lr, **OPTIMIZER_KWARGS)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    log = {"lr": lr, "model": model_name, "task": task, "epochs": []}

    for epoch in range(EPOCHS):
        epoch_losses = []
        pbar = tqdm(train_dl, desc=f"    Epoch {epoch+1}/{EPOCHS} LR={lr:.0e}", leave=False)
        for batch in pbar:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device)
            ).logits[:, -1, :]
            loss = torch.nn.functional.cross_entropy(logits, batch["label_token_id"].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(loss.item())
            pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

        val_acc   = evaluate(model, val_dl, label_token_ids, task, device)
        mean_loss = np.mean(epoch_losses)
        tqdm.write(f"    Epoch {epoch+1} — Loss: {mean_loss:.4f} | Val Acc: {val_acc:.4f}")
        log["epochs"].append({"epoch": epoch+1, "loss": mean_loss, "val_acc": val_acc})

    out_path = os.path.join(RESULTS_DIR, f"lr_{lr}__{model_name.split('/')[-1]}__{task}.json")
    with open(out_path, "w") as f:
        json.dump(log, f, indent=2)

    best_epoch = max(log["epochs"], key=lambda x: x["val_acc"])
    return best_epoch["val_acc"], log

def run_model_task(model_name, task, device):
    tqdm.write(f"\n{'='*60}\nModel: {model_name} | Task: {task}\n{'='*60}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_len         = get_max_len(model_name, task)
    label_token_ids = get_label_token_ids(tokenizer, task)

    train_df = pd.read_csv(os.path.join(DATA_DIR, f"{task}_TRAIN.csv"))
    val_df   = pd.read_csv(os.path.join(DATA_DIR, f"{task}_TEST.csv"))
    train_ds = TaskDataset(train_df, task, tokenizer, max_len, label_token_ids)
    val_ds   = TaskDataset(val_df,   task, tokenizer, max_len, label_token_ids)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    best_lr, best_acc = None, -1

    for lr in tqdm(LR_CANDIDATES, desc=f"  LR sweep [{task}]", leave=False):
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
        tqdm.write(f"  Loaded {model_name.split('/')[-1]} — {sum(p.numel() for p in model.parameters()):,} params")

        val_acc, _ = run_lr(model, tokenizer, model_name, task, lr, train_dl, val_dl, label_token_ids, device)
        tqdm.write(f"  LR {lr:.0e} → Best Val Acc: {val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_lr  = lr

        del model
        torch.cuda.empty_cache()
        gc.collect()

    del train_ds, val_ds, train_dl, val_dl, tokenizer
    torch.cuda.empty_cache()
    gc.collect()

    tqdm.write(f"  ✓ Best LR for {model_name.split('/')[-1]} × {task}: {best_lr:.0e} (acc={best_acc:.4f})")
    return {"model": model_name.split("/")[-1], "task": task, "best_lr": best_lr, "best_val_acc": best_acc}

if __name__ == "__main__":
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []

    combos = [(m, t) for m in MODELS for t in TASKS]
    for model_name, task in tqdm(combos, desc="Model × Task"):
        row = run_model_task(model_name, task, device)
        results.append(row)
        pd.DataFrame(results).to_csv(BEST_LR_CSV, index=False)

    tqdm.write(f"\nDone. Best LRs saved to {BEST_LR_CSV}")