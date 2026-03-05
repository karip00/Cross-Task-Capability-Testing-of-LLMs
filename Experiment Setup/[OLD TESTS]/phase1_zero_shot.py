import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "stabilityai/stablelm-2-1_6b",
]

TASKS    = ["SST2", "QQP", "MNLI", "AGNews", "BoolQ", "PIQA", "COLA"]
DATA_DIR = "datasets"
TOKEN_CSV = "token_analysis.csv"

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

def get_max_len(model_name, task):
    short = model_name.split("/")[-1]
    df    = pd.read_csv(TOKEN_CSV)
    row   = df[(df["model"] == short) & (df["task"] == task)]
    return int(row["p95"].values[0])

def get_label_token_ids(tokenizer, task):
    return {
        label: tokenizer.encode(label, add_special_tokens=False)[0]
        for label in LABEL_CANDIDATES[task]
    }

def evaluate_zero_shot(model, tokenizer, df, task, max_len, label_token_ids, device):
    model.eval()
    cand_ids       = [label_token_ids[l] for l in LABEL_CANDIDATES[task]]
    correct, total = 0, 0
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"    {task}", leave=False):
            prompt     = PROMPTS[task](row)
            label_text = str(row["Label_Text"]).lower()
            label_idx  = LABEL_CANDIDATES[task].index(label_text)
            enc        = tokenizer(
                prompt,
                max_length=max_len,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            logits  = model(**enc).logits[:, -1, :]
            pred    = logits[:, cand_ids].argmax(dim=-1).item()
            correct += int(pred == label_idx)
            total   += 1
    return correct / total

results = []
device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")

for model_name in tqdm(MODELS, desc="Models"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    tqdm.write(f"\nLoaded {model_name.split('/')[-1]} — {sum(p.numel() for p in model.parameters()):,} params")

    task_accs = {"model": model_name.split("/")[-1]}

    for task in tqdm(TASKS, desc="  Tasks", leave=False):
        val_df      = pd.read_csv(os.path.join(DATA_DIR, f"{task}_TEST.csv"))
        max_len     = get_max_len(model_name, task)
        label_token_ids = get_label_token_ids(tokenizer, task)
        acc         = evaluate_zero_shot(model, tokenizer, val_df, task, max_len, label_token_ids, device)
        task_accs[task] = round(acc, 4)
        tqdm.write(f"  {task}: {acc:.4f}")

    results.append(task_accs)

    del model, tokenizer
    torch.cuda.empty_cache()
    import gc; gc.collect()

df_results = pd.DataFrame(results)
df_results.to_csv("phase1_zero_shot.csv", index=False)
print(df_results.to_string(index=False))