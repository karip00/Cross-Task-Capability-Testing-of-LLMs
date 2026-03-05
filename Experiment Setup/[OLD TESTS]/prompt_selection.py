import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "stabilityai/stablelm-2-1_6b",
]

DATA_DIR = "datasets"

LABEL_CANDIDATES = {
    "SST2":   ["positive", "negative"],
    "COLA":   ["acceptable", "unacceptable"],
    "QQP":    ["duplicate", "different"],
    "MNLI":   ["follows", "neutral", "contradiction"],
    "AGNews": ["world", "sports", "business", "technology"],
    "BoolQ":  ["true", "false"],
    "PIQA":   ["first", "second"],
}

PROMPT_VARIANTS = {
    "SST2": {
        "v1": lambda row: f"Sentence: {row['Sample']}\nSentiment:",
        "v2": lambda row: f"Review: {row['Sample']}\nThis review is",
        "v3": lambda row: f"Text: {row['Sample']}\nThe sentiment of this text is",
        "v4": lambda row: f"{row['Sample']}\nSentiment:",
        "v5": lambda row: f"Sentence: {row['Sample']}\nSentiment (positive/negative):",
        "v6": lambda row: f"Sentence: {row['Sample']}\nClassify the sentiment as positive or negative:",
    },
    "COLA": {
        "v1": lambda row: f"Sentence: {row['Sample']}\nGrammaticality:",
        "v2": lambda row: f"Sentence: {row['Sample']}\nThis sentence is grammatically",
        "v3": lambda row: f"Is this sentence grammatically correct?\n{row['Sample']}\nAnswer:",
        "v4": lambda row: f"{row['Sample']}\nThis sentence is",
        "v5": lambda row: f"Sentence: {row['Sample']}\nIs this sentence acceptable or unacceptable?",
        "v6": lambda row: f"Sentence: {row['Sample']}\nGrammaticality (acceptable/unacceptable):",
    },
    "QQP": {
        "v1": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nRelationship:",
        "v2": lambda row: f"Q1: {row['question1']}\nQ2: {row['question2']}\nAre these questions duplicates?",
        "v3": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nThese questions are",
        "v4": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nSemantic similarity:",
        "v5": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nAre these duplicate or different?",
        "v6": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nRelationship (duplicate/different):",
    },
    "MNLI": {
        "v1": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nRelationship:",
        "v2": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nThe relationship is",
        "v3": lambda row: f"If '{row['premise']}' then '{row['hypothesis']}' is",
        "v4": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nDoes the premise entail the hypothesis?",
        "v5": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nRelationship (follows/neutral/contradiction):",
        "v6": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nDoes the premise follow, contradict, or is it neutral to the hypothesis?",
    },
    "AGNews": {
        "v1": lambda row: f"Article: {row['Sample']}\nTopic:",
        "v2": lambda row: f"News: {row['Sample']}\nCategory:",
        "v3": lambda row: f"{row['Sample']}\nThis news article is about",
        "v4": lambda row: f"Headline: {row['Sample']}\nThis is a news article about",
        "v5": lambda row: f"Article: {row['Sample']}\nTopic (world/sports/business/technology):",
        "v6": lambda row: f"Article: {row['Sample']}\nClassify as world, sports, business, or technology:",
    },
    "BoolQ": {
        "v1": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer:",
        "v2": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nTrue or False:",
        "v3": lambda row: f"Passage: {row['passage']}\nBased on the passage, {row['question']}",
        "v4": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nThe answer is",
        "v5": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer (true/false):",
        "v6": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer (yes/no):",
    },
    "PIQA": {
        "v1": lambda row: f"Goal: {row['goal']}\nSolution 1: {row['sol1']}\nSolution 2: {row['sol2']}\nAnswer:",
        "v2": lambda row: f"Goal: {row['goal']}\nSolution 1: {row['sol1']}\nSolution 2: {row['sol2']}\nBetter solution:",
        "v3": lambda row: f"Task: {row['goal']}\nOption 1: {row['sol1']}\nOption 2: {row['sol2']}\nThe better option is",
        "v4": lambda row: f"Goal: {row['goal']}\nSolution 1: {row['sol1']}\nSolution 2: {row['sol2']}\nThe correct solution is",
        "v5": lambda row: f"Goal: {row['goal']}\nSolution 1: {row['sol1']}\nSolution 2: {row['sol2']}\nBetter solution (first/second):",
        "v6": lambda row: f"Goal: {row['goal']}\nSolution 1: {row['sol1']}\nSolution 2: {row['sol2']}\nWhich solution is correct, first or second?",
    },
}

# Also test both label sets for BoolQ and COLA
LABEL_VARIANTS = {
    "BoolQ": {
        "true_false": ["true", "false"],
        "yes_no":     ["yes", "no"],
    },
    "COLA": {
        "acceptable": ["acceptable", "unacceptable"],
        "correct":    ["correct", "incorrect"],
        "valid":      ["valid", "invalid"],
    },
    "MNLI": {
        "follows":    ["follows", "neutral", "contradiction"],
        "yes_no_maybe": ["yes", "maybe", "no"],
        "true_false": ["true", "neutral", "false"],
    },
}

def get_token_ids(tokenizer, labels):
    ids = {}
    for label in labels:
        toks = tokenizer.encode(" " + label, add_special_tokens=False)
        ids[label] = toks[0]
        if len(toks) > 1:
            print(f"  ⚠ ' {label}' is multi-token: {toks}")
    return ids

def evaluate_prompt(model, tokenizer, df, task, prompt_fn, label_token_ids, device, n=100):
    labels_list = list(label_token_ids.keys())
    cand_ids    = [label_token_ids[l] for l in labels_list]
    df          = df.head(n)

    correct = 0
    for _, row in df.iterrows():
        prompt     = prompt_fn(row)
        enc        = tokenizer(prompt, return_tensors="pt", truncation=True,
                               max_length=512).to(device)
        with torch.no_grad():
            logits     = model(**enc).logits[0, -1, :]
        cand_logits    = logits[cand_ids]
        pred_idx       = cand_logits.argmax().item()
        pred_label     = labels_list[pred_idx]
        true_label     = str(row["Label_Text"]).lower()
        # remap if label variant uses different surface form
        correct       += int(pred_label == true_label)
    return round(correct / len(df), 4)

results = []

for model_name in MODELS:
    short = model_name.split("/")[-1]
    print(f"\n{'='*60}\n{short}\n{'='*60}")
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    model.eval()

    for task in PROMPT_VARIANTS:
        df = pd.read_csv(f"{DATA_DIR}/{task}_TEST.csv")

        # ── Test prompt variants with default labels ──
        default_labels = LABEL_CANDIDATES[task]
        label_ids      = get_token_ids(tok, default_labels)

        for v_name, prompt_fn in PROMPT_VARIANTS[task].items():
            acc = evaluate_prompt(model, tok, df, task, prompt_fn, label_ids, "cuda")
            print(f"  [{task}] {v_name} | labels={default_labels} | acc={acc:.4f}")
            results.append({
                "model": short, "task": task,
                "prompt_variant": v_name, "label_variant": "default",
                "labels": str(default_labels), "accuracy": acc
            })

        # ── Test label variants with best prompt (v1 as baseline) ──
        if task in LABEL_VARIANTS:
            for lv_name, lv_labels in LABEL_VARIANTS[task].items():
                # check all single token
                all_single = all(
                    len(tok.encode(" " + l, add_special_tokens=False)) == 1
                    for l in lv_labels
                )
                if not all_single:
                    print(f"  [{task}] label_variant={lv_name} skipped (multi-token)")
                    continue
                lv_ids = get_token_ids(tok, lv_labels)
                # test against all prompt variants
                for v_name, prompt_fn in PROMPT_VARIANTS[task].items():
                    # need to remap Label_Text to new label surface forms for scoring
                    # use a custom eval that handles remapping
                    df_copy = df.copy()
                    if task == "BoolQ":
                        remap = {"true": lv_labels[0], "false": lv_labels[1]}
                        df_copy["Label_Text"] = df_copy["Label_Text"].map(remap)
                    elif task == "COLA":
                        remap = {"acceptable": lv_labels[0], "unacceptable": lv_labels[1]}
                        df_copy["Label_Text"] = df_copy["Label_Text"].map(remap)
                    elif task == "MNLI":
                        remap = {"entailment": lv_labels[0], "neutral": lv_labels[1], "contradiction": lv_labels[2]}
                        df_copy["Label_Text"] = df_copy["Label_Text"].map(remap)
                    acc = evaluate_prompt(model, tok, df_copy, task, prompt_fn, lv_ids, "cuda")
                    print(f"  [{task}] {v_name} | labels={lv_labels} | acc={acc:.4f}")
                    results.append({
                        "model": short, "task": task,
                        "prompt_variant": v_name, "label_variant": lv_name,
                        "labels": str(lv_labels), "accuracy": acc
                    })

    del model
    torch.cuda.empty_cache()

# ── Summary ──────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results)
results_df.to_csv("prompt_sweep_results.csv", index=False)

print("\n\nBEST PROMPT+LABEL COMBO PER MODEL × TASK:")
best = results_df.loc[results_df.groupby(["model", "task"])["accuracy"].idxmax()]
print(best[["model", "task", "prompt_variant", "label_variant", "labels", "accuracy"]].to_string(index=False))

print("\n\nBEST COMBO AVERAGED ACROSS MODELS (most consistent):")
avg = results_df.groupby(["task", "prompt_variant", "label_variant", "labels"])["accuracy"].mean().reset_index()
best_avg = avg.loc[avg.groupby("task")["accuracy"].idxmax()]
print(best_avg.to_string(index=False))