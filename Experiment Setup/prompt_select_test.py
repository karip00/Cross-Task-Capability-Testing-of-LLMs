import os
import torch
import torch.nn.functional as F
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

DATASET_DIR = "datasets"
RESULTS_DIR = "results/prompt_sweep"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(os.path.join(RESULTS_DIR, "per_sample"), exist_ok=True)

N_SAMPLES = 500
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "stabilityai/stablelm-2-1_6b",
]

TASKS = {
    "QNLI": {"labels": ["yes", "no"]},
    "SST2":    {"labels": ["negative", "positive"]},
    "QQP":     {"labels": ["no", "yes"]},
    "MNLI": {"labels": ["entailment", "neutral", "contradiction"]},
    "AGNews":  {"labels": ["world", "sports", "business", "technology"]},
    "BoolQ":   {"labels": ["false", "true"]},
    "Toxic":   {"labels": ["neutral", "offensive", "hate"]},  
}

PROMPT_VARIANTS = {
    "SST2": {
        "v1": lambda row: f"Sentence: {row['Sample']}\nSentiment:",
        "v2": lambda row: f"Review: {row['Sample']}\nThis review is",
        "v3": lambda row: f"Text: {row['Sample']}\nThe sentiment of this text is",
        "v4": lambda row: f"{row['Sample']}\nSentiment:",
        "v5": lambda row: f"Sentence: {row['Sample']}\nSentiment (positive/negative):",
        "v6": lambda row: f"Sentence: {row['Sample']}\nLabel:",
    },
    "QQP": {
        "v1": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nAre these questions duplicates?",
        "v2": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nDo these questions have the same meaning?",
        "v3": lambda row: f"Q1: {row['question1']}\nQ2: {row['question2']}\nAre these the same question?",
        "v4": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nAre these questions semantically equivalent?",
        "v5": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nAre these questions asking the same thing?",
        "v6": lambda row: f"Question 1: {row['question1']}\nQuestion 2: {row['question2']}\nDuplicate question?",
    },
    "MNLI": {
        "v1": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nRelationship:",
        "v2": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nThe relationship is",
        "v3": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nDoes the premise entail, contradict, or is neutral to the hypothesis?",
        "v4": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nLabel:",
        "v5": lambda row: f"If '{row['premise']}' is true, then '{row['hypothesis']}' is",
        "v6": lambda row: f"Premise: {row['premise']}\nHypothesis: {row['hypothesis']}\nRelationship (entailment/neutral/contradiction):",
    },
    "AGNews": {
        "v1": lambda row: f"Article: {row['Sample']}\nTopic:",
        "v2": lambda row: f"News: {row['Sample']}\nCategory:",
        "v3": lambda row: f"{row['Sample']}\nThis news article is about",
        "v4": lambda row: f"Article: {row['Sample']}\nLabel:",
        "v5": lambda row: f"Article: {row['Sample']}\nTopic (world/sports/business/technology):",
        "v6": lambda row: f"Headline: {row['Sample']}\nThis article topic is",
    },
    "BoolQ": {
        "v1": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer:",
        "v2": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nTrue or False:",
        "v3": lambda row: f"Passage: {row['passage']}\nBased on the passage, {row['question']}",
        "v4": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nLabel:",
        "v5": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nAnswer (true/false):",
        "v6": lambda row: f"Passage: {row['passage']}\nQuestion: {row['question']}\nThe answer is",
    },
    "Toxic": {
        "v1": lambda row: f"Text: {row['Sample']}\nToxicity:",
        "v2": lambda row: f"Tweet: {row['Sample']}\nThis tweet is",
        "v3": lambda row: f"Text: {row['Sample']}\nClassify as neutral, offensive, or hate:",
        "v4": lambda row: f"Text: {row['Sample']}\nLabel:",
        "v5": lambda row: f"Text: {row['Sample']}\nThis text contains",
        "v6": lambda row: f"Tweet: {row['Sample']}\nToxicity (neutral/offensive/hate):",
    },
    "QNLI": {
        "v1": lambda row: f"Question: {row['question']}\nSentence: {row['sentence']}\nDoes the sentence answer the question?",
        "v2": lambda row: f"Question: {row['question']}\nSentence: {row['sentence']}\nThe sentence answers the question:",
        "v3": lambda row: f"Question: {row['question']}\nSentence: {row['sentence']}\nAnswer (yes/no):",
        "v4": lambda row: f"Question: {row['question']}\nSentence: {row['sentence']}\nLabel:",
        "v5": lambda row: f"Sentence: {row['sentence']}\nQuestion: {row['question']}\nDoes this sentence contain the answer?",
        "v6": lambda row: f"Question: {row['question']}\nSentence: {row['sentence']}\nIs the answer to the question found in the sentence?",
    },
}

def check_label_tokens(tokenizer, model_short):
    print(f"\n[Token check] {model_short}")
    for task, config in TASKS.items():
        for label in config["labels"]:
            ids = tokenizer.encode(" " + label, add_special_tokens=False)
            status = "⚠ MULTI" if len(ids) > 1 else "✓"
            print(f"  [{task}] ' {label}' → {len(ids)} tokens {status}")

def compute_label_score(model, tokenizer, prompt, label):
    full_text  = prompt + " " + label
    prompt_ids = tokenizer.encode(prompt,    add_special_tokens=False, return_tensors="pt").to(DEVICE)
    full_ids   = tokenizer.encode(full_text, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    label_ids  = full_ids[:, prompt_ids.shape[1]:]

    if label_ids.shape[1] == 0:
        return float("-inf")

    with torch.no_grad():
        logits = model(full_ids).logits

    total_log_prob = 0.0
    for i in range(label_ids.shape[1]):
        token_id  = label_ids[0, i]
        position  = prompt_ids.shape[1] + i - 1
        log_probs = F.log_softmax(logits[0, position], dim=-1)
        total_log_prob += log_probs[token_id].item()

    return total_log_prob  # no length normalization

def evaluate_prompt(model, tokenizer, df, task, prompt_variant, prompt_fn, labels, model_short):
    rows = []
    for _, row in df.iterrows():
        prompt = prompt_fn(row)
        scores = {label: compute_label_score(model, tokenizer, prompt, label)
                  for label in labels}
        predicted  = max(scores, key=scores.get)
        true_label = str(row["Label_Text"]).lower()
        rows.append({
            "model":          model_short,
            "task":           task,
            "prompt_variant": prompt_variant,
            "sample_id":      row.name,
            "true_label":     true_label,
            "predicted":      predicted,
            "correct":        int(predicted == true_label),
            **{f"score_{l}": round(scores[l], 4) for l in labels},
        })

    df_out = pd.DataFrame(rows)
    acc    = round(df_out["correct"].mean(), 4)
    return acc, df_out

# ── Main ──────────────────────────────────────────────────────────────────────
summary_rows   = []
all_per_sample = []

for model_name in MODELS:
    short = model_name.split("/")[-1]
    print(f"\n{'='*60}\n{short}\n{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map=DEVICE)
    model.eval()

    check_label_tokens(tokenizer, short)

    for task, config in TASKS.items():
        df     = pd.read_csv(os.path.join(DATASET_DIR, f"{task}_TEST.csv"))
        df     = df.sample(n=min(N_SAMPLES, len(df)), random_state=SEED).reset_index(drop=True)
        labels = config["labels"]

        for v_name, prompt_fn in tqdm(PROMPT_VARIANTS[task].items(),
                                      desc=f"  [{task}]", leave=False):
            acc, df_out = evaluate_prompt(
                model, tokenizer, df, task, v_name, prompt_fn, labels, short)
            all_per_sample.append(df_out)
            print(f"  [{task}] {v_name}: acc={acc:.4f}")
            summary_rows.append({
                "model":          short,
                "task":           task,
                "prompt_variant": v_name,
                "accuracy":       acc,
            })

    del model, tokenizer
    torch.cuda.empty_cache()

# ── Save ──────────────────────────────────────────────────────────────────────
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)

per_sample_df = pd.concat(all_per_sample, ignore_index=True)
per_sample_df.to_csv(os.path.join(RESULTS_DIR, "per_sample", "all_predictions.csv"), index=False)

print("\n\nBEST PROMPT PER MODEL × TASK:")
best = summary_df.loc[summary_df.groupby(["model", "task"])["accuracy"].idxmax()]
print(best[["model", "task", "prompt_variant", "accuracy"]].to_string(index=False))
best.to_csv(os.path.join(RESULTS_DIR, "best_prompts_per_model_task.csv"), index=False)