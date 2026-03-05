import os
import gc
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM, get_linear_schedule_with_warmup
from torch.optim import AdamW
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter

SANITY_CHECK   = False
SANITY_SAMPLES = 100

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "stabilityai/stablelm-2-1_6b",
]

TASKS         = ["SST2", "QQP", "MNLI", "AGNews", "BoolQ", "PIQA", "COLA"]
DATA_DIR      = "datasets"
TOKEN_CSV     = "token_analysis.csv"
BEST_LR_CSV   = "best_lr.csv"
RESULTS_CSV   = "phase2_results_sanity.csv" if SANITY_CHECK else "phase2_results.csv"
METRICS_CSV   = RESULTS_CSV.replace(".csv", "_metrics.csv")
CHECKPOINT_DIR = "checkpoints/phase2"
PLOTS_DIR     = "plots/phase2"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

EPOCHS       = 2 if SANITY_CHECK else 3
BATCH_SIZE   = 8
WARMUP_RATIO = 0.05
EVAL_EVERY   = 10 if SANITY_CHECK else 100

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

def debug_run(model_name, device):
    import warnings
    short = model_name.split("/")[-1]
    print(f"\n{'='*60}\nDEBUG: {short}\n{'='*60}")

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ── 1. Label token ID verification ──────────────────────────
    print("\n[1] Label token IDs:")
    for task, labels in LABEL_CANDIDATES.items():
        ids = get_label_token_ids(tok, task)
        for label, tid in ids.items():
            decoded = tok.decode([tid])
            multi   = len(tok.encode(label, add_special_tokens=False)) > 1
            print(f"  [{task}] '{label}' → id={tid} → decodes_back_to='{decoded}' {'⚠ MULTI-TOKEN' if multi else '✓'}")

    # ── 2. Prompt output verification ───────────────────────────
    print("\n[2] Actual model predictions on real samples (before any FT):")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    for task in TASKS:
        df      = pd.read_csv(os.path.join(DATA_DIR, f"{task}_TEST.csv")).head(5)
        max_len = get_max_len(model_name, task)
        label_token_ids = get_label_token_ids(tok, task)
        cand_ids = [label_token_ids[l] for l in LABEL_CANDIDATES[task]]

        correct_count = 0
        for _, row in df.iterrows():
            prompt     = PROMPTS[task](row)
            enc        = tok(prompt, return_tensors="pt", max_length=max_len,
                             truncation=True).to(device)
            with torch.no_grad():
                logits = model(**enc).logits[0, -1, :]

            # What we use (candidate logits)
            cand_logits = logits[cand_ids]
            pred_idx    = cand_logits.argmax().item()
            pred_label  = LABEL_CANDIDATES[task][pred_idx]

            # What the model actually wants to predict (top 5 full vocab)
            top5_ids    = logits.topk(5).indices.tolist()
            top5_tokens = [tok.decode([i]) for i in top5_ids]

            true_label  = str(row["Label_Text"]).lower()
            correct_count += int(pred_label == true_label)

            print(f"  [{task}] true='{true_label}' pred='{pred_label}' top5_vocab={top5_tokens}")

        print(f"  [{task}] mini-accuracy: {correct_count}/5")

    # ── 3. Loss computation verification ────────────────────────
    print("\n[3] Loss on one batch (should decrease during training):")
    task    = "SST2"
    df      = pd.read_csv(os.path.join(DATA_DIR, f"{task}_TRAIN.csv")).head(BATCH_SIZE)
    max_len = get_max_len(model_name, task)
    label_token_ids = get_label_token_ids(tok, task)
    ds      = TaskDataset(df, task, tok, max_len, label_token_ids)
    dl      = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    batch   = next(iter(dl))

    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device)
        ).logits[:, -1, :]
        loss = F.cross_entropy(logits, batch["label_token_id"].to(device))
        print(f"  Initial loss: {loss.item():.4f} (expected ~{torch.log(torch.tensor(float(len(LABEL_CANDIDATES[task])))).item():.4f} for random)")
        print(f"  label_token_ids used in loss: {batch['label_token_id'].tolist()}")
        print(f"  Corresponding labels: {[df.iloc[i]['Label_Text'] for i in range(len(df))]}")
        print(f"  Logits at label positions: {[round(logits[i, batch['label_token_id'][i].item()].item(), 3) for i in range(len(df))]}")

    del model
    torch.cuda.empty_cache()
    print(f"\nDEBUG complete for {short}")

# ── Dataset ────────────────────────────────────────────────────────────────────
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
            "sample_id":      torch.tensor(row["sample_id"], dtype=torch.long),
        }

# ── Helpers ────────────────────────────────────────────────────────────────────
def get_label_token_ids(tokenizer, task):
    return {
        label: tokenizer.encode(" " + label, add_special_tokens=False)[0]
        for label in LABEL_CANDIDATES[task]
    }

def get_max_len(model_name, task):
    short = model_name.split("/")[-1]
    df    = pd.read_csv(TOKEN_CSV)
    row   = df[(df["model"] == short) & (df["task"] == task)]
    return int(row["p95"].values[0])

def get_best_lr(model_name, task):
    short = model_name.split("/")[-1]
    df    = pd.read_csv(BEST_LR_CSV)
    row   = df[(df["model"] == short) & (df["task"] == task)]
    return float(row["best_lr"].values[0])

def get_completed_combos():
    if not os.path.exists(RESULTS_CSV):
        return set()
    df       = pd.read_csv(RESULTS_CSV)
    complete = set()
    for (model, ft_task), _ in df.groupby(["model", "finetune_task"]):
        ckpt_path = os.path.join(CHECKPOINT_DIR, model, ft_task)
        if os.path.exists(ckpt_path):
            complete.add((model, ft_task))
    return complete

def get_last_step(model_name, finetune_task):
    if not os.path.exists(RESULTS_CSV):
        return 0
    df  = pd.read_csv(RESULTS_CSV)
    sub = df[(df["model"] == model_name.split("/")[-1]) & (df["finetune_task"] == finetune_task)]
    if sub.empty:
        return 0
    return int(sub["step"].max())

# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(df, model_name, finetune_task, step):
    from sklearn.metrics import f1_score, matthews_corrcoef
    import warnings
    short        = model_name.split("/")[-1]
    metrics_rows = []
    for eval_task in TASKS:
        sub = df[
            (df["model"]         == short) &
            (df["finetune_task"] == finetune_task) &
            (df["eval_task"]     == eval_task) &
            (df["step"]          == step)
        ]
        if sub.empty:
            continue

        labels      = sub["label"].tolist()
        predictions = sub["prediction"].tolist()
        correct     = sub["correct"].tolist()
        confidence  = sub["confidence"].tolist()

        acc      = np.mean(correct)
        avg      = "binary" if len(LABEL_CANDIDATES[eval_task]) == 2 else "macro"
        f1       = f1_score(labels, predictions, average=avg, zero_division=0,
                            pos_label=LABEL_CANDIDATES[eval_task][0] if avg == "binary" else 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mcc = matthews_corrcoef(labels, predictions)

        avg_conf       = np.mean(confidence)
        conf_correct   = np.mean([c for c, r in zip(confidence, correct) if r == 1]) if any(correct) else 0.0
        conf_incorrect = np.mean([c for c, r in zip(confidence, correct) if r == 0]) if not all(correct) else 0.0

        metrics_rows.append({
            "model":          short,
            "finetune_task":  finetune_task,
            "eval_task":      eval_task,
            "step":           step,
            "accuracy":       round(acc, 4),
            "f1":             round(f1, 4),
            "mcc":            round(mcc, 4),
            "avg_confidence": round(avg_conf, 4),
            "conf_correct":   round(conf_correct, 4),
            "conf_incorrect": round(conf_incorrect, 4),
        })
    return pd.DataFrame(metrics_rows)

# ── Plotting ───────────────────────────────────────────────────────────────────
def smooth(values, window=5):
    if len(values) < window:
        return values
    return savgol_filter(values, window_length=min(window, len(values) if len(values) % 2 != 0 else len(values)-1), polyorder=2)

def plot_combo(model_name, finetune_task):
    if not os.path.exists(RESULTS_CSV):
        return
    df    = pd.read_csv(RESULTS_CSV)
    short = model_name.split("/")[-1]
    sub   = df[(df["model"] == short) & (df["finetune_task"] == finetune_task)]
    if sub.empty:
        return

    acc_df  = sub.groupby(["eval_task", "step"])["correct"].mean().reset_index().rename(columns={"correct": "accuracy"})
    conf_df = sub.groupby(["eval_task", "step"])["confidence"].mean().reset_index()
    steps   = sorted(acc_df["step"].unique())

    plot_dir = os.path.join(PLOTS_DIR, short)
    os.makedirs(plot_dir, exist_ok=True)

    colors = plt.cm.tab10.colors

    # ── Plot 1: Accuracy curves ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, eval_task in enumerate(TASKS):
        d = acc_df[acc_df["eval_task"] == eval_task]
        if d.empty:
            continue
        ls  = "-"  if eval_task == finetune_task else "--"
        lw  = 2.5  if eval_task == finetune_task else 1.5
        ax.plot(d["step"], d["accuracy"], label=eval_task, linestyle=ls,
                linewidth=lw, marker="o", markersize=4, color=colors[i % len(colors)])
    ax.axhline(y=1/len(LABEL_CANDIDATES[finetune_task]), color="gray", linestyle=":", alpha=0.5, label="chance")
    ax.set_title(f"{short} | FT: {finetune_task} | Accuracy over Steps")
    ax.set_xlabel("Step"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{finetune_task}_accuracy.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Plot 2: Confidence curves ────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 6))
    for i, eval_task in enumerate(TASKS):
        d = conf_df[conf_df["eval_task"] == eval_task]
        if d.empty:
            continue
        ls = "-"  if eval_task == finetune_task else "--"
        lw = 2.5  if eval_task == finetune_task else 1.5
        ax.plot(d["step"], d["confidence"], label=eval_task, linestyle=ls,
                linewidth=lw, marker="o", markersize=4, color=colors[i % len(colors)])
    ax.set_title(f"{short} | FT: {finetune_task} | Confidence over Steps")
    ax.set_xlabel("Step"); ax.set_ylabel("Avg Confidence"); ax.set_ylim(0, 1)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f"{finetune_task}_confidence.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Plot 3: Relative accuracy change (forgetting/transfer) ───
    if len(steps) > 1:
        fig, ax = plt.subplots(figsize=(12, 6))
        base_step = steps[0]
        for i, eval_task in enumerate(TASKS):
            d = acc_df[acc_df["eval_task"] == eval_task].set_index("step")
            if base_step not in d.index:
                continue
            base_acc   = d.loc[base_step, "accuracy"]
            rel_change = d["accuracy"] - base_acc
            ls = "-"  if eval_task == finetune_task else "--"
            lw = 2.5  if eval_task == finetune_task else 1.5
            ax.plot(d.index, rel_change, label=eval_task, linestyle=ls,
                    linewidth=lw, marker="o", markersize=4, color=colors[i % len(colors)])
        ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
        ax.set_title(f"{short} | FT: {finetune_task} | Δ Accuracy (Forgetting / Transfer)")
        ax.set_xlabel("Step"); ax.set_ylabel("Δ Accuracy")
        ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"{finetune_task}_delta_accuracy.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # ── Plot 4: Transient emergent capabilities ───────────────────
    # Tasks (other than finetune_task) that spike above baseline at any point
    if len(steps) > 2:
        fig, ax = plt.subplots(figsize=(12, 6))
        found_any = False
        base_step = steps[0]
        for i, eval_task in enumerate(TASKS):
            if eval_task == finetune_task:
                continue
            d = acc_df[acc_df["eval_task"] == eval_task].set_index("step")
            if base_step not in d.index or len(d) < 3:
                continue
            base_acc   = d.loc[base_step, "accuracy"]
            rel_change = d["accuracy"] - base_acc
            if rel_change.max() > 0.02:
                ax.plot(d.index, rel_change, label=eval_task, marker="o",
                        markersize=4, color=colors[i % len(colors)])
                found_any = True
        if found_any:
            ax.axhline(y=0, color="black", linestyle="-", linewidth=0.8, alpha=0.5)
            ax.set_title(f"{short} | FT: {finetune_task} | Transient Emergent Capabilities (>2% spike)")
            ax.set_xlabel("Step"); ax.set_ylabel("Δ Accuracy vs Baseline")
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"{finetune_task}_transient.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # ── Plot 5: Forgetting curve shape — final drop per non-FT task ─
    if len(steps) > 1:
        fig, ax = plt.subplots(figsize=(10, 5))
        task_names, final_drops = [], []
        base_step = steps[0]
        for eval_task in TASKS:
            if eval_task == finetune_task:
                continue
            d = acc_df[acc_df["eval_task"] == eval_task].set_index("step")
            if base_step not in d.index or steps[-1] not in d.index:
                continue
            drop = d.loc[steps[-1], "accuracy"] - d.loc[base_step, "accuracy"]
            task_names.append(eval_task)
            final_drops.append(round(drop, 4))
        bar_colors = ["red" if x < 0 else "green" for x in final_drops]
        ax.bar(task_names, final_drops, color=bar_colors, edgecolor="black", linewidth=0.5)
        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_title(f"{short} | FT: {finetune_task} | Final Accuracy Change per Eval Task")
        ax.set_xlabel("Eval Task"); ax.set_ylabel("Δ Accuracy (final - baseline)")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, f"{finetune_task}_final_drop.png"), dpi=150, bbox_inches="tight")
        plt.close()

    tqdm.write(f"  Plots saved: {plot_dir}/{finetune_task}_*.png")

def plot_cross_task_affinity(model_name):
    """Cross-task affinity matrix: avg final accuracy change when FT on row, eval on col."""
    if not os.path.exists(RESULTS_CSV):
        return
    df    = pd.read_csv(RESULTS_CSV)
    short = model_name.split("/")[-1]
    sub   = df[df["model"] == short]
    if sub.empty:
        return

    matrix = pd.DataFrame(np.nan, index=TASKS, columns=TASKS)
    for ft_task in TASKS:
        ft_sub = sub[sub["finetune_task"] == ft_task]
        if ft_sub.empty:
            continue
        steps     = sorted(ft_sub["step"].unique())
        base_step = steps[0]
        last_step = steps[-1]
        if base_step == last_step:
            continue
        for eval_task in TASKS:
            e_sub = ft_sub[ft_sub["eval_task"] == eval_task]
            base  = e_sub[e_sub["step"] == base_step]["correct"].mean()
            last  = e_sub[e_sub["step"] == last_step]["correct"].mean()
            if not np.isnan(base) and not np.isnan(last):
                matrix.loc[ft_task, eval_task] = round(last - base, 4)

    plot_dir = os.path.join(PLOTS_DIR, short)
    os.makedirs(plot_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(matrix.astype(float), annot=True, fmt=".3f", cmap="RdYlGn",
                center=0, ax=ax, linewidths=0.5,
                xticklabels=TASKS, yticklabels=TASKS)
    ax.set_title(f"{short} | Cross-Task Affinity Matrix\n(Δ Accuracy: final - baseline)")
    ax.set_xlabel("Eval Task"); ax.set_ylabel("Finetune Task")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "cross_task_affinity.png"), dpi=150, bbox_inches="tight")
    plt.close()
    tqdm.write(f"  Cross-task affinity matrix saved: {plot_dir}/cross_task_affinity.png")

# ── Evaluate & Log ─────────────────────────────────────────────────────────────
def evaluate_and_log(model, tokenizers, eval_loaders, eval_tasks, label_token_ids_map,
                     model_name, finetune_task, step, epoch, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for eval_task in eval_tasks:
            loader          = eval_loaders[eval_task]
            label_token_ids = label_token_ids_map[eval_task]
            cand_ids        = [label_token_ids[l] for l in LABEL_CANDIDATES[eval_task]]

            for batch in tqdm(loader, desc=f"    Eval {eval_task}", leave=False):
                logits      = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device)
                ).logits[:, -1, :]
                cand_logits = logits[:, cand_ids]
                probs       = F.softmax(cand_logits, dim=-1)
                preds       = cand_logits.argmax(dim=-1)
                confidences = probs.max(dim=-1).values
                label_idxs  = batch["label_idx"]
                sample_ids  = batch["sample_id"]

                for i in range(len(preds)):
                    pred_idx  = preds[i].item()
                    label_idx = label_idxs[i].item()
                    rows.append({
                        "model":         model_name.split("/")[-1],
                        "finetune_task": finetune_task,
                        "eval_task":     eval_task,
                        "step":          step,
                        "epoch":         epoch,
                        "sample_id":     sample_ids[i].item(),
                        "label":         LABEL_CANDIDATES[eval_task][label_idx],
                        "prediction":    LABEL_CANDIDATES[eval_task][pred_idx],
                        "confidence":    round(confidences[i].item(), 6),
                        "correct":       int(pred_idx == label_idx),
                    })

    model.train()
    batch_df     = pd.DataFrame(rows)
    write_header = not os.path.exists(RESULTS_CSV)
    batch_df.to_csv(RESULTS_CSV, mode="a", header=write_header, index=False)

    full_df      = pd.read_csv(RESULTS_CSV)
    metrics_df   = compute_metrics(full_df, model_name, finetune_task, step)
    write_header = not os.path.exists(METRICS_CSV)
    metrics_df.to_csv(METRICS_CSV, mode="a", header=write_header, index=False)

    for _, row in metrics_df.iterrows():
        tqdm.write(f"    [{finetune_task} @ step {step}] {row['eval_task']}: "
                   f"acc={row['accuracy']:.4f} f1={row['f1']:.4f} "
                   f"mcc={row['mcc']:.4f} conf={row['avg_confidence']:.4f} "
                   f"conf✓={row['conf_correct']:.4f} conf✗={row['conf_incorrect']:.4f}")

    plot_combo(model_name, finetune_task)

# ── Training ───────────────────────────────────────────────────────────────────
def run_finetune(model_name, finetune_task, device):
    short     = model_name.split("/")[-1]
    last_step = get_last_step(model_name, finetune_task)
    tqdm.write(f"\n{'='*60}\nModel: {short} | Finetune: {finetune_task} | Resuming from step {last_step}\n{'='*60}")
    if SANITY_CHECK:
        tqdm.write(f"  SANITY CHECK — {SANITY_SAMPLES} samples, {EPOCHS} epoch, eval every {EVAL_EVERY} steps")

    lr      = get_best_lr(model_name, finetune_task)
    max_len = get_max_len(model_name, finetune_task)

    tokenizers          = {}
    label_token_ids_map = {}
    eval_loaders        = {}

    for task in TASKS:
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tokenizers[task]          = tok
        label_token_ids_map[task] = get_label_token_ids(tok, task)
        eval_df = pd.read_csv(os.path.join(DATA_DIR, f"{task}_TEST.csv"))
        if SANITY_CHECK:
            eval_df = eval_df.head(SANITY_SAMPLES)
        eval_ds = TaskDataset(eval_df, task, tok, get_max_len(model_name, task), label_token_ids_map[task])
        eval_loaders[task] = DataLoader(eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    train_df = pd.read_csv(os.path.join(DATA_DIR, f"{finetune_task}_TRAIN.csv"))
    if SANITY_CHECK:
        train_df = train_df.head(SANITY_SAMPLES)
    train_ds = TaskDataset(train_df, finetune_task, tokenizers[finetune_task], max_len, label_token_ids_map[finetune_task])
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model        = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).to(device)
    total_steps  = len(train_dl) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    optimizer    = AdamW(model.parameters(), lr=lr, **OPTIMIZER_KWARGS)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    tqdm.write(f"Loaded {short} — {sum(p.numel() for p in model.parameters()):,} params | LR: {lr:.0e} | Steps: {total_steps}")

    global_step = 0
    for epoch in range(EPOCHS):
        pbar = tqdm(train_dl, desc=f"  Epoch {epoch+1}/{EPOCHS}", leave=False)
        for batch in pbar:
            global_step += 1

            if global_step <= last_step:
                optimizer.step()
                scheduler.step()
                continue

            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device)
            ).logits[:, -1, :]
            loss = F.cross_entropy(logits, batch["label_token_id"].to(device))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "step": global_step, "lr": f"{scheduler.get_last_lr()[0]:.2e}"})

            if global_step % EVAL_EVERY == 0:
                evaluate_and_log(model, tokenizers, eval_loaders, TASKS,
                                 label_token_ids_map, model_name, finetune_task,
                                 global_step, epoch + 1, device)

        evaluate_and_log(model, tokenizers, eval_loaders, TASKS,
                         label_token_ids_map, model_name, finetune_task,
                         global_step, epoch + 1, device)
        tqdm.write(f"  Epoch {epoch+1} done — step {global_step}")

    if not SANITY_CHECK:
        ckpt_path = os.path.join(CHECKPOINT_DIR, short, finetune_task)
        os.makedirs(ckpt_path, exist_ok=True)
        model.save_pretrained(ckpt_path)
        tokenizers[finetune_task].save_pretrained(ckpt_path)
        tqdm.write(f"  ✓ Checkpoint saved to {ckpt_path}")

    plot_cross_task_affinity(model_name)

    del model, tokenizers, eval_loaders, train_ds, train_dl
    torch.cuda.empty_cache()
    gc.collect()

# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    device           = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    debug_run(MODELS[0], device)  # run on Llama only
    completed_combos = get_completed_combos()

    combos = [(m, t) for m in MODELS for t in TASKS]
    for model_name, finetune_task in tqdm(combos, desc="Phase 2"):
        short = model_name.split("/")[-1]
        if (short, finetune_task) in completed_combos:
            tqdm.write(f"Skipping {short} × {finetune_task} — already complete")
            continue
        run_finetune(model_name, finetune_task, device)

        done_tasks = [t for (m, t) in completed_combos if m == short] + [finetune_task]
        if all(t in done_tasks for t in TASKS):
            tqdm.write(f"\nAll tasks done for {short} — generating affinity matrix...")
            plot_cross_task_affinity(model_name)

    tqdm.write("\nAll runs complete.")