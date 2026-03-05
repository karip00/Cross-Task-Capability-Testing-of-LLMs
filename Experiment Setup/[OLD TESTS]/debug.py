from transformers import AutoTokenizer
import pandas as pd

MODELS = [
    "meta-llama/Llama-3.2-1B",
    "Qwen/Qwen3-1.7B-Base",
    "google/gemma-3-1b-pt",
    "stabilityai/stablelm-2-1_6b",
]

LABEL_CANDIDATES = {
    "SST2":   ["positive", "negative"],
    "COLA":   ["acceptable", "unacceptable"],
    "QQP":    ["duplicate", "different"],
    "MNLI":   ["entailment", "neutral", "contradiction"],
    "AGNews": ["world", "sports", "business", "technology"],
    "BoolQ":  ["true", "false"],
    "PIQA":   ["first", "second"],
}

PROMPTS_SUFFIX = {
    "SST2":   "Sentiment:",
    "COLA":   "Grammaticality:",
    "QQP":    "Relationship:",
    "MNLI":   "Relationship:",
    "AGNews": "Topic:",
    "BoolQ":  "Answer:",
    "PIQA":   "Answer:",
}

print("=" * 80)
print("ISSUE 1: Space-prefix token ID mismatch")
print("=" * 80)
for model_name in MODELS:
    short = model_name.split("/")[-1]
    tok = AutoTokenizer.from_pretrained(model_name)
    print(f"\n── {short} ──")
    for task, labels in LABEL_CANDIDATES.items():
        for label in labels:
            no_space   = tok.encode(label,        add_special_tokens=False)
            with_space = tok.encode(" " + label,  add_special_tokens=False)
            multi_flag = "⚠ MULTI-TOKEN" if len(with_space) > 1 else "✓"
            mismatch   = "⚠ MISMATCH" if no_space != with_space else ""
            print(f"  [{task}] '{label}': no_space={no_space} | with_space={with_space} {multi_flag} {mismatch}")

print("\n" + "=" * 80)
print("ISSUE 2: What token does the model actually predict after prompt suffix?")
print("=" * 80)
import torch
from transformers import AutoModelForCausalLM

for model_name in MODELS[:1]:  # just Llama for speed
    short = model_name.split("/")[-1]
    tok   = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()
    model.eval()

    print(f"\n── {short} ──")
    test_prompts = {
        "SST2":   "Sentence: The movie was absolutely wonderful.\nSentiment:",
        "QQP":    "Question 1: How are you?\nQuestion 2: How are you doing?\nRelationship:",
        "MNLI":   "Premise: The dog is outside.\nHypothesis: The dog is indoors.\nRelationship:",
        "AGNews": "Article: The president signed a new trade deal today.\nTopic:",
        "BoolQ":  "Passage: The sky is blue.\nQuestion: Is the sky blue?\nAnswer:",
        "PIQA":   "Goal: Heat water.\nSolution 1: Use a microwave.\nSolution 2: Put it in the freezer.\nAnswer:",
        "COLA":   "Sentence: The dog barked loudly.\nGrammaticality:",
    }

    with torch.no_grad():
        for task, prompt in test_prompts.items():
            inputs  = tok(prompt, return_tensors="pt").to("cuda")
            logits  = model(**inputs).logits[0, -1, :]
            top5    = logits.topk(5)
            top5_tokens = [(tok.decode([idx.item()]), round(logits[idx].item(), 2)) 
                           for idx in top5.indices]
            print(f"  [{task}] Top 5 predicted tokens: {top5_tokens}")

    del model
    torch.cuda.empty_cache()

print("\n" + "=" * 80)
print("ISSUE 3: Label token IDs used in training vs what model sees")
print("=" * 80)
for model_name in MODELS:
    short = model_name.split("/")[-1]
    tok   = AutoTokenizer.from_pretrained(model_name)
    print(f"\n── {short} ──")
    for task, labels in LABEL_CANDIDATES.items():
        ids_used    = {l: tok.encode(l,       add_special_tokens=False)[0] for l in labels}
        ids_correct = {l: tok.encode(" " + l, add_special_tokens=False)[0] for l in labels}
        match = "✓" if ids_used == ids_correct else "⚠ MISMATCH"
        print(f"  [{task}] used={ids_used} | correct={ids_correct} {match}")