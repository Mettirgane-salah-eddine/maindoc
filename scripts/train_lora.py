"""Fine-tuning LoRA pour une tâche étroite : décider si une observation
nécessite un ticket, et produire un titre et une priorité.

Le jeu de données est synthétique et réduit : l'objectif est de démontrer
l'étape 2 du sujet, pas d'entraîner un modèle de production.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "train" / "ticket_decisions_simple.jsonl"
OUTPUT_DIR = ROOT / "data" / "adapters" / "ticket-lora"
MAX_LENGTH = 384


class TicketDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, max_length: int = MAX_LENGTH):
        self.examples = []

        for row in rows:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": row["instruction"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            completion = row["output"] + tokenizer.eos_token
            encoded = tokenizer(
                prompt + completion,
                truncation=True,
                max_length=max_length,
            )
            prompt_ids = tokenizer(
                prompt, truncation=True, max_length=max_length
            )["input_ids"]

            labels = list(encoded["input_ids"])
            for index in range(min(len(prompt_ids), len(labels))):
                labels[index] = -100

            self.examples.append(
                {
                    "input_ids": encoded["input_ids"],
                    "attention_mask": encoded["attention_mask"],
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int):
        return self.examples[index]


def normalize(text: str) -> str:
    return "\n".join(line.strip() for line in text.strip().splitlines() if line.strip())


def field_of(text: str, name: str) -> str:
    for line in text.splitlines():
        if line.strip().upper().startswith(f"{name}:"):
            return line.split(":", 1)[1].strip().lower()
    return ""


def generate(model, tokenizer, instruction: str) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": instruction}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[-1] :],
        skip_special_tokens=True,
    ).strip()


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA n'est pas disponible. Installez torch+cu128 avant d'entraîner."
        )

    rows = [
        json.loads(line)
        for line in DATA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_rows, eval_rows = rows[:30], rows[30:]
    print(f"Exemples : {len(train_rows)} entraînement, {len(eval_rows)} évaluation")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_fp16 = True
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if use_fp16 else torch.float32,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=6,
        per_device_train_batch_size=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        fp16=use_fp16,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=TicketDataset(train_rows, tokenizer),
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, label_pad_token_id=-100
        ),
    )
    trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Adaptateur enregistré : {OUTPUT_DIR}")

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16
    ).eval()
    tuned = PeftModel.from_pretrained(base, OUTPUT_DIR).eval()

    scores = {
        "base": {"exact": 0, "decision": 0, "priorite": 0},
        "affine": {"exact": 0, "decision": 0, "priorite": 0},
    }

    for row in eval_rows:
        expected = normalize(row["output"])
        with tuned.disable_adapter():
            base_text = normalize(generate(tuned, tokenizer, row["instruction"]))
        tuned_text = normalize(generate(tuned, tokenizer, row["instruction"]))

        for name, text in (("base", base_text), ("affine", tuned_text)):
            scores[name]["exact"] += text == expected
            scores[name]["decision"] += field_of(text, "DECISION") == field_of(
                expected, "DECISION"
            )
            scores[name]["priorite"] += field_of(text, "PRIORITE") == field_of(
                expected, "PRIORITE"
            )

        print(f"\nAttendu : {expected!r}")
        print(f"Base    : {base_text!r}")
        print(f"Affiné  : {tuned_text!r}")

    total = len(eval_rows)
    for name in ("base", "affine"):
        score = scores[name]
        print(
            f"\n{name} — exact : {score['exact']}/{total} "
            f"| décision : {score['decision']}/{total} "
            f"| priorité : {score['priorite']}/{total}"
        )


if __name__ == "__main__":
    main()
