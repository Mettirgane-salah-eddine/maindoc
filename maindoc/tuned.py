"""Utilisation du modèle affiné (adaptateur LoRA).

Le modèle de base reste Qwen2.5-0.5B-Instruct ; seul l'adaptateur produit
par scripts/train_lora.py est chargé ici. En l'absence d'adaptateur, la
fonction lève une erreur explicite.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ROOT

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_DIR = ROOT / "data" / "adapters" / "ticket-lora"


@lru_cache(maxsize=1)
def _load():
    if not ADAPTER_DIR.exists():
        raise FileNotFoundError(
            f"Adaptateur absent : {ADAPTER_DIR}. Lancez scripts/train_lora.py."
        )

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
    model = PeftModel.from_pretrained(base, ADAPTER_DIR).eval()
    return model, tokenizer


def decide_ticket(observation: str) -> str:
    """Retourne DECISION / TITRE / PRIORITE pour une observation technique."""
    model, tokenizer = _load()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": observation}],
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
