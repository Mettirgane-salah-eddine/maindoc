---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- maintenance
- ticket
---

# Adaptateur LoRA — décision de ticket de maintenance

Adaptateur PEFT entraîné sur **Qwen2.5-0.5B-Instruct** pour une tâche
étroite : à partir d'une observation technique, produire une décision
(`DECISION`), un titre (`TITRE`) et une priorité (`PRIORITE`).

## Détails

- **Modèle de base :** `Qwen/Qwen2.5-0.5B-Instruct`
- **Méthode :** LoRA (PEFT), `r=16`, `alpha=32`, `dropout=0.05`
- **Modules ciblés :** `q_proj`, `k_proj`, `v_proj`, `o_proj`
- **Données :** 38 exemples synthétiques, dont 8 réservés au contrôle
- **Usage :** démonstration de l'étape de fine-tuning du projet MaintiDoc

## Résultats

Mesures sur les 8 exemples de contrôle :

| Modèle | Sortie exacte | Décision juste | Priorité juste |
|---|---|---|---|
| Qwen 0,5 B de base | 0/8 | 0/8 | 1/8 |
| Après LoRA | 4/8 | 5/8 | 4/8 |

## Limite

Le jeu d'entraînement ne contient que 30 exemples : l'adaptateur apprend le
format et une partie de la décision, mais ce n'est pas un modèle de
production. Il ne couvre pas la variété des interventions réelles.

## Utilisation

L'adaptateur est chargé par `maindoc/tuned.py` :

```python
from maindoc.tuned import decide_ticket

print(decide_ticket("Le voyant orange est allumé sur le convoyeur C3"))
```
