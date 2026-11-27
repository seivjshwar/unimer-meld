---
base_model: google/gemma-3-4b-it
library_name: peft
tags:
- base_model:adapter:google/gemma-3-4b-it
- lora
- transformers
- emotion-recognition
- meld
datasets:
- declare-lab/MELD
language:
- en
---

# Gemma-3-4B + LoRA pour la reconnaissance des émotions sur MELD

Adaptateurs LoRA et tête de classification entraînés pour classer chaque réplique d'un dialogue en 7 émotions : neutral, anger, disgust, fear, joy, sadness, surprise. Le projet complet est décrit dans le [README principal](../README.md).

## Fichiers

| Fichier | Contenu | Dans ce dépôt |
|---|---|---|
| `head.pt` | Couche linéaire 2 560 → 7, en float32 | Oui, et sur [Hugging Face](https://huggingface.co/seivd/gemma3-4b-lora-meld) |
| `lora/` | Adaptateurs LoRA (`adapter_config.json`, `adapter_model.safetensors`) | Non (trop volumineux pour Git) : disponibles sur [Hugging Face](https://huggingface.co/seivd/gemma3-4b-lora-meld) |

## Entraînement

- **Modèle de base** : `google/gemma-3-4b-it`, gelé, en bfloat16.
- **LoRA** : r = 64, α = 128, dropout 0,05, sur `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj` et `down_proj` de la partie langage (encodeur d'images exclu). 119 209 984 paramètres entraînables, soit 2,70 %.
- **Données** : MELD, 9 989 répliques d'entraînement, chacune précédée de ses 8 répliques de contexte, au format `[CTX] contexte [UTT] réplique [SEP]`.
- **Perte** : entropie croisée pondérée (poids selon le nombre effectif d'exemples, β = 0,9999) et lissage des étiquettes de 0,15.
- **Optimisation** : AdamW, taux 5e-5, cosinus avec 10 % de montée progressive, lot effectif 48, 1 époque, graine 42.
- **Matériel** : Mac Apple Silicon, 32 Go de mémoire unifiée ; 6 h 28 d'entraînement.

## Résultats (test MELD, 2 610 répliques)

| Accuracy | F1 pondéré | F1 macro |
|---:|---:|---:|
| 64,7 % | 64,6 % | 46,3 % |

## Utilisation

Les poids sont téléchargés automatiquement depuis Hugging Face. Il faut avoir accepté la licence de `google/gemma-3-4b-it`.

```python
import torch
from transformers import AutoTokenizer, AutoModel
from peft import PeftModel
from huggingface_hub import hf_hub_download

BASE = 'google/gemma-3-4b-it'
ADAPTER = 'seivd/gemma3-4b-lora-meld'
LABELS = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']   # ordre utilisé à l'entraînement

tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side, tok.truncation_side = 'right', 'left'
base = AutoModel.from_pretrained(BASE, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(base, ADAPTER).eval()
head = torch.nn.Linear(base.config.text_config.hidden_size, len(LABELS))
head.load_state_dict(torch.load(hf_hub_download(ADAPTER, 'head.pt'), map_location='cpu')); head.eval()

def predict(utterance, context=()):
    text = f"[CTX] {' '.join(context) or 'none'} [UTT] {utterance} [SEP]"
    enc = tok(text, return_tensors='pt', truncation=True, max_length=512)
    with torch.no_grad():
        h = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).last_hidden_state.float()
        m = enc['attention_mask'].unsqueeze(-1).float()
        probs = head((h * m).sum(1) / m.sum(1)).softmax(-1)[0]
    return dict(sorted(zip(LABELS, probs.tolist()), key=lambda x: -x[1]))

print(predict("I can't believe you did that!", ["Hey, I borrowed your car.", "And I crashed it."]))
```

Sur un Mac, ajoutez `base = base.to('mps')` et déplacez `enc` et `head` sur le même appareil pour accélérer.

## Limites

- Entraîné sur des dialogues de sitcom en anglais : ne se généralise pas forcément à d'autres registres ou langues.
- Faible sur les émotions rares : F1 de 13,9 % pour la peur et 21,7 % pour le dégoût.
- La reconnaissance automatique des émotions pose des questions de vie privée et de consentement ; à utiliser uniquement à des fins de recherche ou d'enseignement.