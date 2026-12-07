"""Bibliothèque commune du projet UniMER (phase 2 : équilibre des classes et données jouées).

Tout le code partagé par les notebooks est ici, pour que chaque variante soit entraînée
exactement de la même façon :

- chargement des jeux de données, tous en 7 émotions : MELD, M3ED, AkaCE (joués) et CMU-MOSEI (spontané) ;
- construction de l'entrée « [CTX] contexte [UTT] énoncé [MMS] descriptions [SEP] » ;
- Gemma 3 gelé + LoRA ;
- trois façons d'agréger les tokens : moyenne, une tête d'attention, prototypes de classe ;
- perte pondérée (nombre effectif d'exemples) + lissage + régularisation KL ;
- entraînement avec reprise après coupure (Colab) ;
- évaluation et sauvegarde des résultats d'un run.

Voir docs/PROTOCOLE.md pour le plan d'expériences.
"""
from __future__ import annotations

import gc
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import torch

# transformers >= 5 télécharge par défaut des « kernels » optimisés depuis le Hub, ce qui échoue sur certaines
# machines (limite de débit, vérification de l'éditeur). Le calcul standard de PyTorch suffit : on les désactive.
os.environ.setdefault('USE_HUB_KERNELS', 'NO')
from torch import nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Étiquettes : 7 émotions (Ekman + neutre) pour tous les jeux
# ---------------------------------------------------------------------------
EMO7 = ['neutral', 'anger', 'disgust', 'fear', 'joy', 'sadness', 'surprise']   # même ordre que la phase 1
DATASETS = ['meld', 'm3ed', 'akace', 'mosei']
NATURE = {'meld': 'joué (sitcom, anglais)', 'm3ed': 'joué (séries, chinois)',
          'akace': 'joué (films, akan)', 'mosei': 'spontané (YouTube, anglais)'}

MELD_URL = 'https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/'
AKACE_URL = ('https://raw.githubusercontent.com/sasudavid/AkaCE/main/'
             'Akan%20Speech%20Emotion%20Dataset%20cleaned.csv')
NA = dict(keep_default_na=False, na_values=[''])   # « Na » est un mot courant en akan : ne pas le lire comme manquant
MOSEI_EMOTIONS = ['joy', 'sadness', 'anger', 'surprise', 'disgust', 'fear']   # colonnes 1 à 6 de « All Labels »


# ---------------------------------------------------------------------------
# Chargement des données
# Chaque chargeur renvoie {'train': df, 'dev': df, 'test': df} avec les colonnes :
#   uid (identifiant unique), group (dialogue ou vidéo), order (position), text, label (une des 7 émotions),
#   et speaker quand le jeu le fournit.
# ---------------------------------------------------------------------------
def _save_atomic(df, path):
    """Écrit un CSV via un fichier temporaire : deux processus (un par GPU) ne peuvent pas le corrompre."""
    tmp = f'{path}.{os.getpid()}.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_meld(data_dir: str):
    out = {}
    os.makedirs(data_dir, exist_ok=True)
    for split in ['train', 'dev', 'test']:
        path = os.path.join(data_dir, f'{split}_sent_emo.csv')
        if not os.path.exists(path):
            _save_atomic(pd.read_csv(MELD_URL + f'{split}_sent_emo.csv', **NA), path)
        d = pd.read_csv(path, **NA)
        out[split] = pd.DataFrame({
            'uid': f'{split}_' + d['Dialogue_ID'].astype(str) + '_' + d['Utterance_ID'].astype(str),
            'group': d['Dialogue_ID'].astype(str), 'order': d['Utterance_ID'].astype(int),
            'text': d['Utterance'].astype(str), 'speaker': d['Speaker'].astype(str), 'label': d['Emotion']})
    return out


M3ED_MAP = {'neutral': 'neutral', 'happy': 'joy', 'joy': 'joy', 'surprise': 'surprise', 'sad': 'sadness',
            'sadness': 'sadness', 'disgust': 'disgust', 'anger': 'anger', 'angry': 'anger', 'fear': 'fear'}


def load_m3ed(data_dir: str):
    """M3ED à partir d'un CSV « m3ed.csv » (dialogue_id, utt_index, text, emotion, [speaker]), dans l'ordre
    chronologique des dialogues. Découpage 70/15/15 par dialogue, comme l'article UniMER.
    La conversion depuis l'annotation officielle dépend du format distribué : voir le notebook."""
    path = os.path.join(data_dir, 'm3ed.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} introuvable (voir la section M3ED du notebook).')
    d = pd.read_csv(path, **NA)
    d['label'] = d['emotion'].str.lower().map(M3ED_MAP)
    if d['label'].isna().any():
        raise ValueError(f"Émotions inconnues : {sorted(d.loc[d['label'].isna(), 'emotion'].unique())}")
    dial = list(dict.fromkeys(d['dialogue_id']))              # ordre chronologique d'apparition
    n = len(dial)
    cut = {x: ('train' if i < 0.70 * n else 'dev' if i < 0.85 * n else 'test') for i, x in enumerate(dial)}
    df = pd.DataFrame({'uid': d['dialogue_id'].astype(str) + '_' + d['utt_index'].astype(str),
                       'group': d['dialogue_id'].astype(str), 'order': d['utt_index'].astype(int),
                       'text': d['text'].astype(str), 'label': d['label'],
                       'speaker': d['speaker'].astype(str) if 'speaker' in d else 'NA',
                       'split': d['dialogue_id'].map(cut)})
    return {s: df[df['split'] == s].drop(columns='split').reset_index(drop=True) for s in ['train', 'dev', 'test']}


def load_akace(data_dir: str):
    """AkaCE (Sasu et al., 2025), fichier d'annotations du dépôt GitHub sasudavid/AkaCE.
    Découpage : colonne `split` du fichier, qui garde chaque dialogue entier dans un seul découpage
    (la colonne `split1` en coupe 34, ce qui ferait voir au test du contexte présent à l'entraînement).
    On retire les 2 énoncés hors des 7 émotions (Frustration, Confusion), celui sans dialogue et les 5 sans texte.
    Licence : usage non commercial, redistribution interdite, même sous forme transformée."""
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, 'akace.csv')
    if not os.path.exists(path):
        _save_atomic(pd.read_csv(AKACE_URL, **NA), path)
    d = pd.read_csv(path, **NA)
    d['label'] = d['Emotion'].astype(str).str.lower().map(M3ED_MAP)
    d['order'] = np.arange(len(d))                            # ordre du fichier (chronologique dans chaque film)
    d = d[d['label'].notna() & d['Dialogue ID'].notna() & d['Utterance'].notna()].copy()   # 5 énoncés sans texte
    d['group'] = d['Movie ID'].astype(str) + '_' + d['Dialogue ID'].astype(int).astype(str)
    df = pd.DataFrame({'uid': 'ak_' + d['order'].astype(str), 'group': d['group'], 'order': d['order'],
                       'text': d['Utterance'].astype(str), 'speaker': d['Movie ID'].astype(str) + '/' + d['Speaker'].astype(str),
                       'label': d['label'], 'split': d['split'].map({'train': 'train', 'val': 'dev', 'test': 'test'}),
                       'start': d['start_seconds'], 'end': d['end_seconds'], 'movie': d['Movie ID']})
    return {s: df[df['split'] == s].drop(columns='split').reset_index(drop=True) for s in ['train', 'dev', 'test']}


def _csd_root(h5):
    """Un fichier .csd (CMU Multimodal SDK) est un HDF5 : <racine>/data/<vidéo>/{features, intervals}."""
    keys = [k for k in h5.keys()]
    return h5[keys[0]]['data']


def build_mosei_table(data_dir: str):
    """Construit mosei.csv à partir des fichiers officiels du SDK CMU :
    CMU_MOSEI_Labels.csd (7 colonnes : sentiment, happy, sad, anger, surprise, disgust, fear ; émotions de 0 à 3)
    et CMU_MOSEI_TimestampedWords.csd (mots horodatés, pour retrouver le texte de chaque segment).
    Conversion en une seule classe : neutre si aucune émotion, sinon l'émotion la plus forte ;
    les segments où plusieurs émotions sont à égalité au maximum sont retirés (et comptés)."""
    import h5py
    folds = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mosei_folds.json')))
    split_of = {v: s for s, vids in folds.items() for v in vids}
    lab = h5py.File(os.path.join(data_dir, 'CMU_MOSEI_Labels.csd'), 'r')
    wrd = h5py.File(os.path.join(data_dir, 'CMU_MOSEI_TimestampedWords.csd'), 'r')
    L, W = _csd_root(lab), _csd_root(wrd)
    rows, ties = [], 0
    for vid in L.keys():
        feats, iv = np.array(L[vid]['features']), np.array(L[vid]['intervals'])
        if vid in W:
            words = [w[0].decode('utf-8') if isinstance(w[0], bytes) else str(w[0]) for w in np.array(W[vid]['features'])]
            wiv = np.array(W[vid]['intervals'])
            mid = wiv.mean(1)
        else:
            words, mid = [], np.array([])
        for i in np.argsort(iv[:, 0]):
            emo = feats[i, 1:7]
            if emo.max() <= 0:
                label = 'neutral'
            elif (emo == emo.max()).sum() > 1:
                ties += 1
                continue
            else:
                label = MOSEI_EMOTIONS[int(emo.argmax())]
            sel = (mid >= iv[i, 0]) & (mid <= iv[i, 1])
            text = ' '.join(w for w, s in zip(words, sel) if s and w != 'sp').strip()
            rows.append({'uid': f'{vid}[{i}]', 'group': vid, 'order': int(i), 'start': float(iv[i, 0]),
                         'end': float(iv[i, 1]), 'text': text, 'label': label, 'split': split_of.get(vid, 'none'),
                         **{f'note_{e}': float(x) for e, x in zip(MOSEI_EMOTIONS, emo)}})
    df = pd.DataFrame(rows)
    n_empty = int((df['text'] == '').sum())
    df = df[df['text'] != '']
    _save_atomic(df, os.path.join(data_dir, 'mosei.csv'))
    info = {'segments_gardes': len(df), 'egalites_retirees': ties, 'sans_texte_retires': n_empty,
            'hors_decoupage': int((df['split'] == 'none').sum())}
    json.dump(info, open(os.path.join(data_dir, 'mosei_conversion.json'), 'w'), indent=1)
    return info


MOSEI_MIRROR = 'reeha-parkar/cmu-mosei-comp-seq'      # miroir Hugging Face des fichiers .csd (liens officiels hors service)


def download_mosei(data_dir: str):
    """Télécharge les deux fichiers d'annotations de CMU-MOSEI depuis le miroir, puis construit mosei.csv."""
    from huggingface_hub import hf_hub_download, list_repo_files
    os.makedirs(data_dir, exist_ok=True)
    files = list_repo_files(MOSEI_MIRROR, repo_type='dataset')
    for want in ['CMU_MOSEI_Labels.csd', 'CMU_MOSEI_TimestampedWords.csd']:
        dest = os.path.join(data_dir, want)
        if not os.path.exists(dest):
            src = [f for f in files if f.endswith(want)]
            if not src:
                raise FileNotFoundError(f'{want} absent du miroir {MOSEI_MIRROR}')
            shutil.copy(hf_hub_download(MOSEI_MIRROR, src[0], repo_type='dataset'), dest)
    if not os.path.exists(os.path.join(data_dir, 'mosei.csv')):
        return build_mosei_table(data_dir)
    return json.load(open(os.path.join(data_dir, 'mosei_conversion.json')))


def load_mosei(data_dir: str):
    path = os.path.join(data_dir, 'mosei.csv')
    if not os.path.exists(path):
        if not os.path.exists(os.path.join(data_dir, 'CMU_MOSEI_Labels.csd')):
            raise FileNotFoundError(f'{data_dir} : CMU_MOSEI_Labels.csd et CMU_MOSEI_TimestampedWords.csd '
                                    'introuvables (voir la section MOSEI du notebook).')
        build_mosei_table(data_dir)
    d = pd.read_csv(path, **NA)
    d['text'] = d['text'].astype(str)
    d['split'] = d['split'].map({'train': 'train', 'valid': 'dev', 'test': 'test'})
    d['speaker'] = d['group']                                 # une vidéo = un locuteur (monologue)
    return {s: d[d['split'] == s].drop(columns='split').reset_index(drop=True) for s in ['train', 'dev', 'test']}


LOADERS = {'meld': load_meld, 'm3ed': load_m3ed, 'akace': load_akace, 'mosei': load_mosei}


def load_dataset(name: str, data_dir: str):
    return LOADERS[name](data_dir)


def class_table(splits: dict, labels: list = EMO7):
    """Effectifs et pourcentages par classe, pour chaque découpage, et rapport de déséquilibre du train."""
    t = pd.DataFrame({s: d['label'].value_counts().reindex(labels, fill_value=0) for s, d in splits.items()})
    t['% train'] = (100 * t['train'] / t['train'].sum()).round(1)
    ratio = t['train'].max() / max(t['train'].min(), 1)
    return t, ratio


# ---------------------------------------------------------------------------
# Entrée textuelle
# ---------------------------------------------------------------------------
def build_inputs(df: pd.DataFrame, labels: list, k: int = 8, use_speaker: bool = False,
                 descriptions: Optional[dict] = None):
    """Ajoute la colonne 'input' ([CTX] ... [UTT] ... [MMS] ... [SEP]) et 'y' (indice de classe).
    descriptions : dictionnaire uid -> texte (descriptions DEVA), ou None pour le texte seul."""
    l2i = {l: i for i, l in enumerate(labels)}
    rows = []
    for _, g in df.groupby('group', sort=False):
        g = g.sort_values('order')
        recs = g.to_dict('records')
        def fmt(r):
            return f"{r['speaker']}: {r['text']}" if use_speaker and 'speaker' in r else r['text']
        for i, r in enumerate(recs):
            ctx = ' '.join(fmt(x) for x in recs[max(0, i - k):i]) or 'none'
            s = f'[CTX] {ctx} [UTT] {fmt(r)}'
            if descriptions is not None:
                s += f" [MMS] {descriptions.get(r['uid'], 'none')}"
            rows.append({**r, 'input': s + ' [SEP]', 'y': l2i[r['label']]})
    return pd.DataFrame(rows).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Matériel et modèle
# ---------------------------------------------------------------------------
def detect_hardware(verbose=True):
    if torch.cuda.is_available():
        props = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
        mem = sum(p.total_memory for p in props) / 2**30
        # bfloat16 seulement sur Ampere ou plus récent (L4, A100...) ; en float16, Gemma 3 donne des nan.
        dtype = torch.bfloat16 if min(p.major for p in props) >= 8 else torch.float32
        per_gpu = min(p.total_memory for p in props) / 2**30
        # L4, A100 (>= 20 Go) : lots de 8 sans gradient checkpointing ; T4 (16 Go, float32) : lots de 4 avec
        batch, ckpt = (8, False) if per_gpu >= 20 else (4, True)
        info = dict(backend='cuda', mem_gb=mem, dtype=dtype, quantize=True, name=props[0].name,
                    batch=batch, grad_ckpt=ckpt, n_gpu=len(props))
    elif torch.backends.mps.is_available():
        mem = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30
        info = dict(backend='mps', mem_gb=mem, dtype=torch.bfloat16, quantize=False, name='Apple Silicon',
                    batch=2, grad_ckpt=True, n_gpu=1)
    else:
        info = dict(backend='cpu', mem_gb=0, dtype=torch.float32, quantize=False, name='CPU',
                    batch=2, grad_ckpt=True, n_gpu=0)
    if verbose:
        print(f"Matériel : {info['name']} x{max(info['n_gpu'], 1)} | {info['mem_gb']:.0f} Go | {info['dtype']} | "
              f"4 bits : {info['quantize']} | lots de {info['batch']} | gradient checkpointing : {info['grad_ckpt']}")
    return info


LORA_TARGETS = r'(?!.*vision_tower).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
LORA_TARGETS_ATTN = r'(?!.*vision_tower).*\.(q_proj|k_proj|v_proj|o_proj)'      # étape 4 de l'énoncé


def load_model(model_id: str, hw: dict, lora_r=64, lora_alpha=128, targets=LORA_TARGETS, grad_ckpt=None,
               attn='sdpa', quantize=None):
    """Gemma 3 gelé + adaptateurs LoRA. Renvoie (modèle peft, tokenizer, taille cachée)."""
    import transformers
    from transformers import AutoModel, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    tok.truncation_side = 'left'          # l'énoncé à classer est à la fin : on coupe le début du contexte

    new_api = tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (4, 56)
    kw = {('dtype' if new_api else 'torch_dtype'): hw['dtype'], 'attn_implementation': attn}
    grad_ckpt = hw.get('grad_ckpt', True) if grad_ckpt is None else grad_ckpt
    quantize = hw['backend'] == 'cuda' if quantize is None else quantize
    if hw['backend'] == 'cuda' and quantize:
        from transformers import BitsAndBytesConfig
        kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                       bnb_4bit_compute_dtype=hw['dtype'])
        kw['device_map'] = 'auto'
    base = AutoModel.from_pretrained(model_id, **kw)
    if hw['backend'] == 'mps' or (hw['backend'] == 'cuda' and not quantize):
        base = base.to(hw['backend'])
    base.config.use_cache = False
    if grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                                            bias='none', target_modules=targets))
    hidden = getattr(base.config, 'text_config', base.config).hidden_size
    return model, tok, hidden


_BUNDLE = {}


def model_for(cfg, hw):
    """Charge le modèle correspondant à la config (modèle, LoRA, compression), ou réutilise celui déjà
    chargé s'il correspond : un seul modèle en mémoire à la fois."""
    key = (cfg.model_id, cfg.lora_r, cfg.lora_alpha, cfg.lora_scope, cfg.quantize)
    if key not in _BUNDLE:
        _BUNDLE.clear(); gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _BUNDLE[key] = load_model(cfg.model_id, hw, cfg.lora_r, cfg.lora_alpha,
                                  LORA_TARGETS_ATTN if cfg.lora_scope == 'attn' else LORA_TARGETS,
                                  quantize=cfg.quantize)
    return _BUNDLE[key]


def reset_lora(model, seed):
    """Remet les adaptateurs LoRA à leur état initial (A aléatoire, B = 0) : on peut enchaîner plusieurs
    runs sans recharger le modèle de base, ce qui économise du temps et des unités Colab."""
    from peft.tuners.lora import LoraLayer
    torch.manual_seed(seed)
    for m in model.modules():
        if isinstance(m, LoraLayer):
            for name in list(m.lora_A.keys()):
                m.reset_lora_parameters(name, True)


def count_trainable(model):
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    return n_train, n_all


# ---------------------------------------------------------------------------
# Agrégation des tokens
# Chaque module prend H (B, T, d) et le masque (B, T), et renvoie (représentation (B, d), poids ou None).
# ---------------------------------------------------------------------------
class MeanPooling(nn.Module):
    """Moyenne des états cachés, sans le remplissage (phase 1)."""
    def __init__(self, d):
        super().__init__()
        self.out_dim = d

    def forward(self, H, mask):
        m = mask.unsqueeze(-1).to(H.dtype)
        return (H * m).sum(1) / m.sum(1).clamp(min=1), None


class SingleHeadAttentionPooling(nn.Module):
    """Référence de l'énoncé : une seule tête d'attention, non liée à une classe.
    e_t = v^T tanh(W h_t + b), alpha = softmax(e) sur les tokens réels, c = sum alpha_t h_t, s = MLP(c)."""
    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.W = nn.Linear(d, d)
        self.v = nn.Parameter(torch.randn(d) * 0.02)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.out_dim = d

    def forward(self, H, mask):
        e = torch.tanh(self.W(H)) @ self.v                         # (B, T)
        e = e.masked_fill(~mask.bool(), float('-inf'))             # remplissage : poids exactement nul
        alpha = torch.softmax(e, dim=-1)
        c = torch.einsum('bt,btd->bd', alpha, H)
        return self.proj(c), alpha.unsqueeze(1)                    # poids (B, 1, T)


class PrototypeAttentionPooling(nn.Module):
    """Pooling par prototypes de classe (UniMER, équations 3 à 6).
    e_t^(k) = p_k^T tanh(W_h h_t + b_h)           (3)
    alpha^(k) = softmax_t(e^(k))                  (4)  -- sur les tokens réels uniquement
    c_k = sum_t alpha_t^(k) h_t                   (5)
    s = Proj(Concat[c_1, ..., c_K])               (6)  -- MLP à deux couches, GELU, dropout
    """
    def __init__(self, d, n_classes, dropout=0.1):
        super().__init__()
        self.Wh = nn.Linear(d, d)
        self.prototypes = nn.Parameter(torch.randn(n_classes, d) * 0.02)
        self.proj = nn.Sequential(nn.Linear(n_classes * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.out_dim = d

    def forward(self, H, mask):
        u = torch.tanh(self.Wh(H))                                 # (B, T, d)
        e = torch.einsum('btd,kd->bkt', u, self.prototypes)        # (B, K, T)  équation 3
        e = e.masked_fill(~mask.bool().unsqueeze(1), float('-inf'))
        alpha = torch.softmax(e, dim=-1)                           # équation 4
        c = torch.einsum('bkt,btd->bkd', alpha, H)                 # équation 5
        return self.proj(c.flatten(1)), alpha                      # équation 6 ; poids (B, K, T)


class ClassifierHead(nn.Module):
    """Normalisation des états cachés, agrégation des tokens, puis couche linéaire.
    Les états cachés de Gemma 3 ont de très grandes valeurs (centaines) : sans normalisation, la tête démarre
    avec des scores énormes (perte initiale de plusieurs dizaines). La LayerNorm est la même pour toutes les variantes."""
    def __init__(self, pooling: str, d: int, n_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.pool = {'mean': lambda: MeanPooling(d),
                     'single': lambda: SingleHeadAttentionPooling(d),
                     'prototype': lambda: PrototypeAttentionPooling(d, n_classes)}[pooling]()
        self.cls = nn.Linear(self.pool.out_dim, n_classes)

    def forward(self, H, mask):
        s, alpha = self.pool(self.norm(H), mask)
        return self.cls(s), alpha


def check_pooling(pool: nn.Module, d: int = 16, tol: float = 1e-5):
    """Tests de l'étape 5 : les poids de chaque tête somment à 1 et le remplissage reçoit un poids nul."""
    torch.manual_seed(0)
    H = torch.randn(2, 6, d)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    _, alpha = pool(H, mask)
    sums = alpha.sum(-1)
    pad = alpha[1, :, 3:]
    ok_sum = torch.allclose(sums, torch.ones_like(sums), atol=tol)
    ok_pad = bool((pad == 0).all())
    return {'somme_a_1': ok_sum, 'remplissage_nul': ok_pad, 'sommes': sums.detach().numpy().round(6).tolist()}


# ---------------------------------------------------------------------------
# Perte
# ---------------------------------------------------------------------------
def effective_number_weights(counts, beta=0.9999):
    """w_k = (1 - beta) / (1 - beta^n_k), normalisés pour avoir une moyenne de 1 (Cui et al., 2019)."""
    counts = np.maximum(np.asarray(counts, dtype=float), 1)
    w = (1 - beta) / (1 - beta ** counts)
    return w / w.sum() * len(w)


class BalancedLoss(nn.Module):
    """L = CE pondérée avec lissage + lambda * KL(p || uniforme)   (UniMER, équation 7)."""
    def __init__(self, weights=None, label_smoothing=0.15, kl_lambda=0.0):
        super().__init__()
        self.register_buffer('w', None if weights is None else torch.tensor(weights, dtype=torch.float32))
        self.ls, self.kl = label_smoothing, kl_lambda

    def forward(self, logits, y):
        loss = F.cross_entropy(logits, y, weight=self.w, label_smoothing=self.ls)
        if self.kl > 0:
            logp = F.log_softmax(logits, -1)
            kl = (logp.exp() * (logp + math.log(logits.shape[-1]))).sum(-1).mean()
            loss = loss + self.kl * kl
        return loss


VARIANTS = {   # pondération, KL, agrégation
    'S0':  dict(weighting=False, kl_lambda=0.0, pooling='mean'),
    'S1':  dict(weighting=True, kl_lambda=0.02, pooling='mean'),
    'S1h': dict(weighting=True, kl_lambda=0.02, pooling='single'),
    'S2':  dict(weighting=True, kl_lambda=0.02, pooling='prototype'),
}


# ---------------------------------------------------------------------------
# Configuration d'un run
# ---------------------------------------------------------------------------
@dataclass
class RunConfig:
    dataset: str = 'meld'                  # meld | m3ed | akace | mosei
    variant: str = 'S2'                    # S0 | S1 | S1h | S2  (frozen_lr : voir frozen_baseline)
    seed: int = 42
    model_id: str = 'google/gemma-3-4b-it'
    k_ctx: int = 8
    use_speaker: bool = False
    descriptions: Optional[str] = None     # None | 'aed' | 'ved' | 'aed+ved'
    exclude_speaker: Optional[str] = None  # MELD : retirer un personnage du train (expérience Q2-2b)
    eval_on: list = field(default_factory=list)   # transfert : autres jeux évalués avec le même modèle
    lora_r: int = 64
    lora_alpha: int = 128
    lora_scope: str = 'all'                # 'all' (attention + couches denses, article) | 'attn' (q, k, v, o : énoncé)
    quantize: Optional[bool] = None        # None : 4 bits sur GPU NVIDIA
    n_dev: Optional[int] = None            # sous-échantillon de validation (None = tout)
    max_len: int = 512
    batch: Optional[int] = None            # None : choisi selon le GPU (8 sur L4, 4 sur T4, 2 sur Mac)
    effective_batch: int = 48              # lot effectif, comme l'article ; accumulation = 48 / batch
    epochs: int = 1
    lr: float = 5e-5                       # LoRA
    head_lr: float = 2e-4                  # tête et pooling : 4 fois le lr de LoRA (5e-5 en phase 1 : sous-entraînée ;
                                           # 1e-3 : instable avec Adam sur la projection des prototypes, large de K x d)
    warmup: float = 0.1
    label_smoothing: float = 0.15
    beta: float = 0.9999
    save_every: int = 25                   # mises à jour entre deux sauvegardes (reprise Colab)
    n_train: Optional[int] = None          # sous-échantillon d'entraînement (None = tout)
    quick: bool = False                    # test de bout en bout en quelques minutes
    keep_adapter: bool = False             # garder les poids LoRA finaux (~0,5 Go par run)
    tag: str = ''

    def name(self):
        parts = [self.dataset, self.variant, f's{self.seed}']
        if self.descriptions:
            parts.append(self.descriptions.replace('+', ''))
        if self.use_speaker:
            parts.append('spk')
        if self.exclude_speaker:
            parts.append('sans' + self.exclude_speaker)
        if self.quick:
            parts.append('quick')
        if self.tag:
            parts.append(self.tag)
        return '_'.join(parts)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_descriptions(path: str, which: Optional[str]):
    """CSV (uid, aed, ved) produit par le notebook DEVA -> dictionnaire uid -> texte."""
    if not which:
        return None
    d = pd.read_csv(path).set_index('uid')
    parts = which.split('+')
    return {uid: ' '.join(str(d.at[uid, p]) for p in parts) for uid in d.index}


def stratified_subset(df, n, seed=42):
    """Sous-ensemble de n exemples qui garde les proportions de chaque émotion (au moins 1 par classe présente)."""
    if n >= len(df):
        return df.reset_index(drop=True)
    frac = n / len(df)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby('label')]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def prepare_data(cfg: RunConfig, data_dirs: dict, desc_paths: Optional[dict] = None):
    """Charge le jeu, construit les entrées, applique QUICK / n_train / exclusion d'un personnage."""
    labels = EMO7
    splits = load_dataset(cfg.dataset, data_dirs[cfg.dataset])
    desc = load_descriptions(desc_paths[cfg.dataset], cfg.descriptions) if cfg.descriptions else None
    data = {s: build_inputs(d, labels, cfg.k_ctx, cfg.use_speaker, desc) for s, d in splits.items()}
    if cfg.exclude_speaker:
        data['train'] = data['train'][data['train']['speaker'] != cfg.exclude_speaker].reset_index(drop=True)
    # sous-ensembles tirés avec une graine FIXE (42), stratifiés : même sous-ensemble pour toutes les graines
    # d'entraînement, et répartition naturelle des émotions conservée (étape 1 de l'énoncé)
    if cfg.n_train:
        data['train'] = stratified_subset(data['train'], cfg.n_train)
    if cfg.n_dev:
        data['dev'] = stratified_subset(data['dev'], cfg.n_dev)
    if cfg.quick:
        data['train'] = data['train'].sample(n=min(60, len(data['train'])), random_state=cfg.seed).reset_index(drop=True)
        for s in ['dev', 'test']:
            data[s] = data[s].sample(n=min(100, len(data[s])), random_state=cfg.seed).reset_index(drop=True)
    return data, labels


# ---------------------------------------------------------------------------
# Encodage, entraînement avec reprise, prédiction
# ---------------------------------------------------------------------------
def encode(model, tok, texts, max_len, device):
    enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=max_len).to(device)
    H = model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).last_hidden_state
    return H.to(device).float(), enc['attention_mask'], enc['input_ids']


def _ckpt_paths(ckpt_dir):
    return dict(lora=os.path.join(ckpt_dir, 'lora'), head=os.path.join(ckpt_dir, 'head.pt'),
                state=os.path.join(ckpt_dir, 'state.pt'))


def make_batches(lengths, batch, epochs, seed, pool=50):
    """Lots de longueurs voisines (moins de remplissage, donc plus rapide), dans un ordre aléatoire.
    Par époque : mélange, puis tri par longueur dans des paquets de `pool` lots, puis mélange des lots.
    Entièrement déterminé par la graine : la reprise après coupure retombe exactement sur les mêmes lots."""
    out = []
    for ep in range(epochs):
        rng = np.random.default_rng(seed + ep)
        perm = rng.permutation(len(lengths))
        ep_batches = []
        for c in range(0, len(perm), batch * pool):
            chunk = perm[c:c + batch * pool]
            chunk = chunk[np.argsort(lengths[chunk], kind='stable')]
            ep_batches += [chunk[i:i + batch].tolist() for i in range(0, len(chunk), batch)]
        out += [ep_batches[i] for i in rng.permutation(len(ep_batches))]
    return out


def save_checkpoint(ckpt_dir, model, head, opt, sched, step, updates, losses, batch=None):
    p = _ckpt_paths(ckpt_dir)
    tmp = ckpt_dir + '.tmp'                      # écriture dans un dossier temporaire puis échange :
    if os.path.exists(tmp):                      # une coupure pendant la sauvegarde ne corrompt rien
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    q = _ckpt_paths(tmp)
    model.save_pretrained(q['lora'])
    torch.save(head.state_dict(), q['head'])
    rng = {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate(),
           'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save({'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step,
                'updates': updates, 'losses': losses, 'rng': rng, 'batch': batch}, q['state'])
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.replace(tmp, ckpt_dir)


def load_checkpoint(ckpt_dir, model, head, opt, sched, device, expect_batch=None, log=print):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    p = _ckpt_paths(ckpt_dir)
    if not os.path.exists(p['state']):
        return None
    st = torch.load(p['state'], map_location=device, weights_only=False)
    if expect_batch is not None and st.get('batch') not in (None, expect_batch):
        log(f"Sauvegarde faite avec des lots de {st.get('batch')} (ici {expect_batch}) : reprise impossible, run recommencé.")
        shutil.rmtree(ckpt_dir)
        return None
    set_peft_model_state_dict(model, load_file(os.path.join(p['lora'], 'adapter_model.safetensors')))
    head.load_state_dict(torch.load(p['head'], map_location=device))
    opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    rng = st.get('rng')                          # même tirage du dropout qu'en l'absence de coupure
    if rng:
        torch.set_rng_state(rng['torch']); np.random.set_state(rng['numpy']); random.setstate(rng['python'])
        if rng['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    return st


def train(cfg: RunConfig, model, tok, head, train_df, labels, device, ckpt_dir, log=print):
    from transformers import get_cosine_schedule_with_warmup
    from tqdm.auto import tqdm

    v = VARIANTS[cfg.variant]
    counts = train_df['y'].value_counts().reindex(range(len(labels)), fill_value=0).values
    w = effective_number_weights(counts, cfg.beta) if v['weighting'] else None
    loss_fn = BalancedLoss(w, cfg.label_smoothing, v['kl_lambda']).to(device)
    if w is not None:
        log('Poids par classe : ' + ', '.join(f'{l} {x:.2f}' for l, x in zip(labels, w)))

    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': lora_params, 'lr': cfg.lr},
                             {'params': list(head.parameters()), 'lr': cfg.head_lr}], weight_decay=0.01)
    batch = cfg.batch or 2
    accum = max(1, (8 if cfg.quick else cfg.effective_batch) // batch)
    batches = make_batches(train_df['input'].str.len().values, batch, cfg.epochs, cfg.seed)
    n_micro = len(batches)
    n_updates = math.ceil(n_micro / accum)
    sched = get_cosine_schedule_with_warmup(opt, int(cfg.warmup * n_updates), n_updates)

    start, updates, losses = 0, 0, []
    st = load_checkpoint(ckpt_dir, model, head, opt, sched, device, expect_batch=batch, log=log)
    if st is not None:
        start, updates, losses = st['step'], st['updates'], st['losses']
        log(f'Reprise au pas {start}/{n_micro} ({updates} mises à jour déjà faites)')

    model.train(); head.train()
    opt.zero_grad()
    t0, skipped = time.time(), 0
    bar = tqdm(range(start, n_micro), desc='entraînement', unit='lot', initial=start, total=n_micro)
    for step in bar:
        b = train_df.iloc[batches[step]]
        H, mask, _ = encode(model, tok, b['input'].tolist(), cfg.max_len, device)
        logits, _ = head(H, mask)
        loss = loss_fn(logits, torch.tensor(b['y'].values, device=device))
        if torch.isfinite(loss):
            (loss / accum).backward()
            losses.append(round(loss.item(), 4))
        else:
            skipped += 1
        if (step + 1) % accum == 0 or step + 1 == n_micro:
            torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            updates += 1
            bar.set_postfix(maj=f'{updates}/{n_updates}', perte=f'{np.mean(losses[-accum * 10:]):.3f}')
            if updates % cfg.save_every == 0 and step + 1 < n_micro:
                save_checkpoint(ckpt_dir, model, head, opt, sched, step + 1, updates, losses, batch)
    log(f'Entraînement terminé : {(time.time() - t0) / 60:.1f} min dans cette session, {skipped} pas ignorés')
    return losses


@torch.no_grad()
def predict(model, tok, head, df, max_len, device, bs=16, keep_attention=0):
    """Probabilités pour chaque exemple (dans l'ordre de df) ; garde les poids d'attention des
    `keep_attention` premiers exemples. Les exemples sont traités par longueur croissante (plus rapide)."""
    from tqdm.auto import tqdm
    model.eval(); head.eval()
    order = np.argsort(df['input'].str.len().values, kind='stable')
    probs = np.zeros((len(df), head.cls.out_features), dtype=np.float32)
    att = {}
    for s in tqdm(range(0, len(df), bs), desc='prédiction', unit='lot', leave=False):
        idx = order[s:s + bs]
        H, mask, ids = encode(model, tok, df['input'].iloc[idx].tolist(), max_len, device)
        logits, alpha = head(H, mask)
        probs[idx] = torch.softmax(logits, -1).float().cpu().numpy()
        if alpha is not None:
            for j, i in enumerate(idx):
                if i < keep_attention:
                    n = int(mask[j].sum())
                    att[int(i)] = {'uid': df['uid'].iloc[i], 'tokens': tok.convert_ids_to_tokens(ids[j, :n].tolist()),
                                   'alpha': alpha[j, :, :n].cpu().numpy()}
    return probs, [att[i] for i in sorted(att)]


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def compute_metrics(df: pd.DataFrame, preds: np.ndarray, labels: list):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    y = df['y'].values
    L = list(range(len(labels)))
    r = {'n': int(len(y)),
         'acc': accuracy_score(y, preds),
         'wf1': f1_score(y, preds, average='weighted', labels=L, zero_division=0),
         'mf1': f1_score(y, preds, average='macro', labels=L, zero_division=0),
         'f1_par_classe': dict(zip(labels, f1_score(y, preds, average=None, labels=L, zero_division=0).tolist())),
         'confusion': confusion_matrix(y, preds, labels=L).tolist()}
    maj = int(np.bincount(y, minlength=len(labels)).argmax())
    minority = y != maj
    r['absorption_majoritaire'] = float((preds[minority] == maj).mean()) if minority.any() else 0.0
    return r


def per_group_metrics(df, preds, col='speaker', top=6, labels=None):
    from sklearn.metrics import accuracy_score, f1_score
    out = {}
    for g in df[col].value_counts().index[:top]:
        m = (df[col] == g).values
        out[g] = {'n': int(m.sum()), 'acc': accuracy_score(df['y'].values[m], preds[m]),
                  'mf1': f1_score(df['y'].values[m], preds[m], average='macro',
                                  labels=list(range(len(labels))), zero_division=0)}
    return out


def attention_divergence(att_examples):
    """Divergence de Jensen-Shannon moyenne entre les têtes de classe (0 = toutes regardent pareil)."""
    vals = []
    for ex in att_examples:
        A = np.clip(ex['alpha'], 1e-12, 1)
        K = A.shape[0]
        for i in range(K):
            for j in range(i + 1, K):
                M = (A[i] + A[j]) / 2
                vals.append(0.5 * (A[i] * np.log(A[i] / M)).sum() + 0.5 * (A[j] * np.log(A[j] / M)).sum())
    return float(np.mean(vals)) if vals else None


def top_tokens(ex, labels, n=5):
    """Pour un exemple : les n tokens les plus regardés par chaque tête."""
    return {labels[k] if ex['alpha'].shape[0] == len(labels) else f'tête {k}':
            [ex['tokens'][t] for t in np.argsort(-ex['alpha'][k])[:n]] for k in range(ex['alpha'].shape[0])}


# ---------------------------------------------------------------------------
# Référence de l'étape 3 : modèle gelé + régression logistique sans pondération
# ---------------------------------------------------------------------------
@torch.no_grad()
def frozen_features(model, tok, df, max_len, device, bs=16):
    from tqdm.auto import tqdm
    model.eval()
    order = np.argsort(df['input'].str.len().values, kind='stable')
    feats = None
    ctx = model.disable_adapter() if hasattr(model, 'disable_adapter') else torch.no_grad()
    with ctx:
        for s in tqdm(range(0, len(df), bs), desc='caractéristiques gelées', unit='lot', leave=False):
            idx = order[s:s + bs]
            H, mask, _ = encode(model, tok, df['input'].iloc[idx].tolist(), max_len, device)
            m = mask.unsqueeze(-1).float()
            f = ((H * m).sum(1) / m.sum(1)).cpu().numpy()
            if feats is None:
                feats = np.zeros((len(df), f.shape[1]), dtype=np.float32)
            feats[idx] = f
    return feats


def frozen_baseline(model, tok, data, labels, max_len, device):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr = frozen_features(model, tok, data['train'], max_len, device)
    Xte = frozen_features(model, tok, data['test'], max_len, device)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))   # pas de class_weight
    clf.fit(Xtr, data['train']['y'].values)
    return compute_metrics(data['test'], clf.predict(Xte), labels)


def run_frozen_baseline(cfg: RunConfig, out_dir: str, data_dirs: dict, model_bundle, log=print):
    """Étape 3 de l'énoncé, enregistrée au même format qu'un run (variante 'frozen_lr')."""
    cfg = RunConfig(**{**asdict(cfg), 'variant': 'frozen_lr'})
    run_dir = os.path.join(out_dir, 'runs', cfg.name())
    res_path = os.path.join(run_dir, 'metrics.json')
    if os.path.exists(res_path):
        return json.load(open(res_path))
    os.makedirs(run_dir, exist_ok=True)
    model, tok, _ = model_bundle
    device = model.get_input_embeddings().weight.device
    data, labels = prepare_data(cfg, data_dirs)
    test = frozen_baseline(model, tok, data, labels, cfg.max_len, device)
    res = {'config': asdict(cfg), 'name': cfg.name(), 'labels': labels, 'test': test}
    log(f"[{cfg.name()}] test : acc {test['acc']:.3f} | wF1 {test['wf1']:.3f} | mF1 {test['mf1']:.3f}")
    json.dump(_jsonable(res), open(res_path, 'w'), indent=1, ensure_ascii=False)
    return res


# ---------------------------------------------------------------------------
# Un run complet
# ---------------------------------------------------------------------------
def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float):
        return round(o, 5)
    return o


def run_experiment(cfg: RunConfig, out_dir: str, data_dirs: dict, desc_paths: Optional[dict] = None,
                   hw: Optional[dict] = None, model_bundle=None, log=print):
    """Entraîne et évalue une variante. Idempotent : un run déjà terminé est simplement relu.
    Les sauvegardes intermédiaires vont dans out_dir/checkpoints/<nom> (reprise automatique)."""
    name = cfg.name()
    run_dir = os.path.join(out_dir, 'runs', name)
    res_path = os.path.join(run_dir, 'metrics.json')
    if os.path.exists(res_path):
        log(f'[{name}] déjà terminé, résultats relus.')
        return json.load(open(res_path))
    os.makedirs(run_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, 'checkpoints', name)
    hw = hw or detect_hardware(verbose=False)
    if cfg.batch is None:
        cfg = RunConfig(**{**asdict(cfg), 'batch': hw.get('batch', 2)})

    set_seed(cfg.seed)
    data, labels = prepare_data(cfg, data_dirs, desc_paths)
    log(f'[{name}] train {len(data["train"])} | dev {len(data["dev"])} | test {len(data["test"])}')

    model, tok, hidden = model_bundle if model_bundle is not None else model_for(cfg, hw)
    reset_lora(model, cfg.seed)                  # chaque run repart de LoRA neuf (B = 0)
    device = model.get_input_embeddings().weight.device
    set_seed(cfg.seed)
    head = ClassifierHead(VARIANTS[cfg.variant]['pooling'], hidden, len(labels)).to(device)

    t0 = time.time()
    losses = train(cfg, model, tok, head, data['train'], labels, device, ckpt_dir, log)
    train_min = (time.time() - t0) / 60

    keep_att = 50 if VARIANTS[cfg.variant]['pooling'] != 'mean' else 0
    res = {'config': asdict(cfg), 'name': name, 'labels': labels, 'minutes_entrainement_session': train_min,
           'materiel': {'gpu': hw.get('name'), 'quantification_4bits': hw.get('quantize'), 'calcul': str(hw.get('dtype')),
                        'lots': cfg.batch, 'gradient_checkpointing': hw.get('grad_ckpt')},
           'n_train': len(data['train']), 'perte_finale': float(np.mean(losses[-200:])) if losses else None}
    for split in ['dev', 'test']:
        probs, att = predict(model, tok, head, data[split], cfg.max_len, device, keep_attention=keep_att if split == 'test' else 0)
        preds = probs.argmax(1)
        res[split] = compute_metrics(data[split], preds, labels)
        if split == 'test':
            out = data['test'][['uid', 'group', 'text', 'y']].copy()
            for c in ['speaker']:
                if c in data['test']:
                    out[c] = data['test'][c].values
            out['vrai'] = [labels[i] for i in out['y']]
            out['predit'] = [labels[i] for i in preds]
            for k, l in enumerate(labels):
                out[f'p_{l}'] = probs[:, k].round(4)
            out.drop(columns='y').to_csv(os.path.join(run_dir, 'predictions_test.csv'), index=False)
            if 'speaker' in data['test']:
                res['par_locuteur'] = per_group_metrics(data['test'], preds, 'speaker', labels=labels)
            if att:
                res['divergence_attention_JS'] = attention_divergence(att)
                res['exemples_attention'] = [{'uid': ex['uid'], 'top_tokens': top_tokens(ex, labels)} for ex in att[:10]]
        log(f"[{name}] {split} : acc {res[split]['acc']:.3f} | wF1 {res[split]['wf1']:.3f} | mF1 {res[split]['mf1']:.3f}")

    # transfert vers d'autres jeux (mêmes 7 émotions)
    for other in cfg.eval_on:
        ocfg = RunConfig(**{**asdict(cfg), 'dataset': other, 'descriptions': None,
                            'exclude_speaker': None, 'n_train': None})
        odata, _ = prepare_data(ocfg, data_dirs, desc_paths)
        probs, _ = predict(model, tok, head, odata['test'], cfg.max_len, device)
        res[f'transfert_{other}'] = compute_metrics(odata['test'], probs.argmax(1), labels)
        log(f"[{name}] transfert -> {other} : acc {res[f'transfert_{other}']['acc']:.3f} | "
            f"mF1 {res[f'transfert_{other}']['mf1']:.3f}")

    if cfg.keep_adapter:
        model.save_pretrained(os.path.join(run_dir, 'lora'))
        torch.save(head.state_dict(), os.path.join(run_dir, 'head.pt'))
    json.dump(_jsonable(res), open(res_path, 'w'), indent=1, ensure_ascii=False)
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)                  # le run est fini : on libère la place sur le Drive
    return res


def evaluate_saved(run_name: str, other: str, out_dir: str, data_dirs: dict, model_bundle, log=print):
    """Transfert : évalue un run déjà entraîné (gardé avec keep_adapter=True) sur le test d'un autre jeu.
    Le résultat est ajouté à son metrics.json sous la clé 'transfert_<jeu>'."""
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    run_dir = os.path.join(out_dir, 'runs', run_name)
    res_path = os.path.join(run_dir, 'metrics.json')
    res = json.load(open(res_path))
    key = f'transfert_{other}'
    if key in res:
        return res[key]
    if not os.path.exists(os.path.join(run_dir, 'lora')):
        raise FileNotFoundError(f'{run_name} : poids non gardés (keep_adapter=False), transfert impossible.')
    cfg = RunConfig(**res['config'])
    model, tok, hidden = model_bundle
    device = model.get_input_embeddings().weight.device
    set_peft_model_state_dict(model, load_file(os.path.join(run_dir, 'lora', 'adapter_model.safetensors')))
    head = ClassifierHead(VARIANTS[cfg.variant]['pooling'], hidden, len(EMO7)).to(device)
    head.load_state_dict(torch.load(os.path.join(run_dir, 'head.pt'), map_location=device))
    ocfg = RunConfig(**{**asdict(cfg), 'dataset': other, 'descriptions': None, 'exclude_speaker': None,
                        'n_train': None, 'use_speaker': False})
    odata, labels = prepare_data(ocfg, data_dirs)
    probs, _ = predict(model, tok, head, odata['test'], cfg.max_len, device)
    preds = probs.argmax(1)
    res[key] = compute_metrics(odata['test'], preds, labels)
    out = odata['test'][['uid', 'label']].copy()
    out['predit'] = [labels[i] for i in preds]
    out.to_csv(os.path.join(run_dir, f'predictions_{other}.csv'), index=False)
    json.dump(_jsonable(res), open(res_path, 'w'), indent=1, ensure_ascii=False)
    log(f"[{run_name}] transfert -> {other} : acc {res[key]['acc']:.3f} | mF1 {res[key]['mf1']:.3f}")
    return res[key]


# ---------------------------------------------------------------------------
# Plan des runs (partagé par les notebooks Colab et Kaggle, et par scripts/lancer.py)
# ---------------------------------------------------------------------------
SEEDS = [42, 123, 456]
EPOCHS = {'meld': 1, 'm3ed': 1, 'akace': 3, 'mosei': 1}      # article : 1 pour MELD, 3 pour M3ED et AkaCE
N_TRAIN_CAP = {}       # plus de plafond : avec 5 000 énoncés et 1 époque (~100 mises à jour), M3ED restait sous-entraîné
TRANSFERT = [('meld', 'mosei'), ('mosei', 'meld')]            # (jeu d'entraînement, jeu de test)
LOO_SPEAKERS = ['Ross', 'Phoebe']


def make_plan(model_id='google/gemma-3-4b-it', best='S2', quick=False):
    """Lots de runs, par ordre de priorité.

    Lots « P_ » : échelle de l'énoncé (Gemma-3-270M, 800 énoncés d'entraînement, contexte de 3,
    LoRA r = 8 sur q, k, v, o). Ils tournent en peu de temps sur n'importe quel GPU, même un T4.
    Lots « A_ » à « E_ » : échelle de l'article (Gemma-3-4B sur les jeux complets) ; demandent un L4 ou un A100.
    Les runs « best » de MELD et MOSEI gardent leurs poids LoRA (transfert sans réentraîner)."""
    def cfg(dataset, variant=best, seed=42, **kw):
        keep = (variant == best and dataset in ('meld', 'mosei') and not kw.get('descriptions')
                and not kw.get('use_speaker') and not kw.get('exclude_speaker'))
        return RunConfig(dataset=dataset, variant=variant, seed=seed, model_id=model_id, epochs=EPOCHS[dataset],
                         n_train=N_TRAIN_CAP.get(dataset), keep_adapter=keep, **{'quick': quick, **kw})

    def petit(dataset, variant=best, seed=42, **kw):
        keep = (variant == best and dataset in ('meld', 'mosei')
                and not kw.get('use_speaker') and not kw.get('exclude_speaker'))
        return RunConfig(dataset=dataset, variant=variant, seed=seed, model_id=SMALL['model_id'],
                         k_ctx=3, lora_r=8, lora_alpha=16, lora_scope='attn', quantize=False,
                         n_train=SMALL['n_train'], n_dev=SMALL['n_dev'], epochs=SMALL['epochs'],
                         effective_batch=SMALL['effective_batch'], lr=SMALL['lr'], save_every=1000,
                         keep_adapter=keep, **{'quick': quick, 'tag': 'petit', **kw})

    others = [v for v in ['S2', 'S1h'] if v != best] + [best]
    return {
        'test': [RunConfig(dataset='meld', variant='S2', model_id=model_id, quick=True)],
        'test_petit': [petit('meld', 'S2', quick=True)],
        # ---- échelle de l'énoncé (Gemma-3-270M) ----
        # énoncé : référence gelée + S0, S1, S1h, S2 sur 3 graines (MELD)
        'P_enonce': [petit('meld', v, s) for s in SEEDS for v in ['S2', 'S1h', 'S1', 'S0']],
        # Q1 : mêmes variantes sur AkaCE (25:1) et MOSEI (spontané)
        'P_equilibre': [petit(d, v, s) for d in ['akace', 'mosei'] for s in SEEDS for v in ['S2', 'S1', 'S0']],
        # Q2 : nom du locuteur, personnages retirés, puis transfert MELD <-> MOSEI
        'P_acteurs': [petit('meld', best, s, use_speaker=True) for s in SEEDS]
                   + [petit('meld', best, s, exclude_speaker=p) for p in LOO_SPEAKERS for s in SEEDS],
        # ---- échelle de l'article (Gemma-3-4B, L4 ou A100) ----
        'A_meld': [cfg('meld', v, s) for s in SEEDS for v in others] + [cfg('meld', 'S1', 42), cfg('meld', 'S0', 42)],
        'B_mosei': [cfg('mosei', best, s) for s in SEEDS] + [cfg('mosei', 'S1', 42)],
        # [Colab ou RunPod] M3ED (chinois, joué) plafonné, comme MOSEI
        'B2_m3ed': [cfg('m3ed', best, s) for s in SEEDS] + [cfg('m3ed', 'S1', 42)],
        'C_acteurs': [cfg('meld', best, 42, use_speaker=True)] + [cfg('meld', best, 42, exclude_speaker=p) for p in LOO_SPEAKERS],
        'D_akace': [cfg('akace', v, s) for s in SEEDS for v in ['S1', best]] + [cfg('akace', 'S0', 42)],
        # [après scripts/deva_audio.py] DEVA, description de la voix : MELD texte + voix, 3 graines
        # (à comparer aux runs texte seul de A_meld, même variante et mêmes graines)
        'E_deva': [cfg('meld', best, s, descriptions='aed') for s in SEEDS],
        # ---- compléments (nuit du 6 décembre) ----
        # Q1 : S0 sur M3ED et MOSEI, puis S1 sur 3 graines ; Q2 : expériences sur les personnages sur 3 graines
        'F_complements': [cfg(d, 'S0', 42) for d in ['mosei', 'm3ed']]
                         + [cfg(d, 'S1', s) for d in ['mosei', 'm3ed'] for s in SEEDS[1:]]
                         + [cfg('meld', best, s, exclude_speaker=p) for p in LOO_SPEAKERS for s in SEEDS[1:]]
                         + [cfg('meld', best, s, use_speaker=True) for s in SEEDS[1:]],
        # [après scripts/deva_akace.py] AkaCE (joué) : texte + voix, 3 graines
        'H_deva_akace': [cfg('akace', best, s, descriptions='aed') for s in SEEDS],
        # [après scripts/deva_mosei.py] MOSEI (spontané) : texte + voix + visage sur 3 graines, puis voix seule et visage seul
        'G_deva_mosei': [cfg('mosei', best, s, descriptions='aed+ved') for s in SEEDS]
                        + [cfg('mosei', best, 42, descriptions=d) for d in ['ved', 'aed']],
        # AkaCE avec la configuration de l'article (tableau 9) : contexte de 2 énoncés, lot effectif de 24
        # (soit environ 2 fois plus de mises à jour). Teste si notre écart avec l'article vient de la configuration.
        'I_akace_article': [cfg('akace', best, s, k_ctx=2, effective_batch=24, tag='ctx2b24') for s in SEEDS]
                           + [cfg('akace', 'S0', 42, k_ctx=2, effective_batch=24, tag='ctx2b24')],
    }


SMALL = dict(model_id='google/gemma-3-270m-it', n_train=800, n_dev=300, epochs=5, effective_batch=16, lr=2e-4)
FROZEN_IN = {'A_meld': 'A_meld', 'P_enonce': 'P_enonce'}               # lots qui lancent aussi la référence gelée
TRANSFER_FROM = {'C_acteurs': ['A_meld', 'B_mosei'], 'P_acteurs': ['P_enonce', 'P_equilibre']}


def run_lot(lot, plan, out_dir, data_dirs, desc_paths, hw, model_bundle=None, part=0, parts=1, log=print):
    """Lance les runs d'un lot ; avec parts > 1, ne lance que la part `part` (un processus par GPU).
    Le modèle est chargé selon la config des runs (et réutilisé tant qu'il correspond)."""
    runs = plan[lot][part::parts]
    if lot in FROZEN_IN and part == 0:
        first = plan[lot][0]
        run_frozen_baseline(RunConfig(**{**asdict(first), 'variant': 'S0'}), out_dir, data_dirs,
                            model_for(first, hw), log)
    for c in runs:
        try:
            load_dataset(c.dataset, data_dirs[c.dataset])
        except FileNotFoundError:
            log(f'{c.name()} : sauté, données absentes'); continue
        if c.descriptions and not os.path.exists((desc_paths or {}).get(c.dataset, '')):
            log(f'{c.name()} : sauté, descriptions absentes'); continue
        t0 = time.time()
        run_experiment(c, out_dir, data_dirs, desc_paths, hw, model_bundle=model_for(c, hw), log=log)
        log(f'  -> {(time.time() - t0) / 60:.1f} min')
    if lot in TRANSFER_FROM and part == 0:
        best = plan[lot][0].variant
        sources = [x for l in TRANSFER_FROM[lot] for x in plan[l]]
        for tr, te in TRANSFERT:
            for c in [x for x in sources if x.dataset == tr and x.variant == best]:
                if os.path.exists(os.path.join(out_dir, 'runs', c.name(), 'lora')):
                    evaluate_saved(c.name(), te, out_dir, data_dirs, model_for(c, hw), log)
                else:
                    log(f'{c.name()} -> {te} : sauté (run absent ou poids non gardés)')


# ---------------------------------------------------------------------------
# Agrégation des runs (moyenne ± écart-type sur les graines)
# ---------------------------------------------------------------------------
def collect_runs(out_dir: str):
    rows = []
    for name in sorted(os.listdir(os.path.join(out_dir, 'runs'))):
        p = os.path.join(out_dir, 'runs', name, 'metrics.json')
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        c = r['config']
        row = {'run': name, 'dataset': c['dataset'], 'variant': c['variant'], 'seed': c['seed'],
               'descriptions': c['descriptions'] or 'texte', 'speaker': c['use_speaker'],
               'sans': c['exclude_speaker'] or '', 'quick': c['quick'],
               'echelle': 'enonce' if c.get('tag') == 'petit' else 'article',
               'tag': '' if c.get('tag') in (None, 'petit') else c['tag']}      # autre configuration (ex. ctx2b24)
        for split in ['test']:
            if split not in r:
                continue
            for m in ['acc', 'wf1', 'mf1', 'absorption_majoritaire']:
                if m in r[split]:
                    row[m] = r[split][m]
        if 'dev' in r:
            row['dev_mf1'] = r['dev']['mf1']
        for k, v in r.items():
            if k.startswith('transfert_'):
                row[k + '_acc'], row[k + '_mf1'] = v['acc'], v['mf1']
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(runs: pd.DataFrame, by=('echelle', 'dataset', 'variant', 'descriptions', 'speaker', 'sans'),
              metrics=('acc', 'wf1', 'mf1')):
    runs = runs[~runs['quick']]
    metrics = [m for m in metrics if m in runs]
    g = runs.groupby(list(by))[metrics]
    mean, std, n = g.mean() * 100, g.std() * 100, g.size().rename('graines')
    out = mean.round(1).astype(str) + ' ± ' + std.fillna(0).round(1).astype(str)
    return out.join(n)
