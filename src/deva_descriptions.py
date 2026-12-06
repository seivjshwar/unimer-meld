"""Descriptions textuelles de la voix et du visage, selon l'Emotional Description Generator de DEVA
(Wu et al., AAAI 2025, section « Emotional Description Generator », tableaux 1 et 2).

- AED (audio) : openSMILE, 4 grandeurs prosodiques (hauteur, intensité, jitter, shimmer), chacune classée
  low / normal / high selon des tertiles. Écart volontaire à DEVA : les tertiles sont calculés sur le
  jeu d'entraînement seulement (DEVA les calcule sur tout le jeu, ce qui fait fuiter le test).
- VED (visage) : OpenFace 2.0, 16 unités d'action (AU). Une AU est candidate si elle est présente au moins
  3 images de suite ; on trie les candidates par durée et on garde les k plus longues (k = 4).
"""
from __future__ import annotations

import os
import subprocess

import numpy as np
import pandas as pd

# Tableau 2 de DEVA
AU_TEXT = {'AU01': 'raise inner brow', 'AU02': 'raise outer brow', 'AU04': 'lower brow',
           'AU05': 'raise upper lid', 'AU06': 'raise cheek', 'AU07': 'tighten lid', 'AU09': 'wrinkle nose',
           'AU10': 'raise upper lip', 'AU12': 'pull lip corner', 'AU15': 'depress lip corner',
           'AU20': 'stretch lip', 'AU23': 'tighten lip', 'AU25': 'part lip', 'AU26': 'drop jaw',
           'AU28': 'suck lip', 'AU45': 'blink'}

# Descripteurs bas niveau d'eGeMAPSv02 (openSMILE)
LLD = {'pitch': 'F0semitoneFrom27.5Hz_sma3nz', 'loudness': 'Loudness_sma3',
       'jitter': 'jitterLocal_sma3nz', 'shimmer': 'shimmerLocaldB_sma3nz'}
VOICED_ONLY = {'pitch', 'jitter', 'shimmer'}     # nuls sur les trames non voisées : on les exclut


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
def extract_wav(video_path: str, wav_path: str, sr: int = 16000):
    os.makedirs(os.path.dirname(wav_path) or '.', exist_ok=True)
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', video_path, '-vn', '-ac', '1',
                    '-ar', str(sr), wav_path], check=True)


_SMILE = None


def prosody(wav_path: str) -> dict:
    """Moyennes de hauteur, intensité, jitter et shimmer sur l'extrait (trames voisées pour 3 d'entre elles)."""
    global _SMILE
    import opensmile
    if _SMILE is None:
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.LowLevelDescriptors)
    lld = _SMILE.process_file(wav_path)
    voiced = lld[LLD['pitch']] > 0
    out = {}
    for name, col in LLD.items():
        x = lld[col][voiced] if name in VOICED_ONLY else lld[col]
        out[name] = float(x.mean()) if len(x) else np.nan
    return out


def aed_texts(feats: pd.DataFrame, train_uids) -> pd.Series:
    """feats : index uid, colonnes pitch / loudness / jitter / shimmer.
    Renvoie « The speaker made such a tone: high pitch, normal loudness, ... » pour chaque uid."""
    train = feats.loc[feats.index.isin(set(train_uids))]
    cols = [c for c in LLD if c in feats]          # MOSEI : hauteur et intensité seulement
    levels = {}
    for c in cols:
        q1, q2 = train[c].quantile([1 / 3, 2 / 3])
        levels[c] = pd.cut(feats[c], [-np.inf, q1, q2, np.inf], labels=['low', 'normal', 'high']).astype(str)
    order = [c for c in ['pitch', 'loudness', 'jitter', 'shimmer'] if c in cols]
    def phrase(uid):
        parts = [f'{levels[c][uid]} {c}' for c in order if levels[c][uid] != 'nan']
        return 'The speaker made such a tone: ' + (', '.join(parts) if parts else 'no voice detected') + '.'
    return pd.Series({uid: phrase(uid) for uid in feats.index}, name='aed')


# ---------------------------------------------------------------------------
# Visage
# ---------------------------------------------------------------------------
def run_openface(video_path: str, out_dir: str, binary: str = 'FeatureExtraction') -> str:
    """Lance OpenFace (unités d'action seulement) ; renvoie le chemin du CSV produit."""
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run([binary, '-f', video_path, '-aus', '-out_dir', out_dir, '-q'], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return os.path.join(out_dir, os.path.splitext(os.path.basename(video_path))[0] + '.csv')


def au_durations(of: pd.DataFrame, min_run: int = 3) -> dict:
    """Pour chaque AU : nombre d'images couvertes par des séquences de présence d'au moins `min_run` images.
    Une AU sans séquence assez longue n'est pas candidate (durée 0)."""
    of = of.rename(columns=lambda c: c.strip())
    if 'success' in of:
        of = of[of['success'] == 1]
    dur = {}
    for au in AU_TEXT:
        col = f'{au}_c'
        if col not in of or of.empty:
            continue
        x = of[col].values > 0.5
        total, run = 0, 0
        for v in list(x) + [False]:            # sentinelle pour fermer la dernière séquence
            if v:
                run += 1
            else:
                if run >= min_run:
                    total += run
                run = 0
        if total:
            dur[au] = total
    return dur


def ved_text(of_csv: str | None, k: int = 4, min_run: int = 3) -> str:
    if of_csv is None or not os.path.exists(of_csv):
        return 'The speaker made such an expression: face not visible.'
    of = pd.read_csv(of_csv)
    of.columns = [c.strip() for c in of.columns]
    if 'success' in of and (of['success'] == 1).sum() == 0:
        return 'The speaker made such an expression: face not visible.'
    dur = au_durations(of, min_run)
    top = sorted(dur, key=lambda a: (-dur[a], a))[:k]
    return 'The speaker made such an expression: ' + (', '.join(AU_TEXT[a] for a in top) if top else 'neutral face') + '.'
