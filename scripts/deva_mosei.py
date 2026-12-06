"""Descriptions DEVA (voix et visage) pour CMU-MOSEI, à partir des caractéristiques déjà calculées par les auteurs.

    python scripts/deva_mosei.py --racine /workspace/unimer

Les vidéos brutes de MOSEI ne sont plus distribuées, mais le miroir Hugging Face contient :
- CMU_MOSEI_OpenFace2.csd (16,7 Go) : sorties d'OpenFace 2 image par image, dont la présence des unités d'action (AUxx_c) ;
- CMU_MOSEI_COVAREP.csd (11,6 Go) : caractéristiques de la voix toutes les 10 ms (dont F0, voisement, MCEP_0).

1. Télécharge ces deux fichiers sur le disque local de la machine (pas sur le volume).
2. Pour chaque segment de mosei.csv :
   - VED : même règle que pour DEVA (deva_descriptions.ved_text) : une AU est candidate si elle est présente
     au moins 3 images de suite ; on garde les 4 plus longues ;
   - AED : hauteur (F0 moyenne sur les trames voisées) et intensité (MCEP_0 moyen, énergie log du spectre),
     classées low / normal / high selon les tertiles du jeu d'ENTRAÎNEMENT.
     Écart à DEVA : COVAREP ne donne ni jitter ni shimmer ; la voix de MOSEI n'est décrite que par 2 grandeurs.
3. Écrit <racine>/descriptions/desc_mosei.csv (colonnes uid, aed, ved).
"""
import argparse
import ast
import json
import os
import sys
import time

import numpy as np

os.environ['HF_HUB_OFFLINE'] = '0'          # ce script doit télécharger depuis le Hub

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

FILES = {'openface': 'CMU_MOSEI_OpenFace2.csd', 'covarep': 'CMU_MOSEI_COVAREP.csd'}
OF_ORDER_C = ['AU01', 'AU02', 'AU04', 'AU05', 'AU06', 'AU07', 'AU09', 'AU10', 'AU12', 'AU14', 'AU15',
              'AU17', 'AU20', 'AU23', 'AU25', 'AU26', 'AU28', 'AU45']        # ordre des colonnes AUxx_c d'OpenFace 2
COVAREP_DEFAULT = {'F0': 0, 'VUV': 1, 'MCEP_0': 11}                         # ordre standard des 74 colonnes


def log(*m):
    print(time.strftime('[%H:%M:%S]'), *m, flush=True)


def download(dest):
    from huggingface_hub import hf_hub_download, list_repo_files
    import unimer_lib as U
    os.makedirs(dest, exist_ok=True)
    files = list_repo_files(U.MOSEI_MIRROR, repo_type='dataset')
    paths = {}
    for k, want in FILES.items():
        src = [f for f in files if f.endswith(want)]
        if not src:
            raise FileNotFoundError(f'{want} absent du miroir')
        log(f'Téléchargement de {want}...')
        paths[k] = hf_hub_download(U.MOSEI_MIRROR, src[0], repo_type='dataset', local_dir=dest)
    return paths


def root(h5):
    return h5[list(h5.keys())[0]]


def dim_names(h5):
    """Noms des colonnes, lus dans les métadonnées du .csd (format du CMU Multimodal SDK), ou None."""
    md = root(h5).get('metadata')
    if md is None:
        return None
    for k in md.keys():
        if 'dimension' in k.lower():
            v = md[k][()]
            if hasattr(v, '__len__') and not isinstance(v, (str, bytes)) and len(v) == 1:
                v = v[0]
            if isinstance(v, bytes):
                v = v.decode('utf-8', 'ignore')
            for parse in (json.loads, ast.literal_eval):
                try:
                    out = parse(v) if isinstance(v, str) else v
                    if isinstance(out, str):
                        out = parse(out)
                    return [str(x).strip() for x in out]
                except Exception:
                    pass
    return None


def is_binary(x):
    x = x[np.isfinite(x)]
    return len(x) > 0 and np.isin(np.round(x, 3), [0.0, 1.0]).all()


def sample_rows(data, n_vid=5):
    vids = list(data.keys())[:n_vid]
    return np.concatenate([np.array(data[v]['features']) for v in vids])


def openface_columns(h5):
    """Indices des colonnes de présence AUxx_c (et de 'success' si elle existe)."""
    data = root(h5)['data']
    names = dim_names(h5)
    X = sample_rows(data)
    D_ = X.shape[1]
    au, success = {}, None
    if names and len(names) == D_:
        for i, n in enumerate(names):
            if n.endswith('_c') and n[:4] in OF_ORDER_C:
                au[n[:4]] = i
            if n.lower() == 'success':
                success = i
        source = 'métadonnées'
    if not au:
        idx = list(range(D_ - len(OF_ORDER_C), D_))           # OpenFace écrit les AUxx_c en dernier
        au = dict(zip(OF_ORDER_C, idx))
        source = 'position (18 dernières colonnes)'
    bad = [a for a, i in au.items() if not is_binary(X[:, i])]
    log(f'OpenFace : {D_} colonnes, AU trouvées par {source} : {len(au)} ; success : {success}')
    if bad:
        log('ERREUR : ces colonnes ne sont pas binaires, la détection des AU est fausse :', bad)
        log('Premiers noms de colonnes :', (names or [])[:20], '... derniers :', (names or [])[-40:])
        sys.exit(1)
    return au, success


def covarep_columns(h5):
    data = root(h5)['data']
    names = dim_names(h5)
    X = sample_rows(data)
    cols = dict(COVAREP_DEFAULT)
    source = 'position standard'
    if names and len(names) == X.shape[1]:
        low = [n.lower().replace(' ', '_') for n in names]
        found = {}
        for key, cands in {'F0': ['f0'], 'VUV': ['vuv'], 'MCEP_0': ['mcep_0', 'mcep0', 'mcep_00']}.items():
            for i, n in enumerate(low):
                if n in cands:
                    found[key] = i
                    break
        if len(found) == 3:
            cols, source = found, 'métadonnées'
    log(f'COVAREP : {X.shape[1]} colonnes, colonnes trouvées par {source} : {cols}')
    if not is_binary(X[:, cols['VUV']]):
        log('ERREUR : la colonne de voisement (VUV) n\'est pas binaire ; noms :', (names or [])[:40])
        sys.exit(1)
    return cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--racine', required=True)
    ap.add_argument('--brut', default='/root/mosei_csd', help='disque local de la machine (pas le volume)')
    a = ap.parse_args()

    import h5py
    import pandas as pd
    import unimer_lib as U
    import deva_descriptions as D

    import shutil
    need = 30 * 2**30                                       # 28,3 Go à télécharger
    probe = a.brut if os.path.exists(a.brut) else os.path.dirname(a.brut.rstrip('/')) or '/'
    if shutil.disk_usage(probe).free < need and not os.path.exists(os.path.join(a.brut, 'data', FILES['openface'])):
        alt = os.path.join(a.racine, 'mosei_csd')
        log(f'Pas assez de place sous {a.brut} ({shutil.disk_usage(probe).free / 2**30:.0f} Go libres) : essai sur {alt}')
        if shutil.disk_usage(a.racine).free < need:
            log(f'ARRÊT : pas assez de place non plus sur le volume ({shutil.disk_usage(a.racine).free / 2**30:.0f} Go libres)')
            sys.exit(1)
        a.brut = alt
    paths = download(a.brut)
    splits = U.load_dataset('mosei', os.path.join(a.racine, 'data', 'mosei'))
    segs = pd.concat([d.assign(split=s) for s, d in splits.items()], ignore_index=True)
    log(f'{len(segs)} segments, {segs["group"].nunique()} vidéos')

    fo, fc = h5py.File(paths['openface'], 'r'), h5py.File(paths['covarep'], 'r')
    au, success = openface_columns(fo)
    cv = covarep_columns(fc)
    Do, Dc = root(fo)['data'], root(fc)['data']
    of_cols = sorted([(i, f'{k}_c') for k, i in au.items()] + ([(success, 'success')] if success is not None else []))
    of_idx, of_names = [i for i, _ in of_cols], [n for _, n in of_cols]     # h5py veut des indices croissants
    cv_idx = sorted(cv.values())
    cv_pos = {k: cv_idx.index(i) for k, i in cv.items()}

    rows, t0, miss_o, miss_c = [], time.time(), 0, 0
    for n, (vid, g) in enumerate(segs.groupby('group', sort=False)):
        if vid in Do:
            Fo = np.array(Do[vid]['features'][:, of_idx])
            mo = np.array(Do[vid]['intervals']).mean(1)
        else:
            Fo, miss_o = None, miss_o + 1
        if vid in Dc:
            Fc = np.array(Dc[vid]['features'][:, cv_idx])
            mc = np.array(Dc[vid]['intervals']).mean(1)
        else:
            Fc, miss_c = None, miss_c + 1
        for r in g.itertuples():
            out = {'uid': r.uid, 'pitch': np.nan, 'loudness': np.nan,
                   'ved': 'The speaker made such an expression: face not visible.'}
            if Fo is not None:
                sel = (mo >= r.start) & (mo <= r.end)
                if sel.any():
                    of = pd.DataFrame(np.nan_to_num(Fo[sel]), columns=of_names)
                    if not ('success' in of and (of['success'] > 0.5).sum() == 0):
                        dur = D.au_durations(of)
                        top = sorted(dur, key=lambda x: (-dur[x], x))[:4]
                        out['ved'] = ('The speaker made such an expression: '
                                      + (', '.join(D.AU_TEXT[x] for x in top) if top else 'neutral face') + '.')
            if Fc is not None:
                sel = (mc >= r.start) & (mc <= r.end)
                if sel.any():
                    X = Fc[sel]
                    f0, vuv, en = X[:, cv_pos['F0']], X[:, cv_pos['VUV']], X[:, cv_pos['MCEP_0']]
                    voiced = (vuv > 0.5) & np.isfinite(f0) & (f0 > 0)
                    if voiced.any():
                        out['pitch'] = float(f0[voiced].mean())
                    en = en[np.isfinite(en)]
                    if len(en):
                        out['loudness'] = float(en.mean())
            rows.append(out)
        if (n + 1) % 300 == 0:
            log(f'{n + 1} vidéos ({(time.time() - t0) / 60:.1f} min)')

    feats = pd.DataFrame(rows).drop_duplicates('uid').set_index('uid')
    work = os.path.join(a.racine, 'descriptions', 'mosei')
    os.makedirs(work, exist_ok=True)
    feats.to_csv(os.path.join(work, 'mesures.csv'))
    aed = D.aed_texts(feats[['pitch', 'loudness']], splits['train']['uid'])
    desc = pd.DataFrame({'uid': segs['uid']})
    desc['aed'] = desc['uid'].map(aed).fillna('The speaker made such a tone: no voice detected.')
    desc['ved'] = desc['uid'].map(feats['ved']).fillna('The speaker made such an expression: face not visible.')
    out = os.path.join(a.racine, 'descriptions', 'desc_mosei.csv')
    desc.to_csv(out, index=False)
    log(f'Écrit : {out} ({len(desc)} segments ; vidéos sans OpenFace : {miss_o}, sans COVAREP : {miss_c} ; '
        f"sans voix : {desc['aed'].str.contains('no voice').sum()}, visage non visible : "
        f"{desc['ved'].str.contains('not visible').sum()}, visage neutre : {desc['ved'].str.contains('neutral face').sum()})")
    if os.path.abspath(a.brut).startswith(os.path.abspath(a.racine)):
        fo.close(); fc.close()
        shutil.rmtree(a.brut, ignore_errors=True)        # sur le volume : on libère la place
    pd.set_option('display.max_colwidth', 120)
    print(desc.sample(5, random_state=0).to_string())


if __name__ == '__main__':
    main()
