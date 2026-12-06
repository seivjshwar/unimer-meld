"""Descriptions de la voix (AED, à la manière de DEVA) pour MELD, sur la machine qui fait les entraînements.

    python scripts/deva_audio.py --racine /workspace/unimer

1. Télécharge l'archive vidéo officielle de MELD (environ 10 Go) sur le disque local de la machine, et l'extrait.
2. Pour chaque énoncé : extrait le son (ffmpeg), puis mesure hauteur, intensité, jitter et shimmer (openSMILE,
   eGeMAPS), en parallèle sur les cœurs du processeur. Les mesures sont enregistrées au fur et à mesure (reprise).
3. Classe chaque mesure en low / normal / high selon les tertiles du jeu d'ENTRAÎNEMENT, et écrit
   <racine>/descriptions/desc_meld.csv (colonnes uid, aed).

Seule la voix est décrite : la description du visage (OpenFace) n'est pas faite ici.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

URL = 'http://web.eecs.umich.edu/~mihalcea/downloads/MELD.Raw.tar.gz'
COLS = ['pitch', 'loudness', 'jitter', 'shimmer']


def ensure_tools():
    if shutil.which('ffmpeg') is None:
        subprocess.run('apt-get update -qq && apt-get install -y -qq ffmpeg > /dev/null', shell=True, check=True)
    try:
        import opensmile  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'opensmile'], check=True)


def download(raw_dir):
    """Télécharge et extrait l'archive (reprise possible si le téléchargement est coupé)."""
    os.makedirs(raw_dir, exist_ok=True)
    if glob.glob(f'{raw_dir}/**/dia*_utt*.mp4', recursive=True):
        return
    archive = os.path.join(raw_dir, 'MELD.Raw.tar.gz')
    subprocess.run(['wget', '-c', '-q', '--show-progress', '-O', archive, URL], check=True)
    # --no-same-owner : l'archive veut redonner aux fichiers un propriétaire de 2018, ce que la machine refuse
    subprocess.run(['tar', '--no-same-owner', '-xzf', archive, '-C', raw_dir], check=True)
    for inner in glob.glob(f'{raw_dir}/**/*.tar.gz', recursive=True):
        if os.path.abspath(inner) != os.path.abspath(archive):
            subprocess.run(['tar', '--no-same-owner', '-xzf', inner, '-C', os.path.dirname(inner)], check=True)
            os.remove(inner)
    os.remove(archive)


def index_videos(raw_dir):
    """(découpage, dialogue, énoncé) -> chemin de la vidéo, d'après le nom du dossier et du fichier."""
    idx = {}
    for p in glob.glob(f'{raw_dir}/**/dia*_utt*.mp4', recursive=True):
        m = re.match(r'dia(\d+)_utt(\d+)\.mp4$', os.path.basename(p))
        folder = os.path.basename(os.path.dirname(p)).lower()   # dossier direct : train_splits, dev_splits_complete, ..._test
        split = 'train' if 'train' in folder else 'dev' if 'dev' in folder else 'test' if 'test' in folder else None
        if m and split and not os.path.basename(p).startswith('._'):
            idx[(split, m.group(1), m.group(2))] = p
    return idx


def measure(args):
    uid, video = args
    import deva_descriptions as D
    tmp = tempfile.mkdtemp()
    try:
        wav = os.path.join(tmp, 'a.wav')
        D.extract_wav(video, wav)
        return {'uid': uid, **D.prosody(wav)}
    except Exception as e:
        return {'uid': uid, **{c: float('nan') for c in COLS}, 'erreur': str(e)[:200]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--racine', required=True)
    ap.add_argument('--brut', default='/root/meld_raw', help='dossier local pour les vidéos (pas le volume)')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument('--limit', type=int, default=None, help='pour tester sur quelques énoncés')
    a = ap.parse_args()

    import pandas as pd
    import unimer_lib as U
    import deva_descriptions as D

    log = lambda *m: print(time.strftime('[%H:%M:%S]'), *m, flush=True)
    ensure_tools()
    log('Téléchargement et extraction des vidéos de MELD...')
    download(a.brut)
    idx = index_videos(a.brut)
    log(f'{len(idx)} vidéos trouvées')

    splits = U.load_dataset('meld', os.path.join(a.racine, 'data', 'meld'))
    clips = []
    for split, df in splits.items():
        for uid in df['uid']:
            _, d, u = uid.split('_')
            if (split, d, u) in idx:
                clips.append((uid, idx[(split, d, u)]))
    n_total = sum(len(df) for df in splits.values())
    log(f'{len(clips)} énoncés avec vidéo sur {n_total}')
    if a.limit:
        clips = clips[:a.limit]

    work = os.path.join(a.racine, 'descriptions', 'meld')
    os.makedirs(work, exist_ok=True)
    pros_path = os.path.join(work, 'prosodie.csv')
    done = set(pd.read_csv(pros_path)['uid']) if os.path.exists(pros_path) else set()
    todo = [c for c in clips if c[0] not in done]
    log(f'{len(todo)} énoncés à mesurer, sur {a.workers} cœurs')
    buf, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(measure, c) for c in todo]
        for i, f in enumerate(as_completed(futs)):
            buf.append(f.result())
            if len(buf) >= 500 or i == len(futs) - 1:
                # colonnes fixes : un bloc avec une erreur a une colonne de plus, ce qui casserait le CSV
                pd.DataFrame(buf).reindex(columns=['uid'] + COLS + ['erreur']).to_csv(pros_path, mode='a', header=not os.path.exists(pros_path), index=False)
                buf = []
                log(f'{i + 1}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)')

    pros = pd.read_csv(pros_path).drop_duplicates('uid').set_index('uid')
    n_err = int(pros['erreur'].notna().sum()) if 'erreur' in pros else 0
    aed = D.aed_texts(pros[COLS], splits['train']['uid'])
    all_uids = pd.concat([df['uid'] for df in splits.values()])
    desc = pd.DataFrame({'uid': all_uids})
    desc['aed'] = desc['uid'].map(aed).fillna('The speaker made such a tone: no voice detected.')
    out = os.path.join(a.racine, 'descriptions', 'desc_meld.csv')
    desc.to_csv(out, index=False)
    log(f'Écrit : {out} ({len(desc)} énoncés, {n_err} erreurs de mesure, '
        f"{(desc['aed'].str.contains('no voice')).sum()} sans voix)")
    print(desc.sample(5, random_state=0).to_string())


if __name__ == '__main__':
    main()
