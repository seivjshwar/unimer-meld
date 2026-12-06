"""Descriptions de la voix (AED, à la manière de DEVA) pour AkaCE.

    python scripts/deva_akace.py --racine /workspace/unimer

Le dépôt d'AkaCE renvoie à un dossier Google Drive (audio et vidéo des 21 films) ; le fichier d'annotations
donne, pour chaque énoncé, le film (Movie ID) et ses bornes en secondes (start_seconds, end_seconds).

1. Film par film (dossier audio/full_movie_audios, 21 mp3, 1,3 Go en tout) : télécharge le film sur le disque local, découpe chaque énoncé (ffmpeg), mesure hauteur,
   intensité, jitter et shimmer (openSMILE, eGeMAPS), puis supprime le film.
2. Tertiles du jeu d'ENTRAÎNEMENT -> <racine>/descriptions/desc_akace.csv (uid, aed).
Licence d'AkaCE : ces fichiers dérivés restent sur la machine (pas de publication).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))

# Dossier audio/full_movie_audios du Drive des auteurs : Movie ID -> (identifiant Drive, nom du fichier mp3)
MOVIES = {
    1: ('1QlE-PRe-ZC4hVwHgF_VY3W59ULAQXxiP', 'kae'),
    2: ('1S1ZXdt7kTtBJvEtvt6Cx18jvuvys_Mz1', 'kyeiwaa_bohye_bone'),
    3: ('1HkEijt_9XyTFlDVB94aPIMdMT4F_j-EB', 'kyeiwaa_bohye_bone_2'),
    4: ('1n0pesrDwJzBr78juD707qB1XPJRtlbhK', 'kyeiwaa_aware_3'),
    5: ('15Idggb18g7XYtxcR4U4tydM6TntzVtxY', 'king_solomon'),
    6: ('1Jc3aoiGPrhkf65gp-Tf3DLTTWHhq44O1', 'mason_hene'),
    7: ('1MC9C_tC3xEWPM4Syd5gkKu6d3SNx0Knj', 'asore_panin'),
    8: ('1PQJXi2vwNAzIy4UV5V_dkK9tdjCSH-gN', 'enye_menia_2'),
    9: ('1lp_F_h6rad6gN6eOE908FYt9YrlkAvdF', 'kae_2'),
    10: ('1Al1AoCN5IbSrVgkUIX6ArR2MHylshnHb', 'pastor_blinks_2'),
    11: ('1ijXU1vR0m4qA4dfjlbbCXdDi6dj2EUSj', 'yaw_dabo_goliath_beko'),
    12: ('1zlT6RN_QIB0Lu6qMrrMgwUrzFkamnX5q', 'kokotako'),
    13: ('1MUYTJioKuQyPDCYNplOxI0gUMcYqelUk', 'me_sofo_anyim_me_yere'),
    14: ('1k3GYFha1QJ_lEHsr8d7HUjnXMyAKgfzX', 'nipa_trimu'),
    15: ('1ttV3bv_7r3lBLu7duhTmjjrKg0KIyq_h', 'abrokyire_asetena_episode_2'),
    16: ('1IV3FnkWGThTHHDIeyxcPx4UZhhBCaTk_', 'abrokyire_yonko_part_1_2016'),
    17: ('1rdNTy0-7SMxRasTnExZA05Q19wlm6iZ7', 'abrokyire_mmaa_bi_nye'),
    18: ('1MNRSIHWFD6O_bE1OKdUWOH049vhI_NjU', 'obi_nteasea_part_3'),
    19: ('1SiKErhnXBMEfLTByPlkBodO79dUXkPFQ', 'obi_nteasea_part_4'),
    20: ('1hPIDUNJ-T5F84Apc1MBuJs-NJsye7iMT', 'nti_bosom_wo_nkwa'),
    21: ('1l0KHkzGM1sMdlt1OlGSXP39YRT_XWzE-', 'nti_bosom_wo_nkwa_2'),
}
COLS = ['pitch', 'loudness', 'jitter', 'shimmer']


def log(*m):
    print(time.strftime('[%H:%M:%S]'), *m, flush=True)


def ensure_tools():
    if shutil.which('ffmpeg') is None:
        subprocess.run('apt-get update -qq && apt-get install -y -qq ffmpeg > /dev/null', shell=True, check=True)
    for mod, pkg in [('opensmile', 'opensmile'), ('gdown', 'gdown>=5.1')]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=True)


def bornes(raw):
    """uid -> (début, fin) en secondes. Les heures sont notées à la seconde près : on prolonge la fin d'une
    seconde pour couvrir l'énoncé. Film 13 : les champs « 00m:01s:12ms » sont en réalité minutes:secondes,
    décalés d'un cran (sa fin serait sinon à 2 s) ; on les relit comme tels."""
    out = {}
    for i, r in raw.iterrows():
        s, e = float(r['start_seconds']), float(r['end_seconds'])
        if int(r['Movie ID']) == 13:
            def lire(t):
                m = re.match(r'(\d+)m:(\d+)s:(\d+)ms', str(t).strip())
                return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else float('nan')
            s, e = lire(r['Start Time']), lire(r['End Time'])
        out[f'ak_{i}'] = (s, e + 1.0)
    return out


def measure(args):
    uid, media, start, end = args
    import deva_descriptions as D
    tmp = tempfile.mkdtemp()
    try:
        wav = os.path.join(tmp, 'a.wav')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', f'{start:.3f}', '-to', f'{end:.3f}',
                        '-i', media, '-vn', '-ac', '1', '-ar', '16000', wav], check=True)
        return {'uid': uid, **D.prosody(wav)}
    except Exception as e:
        return {'uid': uid, **{c: float('nan') for c in COLS}, 'erreur': str(e)[:200]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--racine', required=True)
    ap.add_argument('--brut', default='/root/akace_raw')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()

    ensure_tools()                       # avant les imports : gdown et openSMILE peuvent manquer
    import gdown
    import pandas as pd
    import unimer_lib as U
    import deva_descriptions as D

    data_dir = os.path.join(a.racine, 'data', 'akace')
    splits = U.load_dataset('akace', data_dir)
    utts = pd.concat(splits.values(), ignore_index=True)
    raw = pd.read_csv(os.path.join(data_dir, 'akace.csv'), **U.NA)
    t = bornes(raw)
    utts['t0'] = utts['uid'].map(lambda u: t[u][0])
    utts['t1'] = utts['uid'].map(lambda u: t[u][1])
    log(f'{len(utts)} énoncés, {utts["movie"].nunique()} films')

    work = os.path.join(a.racine, 'descriptions', 'akace')
    os.makedirs(work, exist_ok=True)
    pros_path = os.path.join(work, 'prosodie.csv')
    done = set(pd.read_csv(pros_path)['uid']) if os.path.exists(pros_path) else set()
    os.makedirs(a.brut, exist_ok=True)
    for m, (fid, title) in MOVIES.items():
        g = utts[(utts['movie'].astype(int) == m) & ~utts['uid'].isin(done)]
        if g.empty:
            continue
        local = os.path.join(a.brut, f'{title}.mp3')
        log(f'Film {m} ({title}) : téléchargement')
        if not gdown.download(id=fid, output=local, quiet=True):
            log(f'Film {m} : téléchargement refusé par Google Drive, film sauté')
            continue
        jobs = [(r.uid, local, float(r.t0), float(r.t1)) for r in g.itertuples()]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(measure, jobs))
        pd.DataFrame(res).reindex(columns=['uid'] + COLS + ['erreur']).to_csv(
            pros_path, mode='a', header=not os.path.exists(pros_path), index=False)
        os.remove(local)
        log(f'Film {m} : {len(res)} énoncés mesurés, {sum("erreur" in r for r in res)} erreurs')

    pros = pd.read_csv(pros_path).drop_duplicates('uid').set_index('uid')
    aed = D.aed_texts(pros[COLS], splits['train']['uid'])
    desc = pd.DataFrame({'uid': utts['uid']})
    desc['aed'] = desc['uid'].map(aed).fillna('The speaker made such a tone: no voice detected.')
    out = os.path.join(a.racine, 'descriptions', 'desc_akace.csv')
    desc.to_csv(out, index=False)
    log(f"Écrit : {out} ({len(desc)} énoncés, {int(pros['erreur'].notna().sum())} erreurs, "
        f"{desc['aed'].str.contains('no voice').sum()} sans voix)")
    print(desc.sample(5, random_state=0).to_string())


if __name__ == '__main__':
    main()
