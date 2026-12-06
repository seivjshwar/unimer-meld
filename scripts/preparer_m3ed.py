"""Construit data/m3ed/m3ed.csv à partir de l'annotation officielle de M3ED (dépôt GitHub aim3-ruc/RUCM3ED).

    python scripts/preparer_m3ed.py --racine /workspace/unimer

Une ligne par énoncé : dialogue_id, utt_index, text, emotion (final_main_emo), speaker, dans l'ordre du fichier
(film par film, dialogue par dialogue). unimer_lib.load_m3ed découpe ensuite 70/15/15 par dialogue, dans cet ordre.
"""
import argparse
import json
import os
import urllib.request

import pandas as pd

URL = 'https://raw.githubusercontent.com/aim3-ruc/RUCM3ED/main/annotation.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--racine', required=True)
    a = ap.parse_args()
    out_dir = os.path.join(a.racine, 'data', 'm3ed')
    os.makedirs(out_dir, exist_ok=True)
    ann = json.loads(urllib.request.urlopen(URL, timeout=120).read().decode('utf-8'))
    rows = []
    for movie, dialogues in ann.items():
        for did, dia in dialogues.items():
            names = {k: v.get('Name', k) for k, v in dia.get('SpeakerInfo', {}).items()}
            for i, u in enumerate(dia['Dialog'].values()):
                rows.append({'movie': movie, 'dialogue_id': did, 'utt_index': i, 'text': u['Text'],
                             'emotion': u['EmoAnnotation']['final_main_emo'],
                             'speaker': names.get(u['Speaker'], u['Speaker'])})
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(out_dir, 'm3ed.csv'), index=False)
    print(f'{len(d)} énoncés, {d.dialogue_id.nunique()} dialogues, {d.movie.nunique()} séries')
    print(d.emotion.value_counts().to_string())


if __name__ == '__main__':
    main()
