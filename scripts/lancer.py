"""Lance un lot de runs hors notebook (Kaggle, Mac, terminal).

Exemples :
    python scripts/lancer.py --lot test --racine /kaggle/working
    CUDA_VISIBLE_DEVICES=1 python scripts/lancer.py --lot D_akace --part 1 --parts 2 --racine /kaggle/working

Dossiers sous --racine : data/<jeu>, descriptions/desc_<jeu>.csv, sorties/ (runs et sauvegardes).
Un run terminé est sauté ; un run interrompu reprend à sa dernière sauvegarde.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import unimer_lib as U  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lot', required=True)
    ap.add_argument('--racine', required=True)
    ap.add_argument('--model', default='google/gemma-3-4b-it')
    ap.add_argument('--best', default='S2')
    ap.add_argument('--part', type=int, default=0)
    ap.add_argument('--parts', type=int, default=1)
    ap.add_argument('--quick', action='store_true', help='runs très courts, pour tester')
    ap.add_argument('--mosei', action='store_true', help='télécharger d\'abord les annotations de CMU-MOSEI')
    a = ap.parse_args()

    stamp = lambda: time.strftime('%H:%M:%S')
    log = lambda *m: print(f'[{stamp()} | part {a.part}]', *m, flush=True)
    data_dirs = {d: os.path.join(a.racine, 'data', d) for d in U.DATASETS}
    desc_paths = {d: os.path.join(a.racine, 'descriptions', f'desc_{d}.csv') for d in U.DATASETS}
    out = os.path.join(a.racine, 'sorties')
    os.makedirs(out, exist_ok=True)

    if a.mosei:
        log('MOSEI :', U.download_mosei(data_dirs['mosei']))
    hw = U.detect_hardware()
    plan = U.make_plan(a.model, a.best, quick=a.quick)
    log(f"lot {a.lot} : {len(plan[a.lot][a.part::a.parts])} runs pour cette part")
    U.run_lot(a.lot, plan, out, data_dirs, desc_paths, hw, None, a.part, a.parts, log)
    log('terminé')


if __name__ == '__main__':
    main()
