#!/bin/sh
R=/workspace/unimer
cd "$(dirname "$0")/.." || exit 1
pkill -f "for l in A_meld"
rm -rf /root/meld_raw
(
  python scripts/deva_mosei.py --racine $R
  python scripts/deva_akace.py --racine $R
  for l in H_deva_akace G_deva_mosei; do python scripts/lancer.py --lot $l --racine $R; done
) > /workspace/nuit_deva.log 2>&1 &
(
  while pgrep -f "^python scripts/lancer.py --lot [A-E]" > /dev/null; do sleep 30; done
  for l in C_acteurs D_akace F_complements; do python scripts/lancer.py --lot $l --racine $R; done
) > /workspace/nuit_plan.log 2>&1 &
wait
echo "fin : $(date)"
runpodctl stop pod $RUNPOD_POD_ID
