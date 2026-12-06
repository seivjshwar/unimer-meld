#!/bin/sh
R=/workspace/unimer
cd "$(dirname "$0")/.." || exit 1
kill $(pgrep -o -f "sh scripts/nuit\.sh")
python scripts/deva_akace.py --racine $R
while pgrep -f "sh scripts/nuit\.sh" > /dev/null; do sleep 30; done
for l in H_deva_akace G_deva_mosei; do python scripts/lancer.py --lot $l --racine $R; done
echo "fin : $(date)"
runpodctl stop pod $RUNPOD_POD_ID
