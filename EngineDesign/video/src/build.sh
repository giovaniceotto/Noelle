#!/usr/bin/env bash
# Rebuild the NOELLE explainer video.
#   WORK=/some/scratch/dir ./build.sh
# Needs: ffmpeg, node + playwright chromium, python3 with piper-tts, numpy, cantera, CoolProp,
#        a piper voice (en_US-ryan-high.onnx) in $WORK, and the 3D Builds export:
#        <cad-cli> <copy>/project --built $WORK/built.json
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"; ED="$(cd "$SRC/../.." && pwd)"; OUT="$(cd "$SRC/.." && pwd)"
: "${WORK:?set WORK}"; : "${WALL_TABLES:=$ED/wall_tables.json}"
cd "$WORK"
[ -d node_modules/three ] || npm install three@0.170
python3 "$SRC/narrate.py" "$WORK/audio" "$WORK/en_US-ryan-high.onnx"
(cd "$SRC" && python3 chart_data.py "$WORK/chartdata.json")
python3 - "$ED" "$WALL_TABLES" <<'PY'
import json, sys
ed, wall = sys.argv[1], sys.argv[2]
d = dict(temp=json.load(open(f'{ed}/temperature_tables.json')), wall=json.load(open(wall)),
         chart=json.load(open('chartdata.json')), acou=json.load(open(f'{ed}/acoustics_summary.json')),
         ign=json.load(open(f'{ed}/ignition_results.json')), narr=json.load(open('audio/narration.json')))
json.dump(d, open('data.json', 'w'))
PY
mkdir -p clips stills
node "$SRC/render.mjs" . s01,s05,s09,s13,s17 & node "$SRC/render.mjs" . s02,s06,s10,s14,s18 &
node "$SRC/render.mjs" . s03,s07,s11,s15 & node "$SRC/render.mjs" . s04,s08,s12,s16 & wait
python3 "$SRC/assemble.py" "$WORK" "$OUT"
