#!/usr/bin/env bash
# Re-render static/videos/teaser.mp4 from the vector Fig. 1.
# usage: tools/animations/teaser/run.sh FIG1_PDF [WORKDIR]
set -euo pipefail
PDF=${1:?usage: run.sh FIG1_PDF [WORKDIR]}
WORK=${2:-/tmp/$USER/anim_teaser}
PY=${PY:-/home/yz3669/.conda/envs/foundationpose/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
"$PY" "$HERE/build_layers.py" "$PDF" "$WORK"
"$PY" "$HERE/render_video.py" "$WORK" --video "$REPO/static/videos/teaser.mp4"
"$PY" "$HERE/render_video.py" "$WORK" --stills "$HERE/keyframes" --times 1.6,3.4,5.0,7.0,10.0
"$PY" "$HERE/render_video.py" "$WORK" --check "$REPO/static/videos/teaser.mp4" --png "$REPO/static/images/teaser.png"
