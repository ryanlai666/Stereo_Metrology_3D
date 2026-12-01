#!/usr/bin/env bash
# Download the public datasets used by this project into data/raw (about 0.45 GB in total).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW/opencv_stereo" "$RAW/middlebury" "$RAW/bal"
get() { # url dest
  if [ ! -s "$2" ]; then curl -sSL --retry 3 --max-time 900 -o "$2.part" "$1" && mv "$2.part" "$2"; fi
}
# 1. OpenCV sample stereo chessboard pairs (left/right 01-14; 10 does not exist upstream)
for i in 01 02 03 04 05 06 07 08 09 11 12 13 14; do
  for s in left right; do get "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/${s}${i}.jpg" "$RAW/opencv_stereo/${s}${i}.jpg"; done
done
# 2. Middlebury 2014 / MiddEval3 training data (quarter + half resolution) with GT
for f in MiddEval3-data-Q.zip MiddEval3-GT0-Q.zip MiddEval3-data-H.zip MiddEval3-GT0-H.zip; do
  get "https://vision.middlebury.edu/stereo/submit3/zip/$f" "$RAW/middlebury/$f"
done
# 3. Middlebury 2014 scenes with imperfect rectification
for s in Adirondack Motorcycle Piano; do
  get "https://vision.middlebury.edu/stereo/data/scenes2014/zip/${s}-imperfect.zip" "$RAW/middlebury/${s}-imperfect.zip"
done
# 4. Bundle Adjustment in the Large (BAL) problems
get https://grail.cs.washington.edu/projects/bal/data/ladybug/problem-49-7776-pre.txt.bz2 "$RAW/bal/problem-49-7776-pre.txt.bz2"
get https://grail.cs.washington.edu/projects/bal/data/trafalgar/problem-21-11315-pre.txt.bz2 "$RAW/bal/problem-21-11315-pre.txt.bz2"
get https://grail.cs.washington.edu/projects/bal/data/dubrovnik/problem-16-22106-pre.txt.bz2 "$RAW/bal/problem-16-22106-pre.txt.bz2"
# unpack
cd "$RAW/middlebury"
for z in *.zip; do unzip -qn "$z"; done
cd "$RAW"
find . -type f \( -name "*.zip" -o -name "*.bz2" -o -name "*.jpg" \) -print0 | sort -z | xargs -0 sha256sum > "$RAW/SHA256SUMS.txt"
du -sh "$RAW"
