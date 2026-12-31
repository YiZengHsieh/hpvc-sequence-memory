#!/bin/bash
# Downloads the public data sets from GitHub into data/.
set -e
cd "$(dirname "$0")"; mkdir -p data; cd data; G=https://raw.githubusercontent.com
for u in karpathy/char-rnn/master/data/tinyshakespeare/input.txt czhuang/JSB-Chorales-dataset/master/Jsb16thSeparated.json \
  biopython/biopython/master/Tests/GenBank/NC_000932.gb brendenlake/omniglot/master/python/strokes_background.zip \
  brendenlake/omniglot/master/python/strokes_evaluation.zip brendenlake/omniglot/master/python/images_evaluation.zip \
  brendenlake/omniglot/master/python/one-shot-classification/all_runs.zip; do curl -sSfLO "$G/$u"; done
for z in *.zip; do mkdir -p "x_${z%.zip}"; python3 -m zipfile -e "$z" "x_${z%.zip}"; done
