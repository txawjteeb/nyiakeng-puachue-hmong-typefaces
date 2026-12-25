#!/bin/bash
# Builds every font in this repository:  bash sources/build.sh
set -e
cd "$(dirname "$0")/python"
rm -rf ../../build && export NPH_OUT=../../build
python3 build_pixel.py; python3 build_future.py; python3 build_pen.py; python3 build_hand.py; python3 build_brush.py
python3 build_styles.py     # Sans to Tracing, about 30 minutes
python3 ufo_out.py ../../build ../ufo
mkdir -p ../../fonts/ttf ../../fonts/webfonts
cp ../../build/*.ttf ../../fonts/ttf/ && cp ../../build/*.woff2 ../../fonts/webfonts/
rm -rf ../../build __pycache__
python3 fontlib.py ../../fonts/ttf/*.ttf
