#!/bin/sh
# Turns src/fast.cpp into a module Python can import. Run it again after every change to that file.
set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
EXTRA=""
[ "$(uname)" = Darwin ] && EXTRA="-undefined dynamic_lookup"
c++ -O3 -std=c++17 -shared -fPIC -Wall $EXTRA $("$PYTHON" -m pybind11 --includes) src/fast.cpp \
    -o "src/fast$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
