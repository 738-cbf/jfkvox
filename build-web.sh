#!/bin/sh
set -eu
cd "$(dirname "$0")"

em++ src/vox_engine.cpp src/vox_web.cpp \
    -std=c++17 -O3 --no-entry \
    -sMODULARIZE=1 -sEXPORT_ES6=1 -sENVIRONMENT=worker \
    -sALLOW_MEMORY_GROWTH=1 \
    -sEXPORTED_FUNCTIONS=_malloc,_free,_vox_load,_vox_render,_vox_samples,_vox_error \
    -sEXPORTED_RUNTIME_METHODS=ccall,HEAPU8,HEAPF32 \
    -o docs/vox-core.mjs
