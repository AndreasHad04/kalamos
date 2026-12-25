#!/bin/bash
# builds the engine for RTX PRO 6000 Blackwell cards, needs CUDA 13 and gcc. Not needed to run KALAMOS
cd "$(dirname "$0")" || exit 1
for p in gcc nvcc; do command -v $p > /dev/null || { echo "$p was not found, the engine needs gcc and the CUDA 13 toolkit in the PATH"; exit 1; }; done
gcc -std=c11 -O3 -D_GNU_SOURCE -fPIC -c studio_safetensors.c -o studio_safetensors.o || exit 1
nvcc -gencode arch=compute_120,code=sm_120 -O3 -std=c++17 --use_fast_math -w -Xcompiler -fPIC -I . -shared -cudart shared studio_safetensors.o studiofast.cu -lm -o studiofast.so || exit 1
rm -f studio_safetensors.o
# the installed program looks for it here
v=$(sed -n "s/^__version__ = '\(.*\)'/\1/p" ../kalamos/__init__.py); d=${KALAMOS_HOME:-$HOME/.cache/kalamos}/engine
mkdir -p "$d" && cp studiofast.so "$d/studiofast-$v.so" || exit 1
echo "built, kalamos finds it as $d/studiofast-$v.so"
