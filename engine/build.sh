#!/bin/bash
# builds the engine for RTX PRO 6000 Blackwell cards, needs CUDA 13 and gcc. Not needed to run KALAMOS
cd "$(dirname "$0")" || exit 1
gcc -std=c11 -O3 -D_GNU_SOURCE -fPIC -c studio_safetensors.c -o studio_safetensors.o || exit 1
nvcc -gencode arch=compute_120,code=sm_120 -O3 -std=c++17 --use_fast_math -w -Xcompiler -fPIC -I . -shared -cudart shared studio_safetensors.o studiofast.cu -lm -o studiofast.so || exit 1
rm -f studio_safetensors.o; echo built
