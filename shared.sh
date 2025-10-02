#!/usr/bin/bash

set -euo pipefail

# change accordingly
mvcc_link="C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Tools\MSVC\14.29.30133\bin\Hostx86\x64\link.exe"

CUDA="$1"
NAME="${CUDA%.cu}"
DLL="so/$NAME.dll"

nvcc --shared -o $DLL $CUDA --gpu-architecture=sm_75 -O3
echo "use this:"
cygpath.exe -m `realpath.exe $DLL`
