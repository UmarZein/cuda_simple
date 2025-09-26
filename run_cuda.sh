#!/usr/bin/bash
# Usage: ./run_cuda.sh file.cu [profiler]
# Example: ./run_cuda.sh vec_add.cu nvprof

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <.cu main file> [default|full]"
    exit 1
fi

SRC="$1"
NAME="${SRC%.cu}"
EXE="bin/$NAME"
PROFILER="${2:-}"

echo "[*] Compiling $SRC -> $EXE"
nvcc -O3 -lineinfo "$SRC" -o "$EXE" --gpu-architecture=sm_75
rm "bin/$NAME.exp" "bin/$NAME.lib"

echo "[*] Running $EXE"

case "$PROFILER" in
    "" )
        # Just run normally
        ./"$EXE"
        ;;
    full )
        sudo ncu.bat --set full --target-processes all ./"$EXE"
        ;;
    default )
        sudo ncu.bat --section LaunchStats --section SpeedOfLight ./"$EXE"
        ;;
    * )
        echo "Unknown profiler: $PROFILER"
        exit 1
        ;;
esac

