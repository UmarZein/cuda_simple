#!/usr/bin/bash
# Usage: ./compare.sh prog1.cu prog2.cu [profiler]

if [ $# -lt 2 ]; then
    echo "Usage: $0 <prog1.cu> <prog2.cu> [profiler]"
    exit 1
fi

PROFILER="${3:-}"

echo "===== Running $1 ====="
./run_cuda.sh "$1" "$PROFILER" | tee result1.log

echo "===== Running $2 ====="
./run_cuda.sh "$2" "$PROFILER" | tee result2.log

echo "===== Comparison ====="
grep -E "GPU kernel time|Time|throughput" result1.log > tmp1 || true
grep -E "GPU kernel time|Time|throughput" result2.log > tmp2 || true
diff -y tmp1 tmp2 || true

