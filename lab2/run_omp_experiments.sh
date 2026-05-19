echo "===== OpenMP Matrix Multiplication Experiments ====="
echo ""

clang++ -std=c++17 -O2 -Xpreprocessor -fopenmp -lomp \
  -I/opt/homebrew/opt/libomp/include \
  -L/opt/homebrew/opt/libomp/lib \
  -o matrix_multiplication_omp matrix_multiplication_omp.cpp

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi
echo "Compilation successful!"
echo ""

RESULTS_FILE="omp_results.csv"
echo "Matrix Size,Threads,Execution Time (ms),Speedup,Efficiency" > $RESULTS_FILE

SIZES=(200 400 800 1200 1600 2000)
THREADS=(1 2 4 8)

declare -A SEQUENTIAL_TIMES

echo "===== Phase 1: Sequential baseline (1 thread) ====="
for SIZE in "${SIZES[@]}"; do
    echo "Testing ${SIZE}x${SIZE} (sequential)..."
    ./matrix_multiplication_omp -r -n $SIZE -o "result_seq_${SIZE}.txt" -s "stats_seq_${SIZE}.txt" > /dev/null 2>&1
    
    EXEC_TIME=$(grep "Execution time: " "stats_seq_${SIZE}.txt" | awk '{print $3}')
    SEQUENTIAL_TIMES[$SIZE]=$EXEC_TIME
    echo "${SIZE},${EXEC_TIME}" >> sequential_baseline.csv
    echo "  Size: ${SIZE}x${SIZE}, Time: ${EXEC_TIME} ms"
done
echo ""

echo "===== Phase 2: Parallel experiments ====="
for SIZE in "${SIZES[@]}"; do
    SEQ_TIME=${SEQUENTIAL_TIMES[$SIZE]}
    echo "Testing ${SIZE}x${SIZE} matrix..."
    
    for NUM_THREADS in "${THREADS[@]}"; do
        if [ $NUM_THREADS -eq 1 ]; then continue; fi
        
        echo "  Threads: ${NUM_THREADS}..."
        ./matrix_multiplication_omp -r -n $SIZE -t $NUM_THREADS -p \
            -o "result_${SIZE}_t${NUM_THREADS}.txt" \
            -s "stats_${SIZE}_t${NUM_THREADS}.txt" > /dev/null 2>&1
        
        EXEC_TIME=$(grep "Execution time: " "stats_${SIZE}_t${NUM_THREADS}.txt" | awk '{print $3}')
        SPEEDUP=$(echo "scale=4; $SEQ_TIME / $EXEC_TIME" | bc)
        EFFICIENCY=$(echo "scale=4; ($SPEEDUP / $NUM_THREADS) * 100" | bc)
        
        echo "${SIZE},${NUM_THREADS},${EXEC_TIME},${SPEEDUP},${EFFICIENCY}" >> $RESULTS_FILE
        echo "    Time: ${EXEC_TIME} ms, Speedup: ${SPEEDUP}x, Efficiency: ${EFFICIENCY}%"
    done
    echo ""
done

echo "===== Experiments completed! ====="
echo "Results saved to: $RESULTS_FILE"
echo "Run: python3 plot_omp_results.py"