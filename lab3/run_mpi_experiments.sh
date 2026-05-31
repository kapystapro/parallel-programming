
echo "===== MPI Matrix Multiplication Experiments ====="
echo ""

echo "Compiling with MPI support..."
mpic++ -std=c++17 -O2 -o matrix_multiplication_mpi matrix_multiplication_mpi.cpp
if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi
echo "Compilation successful!"
echo ""

RESULTS_FILE="mpi_results.csv"
echo "Matrix Size,Processes,Execution Time (ms),Speedup,Efficiency" > $RESULTS_FILE

SIZES=(200 400 800 1200 1600 2000)

PROCESSES=(1 2 4 8)

declare -A SEQUENTIAL_TIMES

echo "===== Phase 1: Sequential baseline (1 process) ====="
for SIZE in "${SIZES[@]}"; do
    echo "Testing ${SIZE}x${SIZE} (sequential)..."
    mpirun --allow-run-as-root -np 1 ./matrix_multiplication_mpi -r -n $SIZE \
        -o "result_seq_${SIZE}.txt" -s "stats_seq_${SIZE}.txt" > /dev/null 2>&1
    
    EXEC_TIME=$(grep "Execution time: " "stats_seq_${SIZE}.txt" | awk '{print $3}')
    SEQUENTIAL_TIMES[$SIZE]=$EXEC_TIME
    echo "${SIZE},${EXEC_TIME}" >> sequential_baseline_mpi.csv
    echo "  Size: ${SIZE}x${SIZE}, Time: ${EXEC_TIME} ms"
done
echo ""

echo "===== Phase 2: Parallel experiments ====="
for SIZE in "${SIZES[@]}"; do
    SEQ_TIME=${SEQUENTIAL_TIMES[$SIZE]}
    echo "Testing ${SIZE}x${SIZE} matrix..."
    
    for NUM_PROCS in "${PROCESSES[@]}"; do
        if [ $NUM_PROCS -eq 1 ]; then
            continue
        fi
        
        echo "  Processes: ${NUM_PROCS}..."
        mpirun --allow-run-as-root -np $NUM_PROCS ./matrix_multiplication_mpi -r -n $SIZE \
            -o "result_${SIZE}_p${NUM_PROCS}.txt" \
            -s "stats_${SIZE}_p${NUM_PROCS}.txt" > /dev/null 2>&1
        
        EXEC_TIME=$(grep "Execution time: " "stats_${SIZE}_p${NUM_PROCS}.txt" | awk '{print $3}')
        
        SPEEDUP=$(echo "scale=4; $SEQ_TIME / $EXEC_TIME" | bc)
        EFFICIENCY=$(echo "scale=4; ($SPEEDUP / $NUM_PROCS) * 100" | bc)
        
        echo "${SIZE},${NUM_PROCS},${EXEC_TIME},${SPEEDUP},${EFFICIENCY}" >> $RESULTS_FILE
        echo "    Time: ${EXEC_TIME} ms, Speedup: ${SPEEDUP}x, Efficiency: ${EFFICIENCY}%"
    done
    echo ""
done

echo "===== Experiments completed! ====="
echo "Results saved to: $RESULTS_FILE"
echo ""
echo "To visualize results, run:"
echo "  python3 plot_mpi_results.py"