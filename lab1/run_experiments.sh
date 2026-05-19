echo "===== Matrix Multiplication Experiments ====="
echo ""

> results.csv
echo "Matrix Size,Execution Time (ms)" > results.csv

SIZES=(200 400 800 1200 1600 2000)

for SIZE in "${SIZES[@]}"; do
    echo "Testing ${SIZE}x${SIZE}..."
    
    ./matrix_multiplication -r -n $SIZE -o "result_${SIZE}.txt" -s "stats_${SIZE}.txt" > /dev/null 2>&1
    
    EXEC_TIME=$(grep "Execution time:" "stats_${SIZE}.txt" | awk '{print $3}')
    
    echo "${SIZE},${EXEC_TIME}" >> results.csv
    
    echo "  Time: ${EXEC_TIME} ms"
done

echo ""
echo "===== Experiments completed! ====="
echo "Run: python3 plot_results.py"