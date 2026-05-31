#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <cmath>
#include <mpi.h>
using namespace std;
using namespace std::chrono;

class MatrixMultiplicationMPI {
private:
    vector<vector<double>> matrixA;
    vector<vector<double>> matrixB;
    vector<vector<double>> result;
    int size;
    int rank;
    int numProcesses;

public:
    MatrixMultiplicationMPI(int n, int r, int np) : size(n), rank(r), numProcesses(np) {
        matrixA.resize(n, vector<double>(n, 0.0));
        matrixB.resize(n, vector<double>(n, 0.0));
        result.resize(n, vector<double>(n, 0.0));
    }

    bool readMatricesFromFile(const string& filename) {
        ifstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot open file " << filename << endl;
            return false;
        }
        
        file >> size;
        matrixA.resize(size, vector<double>(size));
        matrixB.resize(size, vector<double>(size));
        result.resize(size, vector<double>(size));
        
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                file >> matrixA[i][j];
        
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                file >> matrixB[i][j];
        
        file.close();
        return true;
    }

    double multiplySequential() {
        auto start = high_resolution_clock::now();
        
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                result[i][j] = 0.0;
                for (int k = 0; k < size; k++) {
                    result[i][j] += matrixA[i][k] * matrixB[k][j];
                }
            }
        }
        
        auto end = high_resolution_clock::now();
        duration<double, milli> elapsed = end - start;
        return elapsed.count();
    }

    double multiplyParallel() {
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        
        // Each process computes a portion of rows
        int rowsPerProcess = size / numProcesses;
        int remainder = size % numProcesses;
        
        int startRow = rank * rowsPerProcess + min(rank, remainder);
        int numRows = rowsPerProcess + (rank < remainder ? 1 : 0);
        int endRow = startRow + numRows;
        
        // Compute assigned rows
        for (int i = startRow; i < endRow; i++) {
            for (int j = 0; j < size; j++) {
                result[i][j] = 0.0;
                for (int k = 0; k < size; k++) {
                    result[i][j] += matrixA[i][k] * matrixB[k][j];
                }
            }
        }
        
        // Gather results from all processes
        vector<int> recvCounts(numProcesses);
        vector<int> displs(numProcesses);
        
        int baseRows = size / numProcesses;
        int rem = size % numProcesses;
        
        for (int i = 0; i < numProcesses; i++) {
            int procRows = baseRows + (i < rem ? 1 : 0);
            recvCounts[i] = procRows * size;
            displs[i] = (i == 0) ? 0 : displs[i-1] + recvCounts[i-1];
        }
        
        // Flatten result matrix for gathering
        vector<double> localResult;
        for (int i = startRow; i < endRow; i++)
            for (int j = 0; j < size; j++)
                localResult.push_back(result[i][j]);
        
        vector<double> allResults(size * size);
        
        MPI_Allgatherv(localResult.data(), localResult.size(), MPI_DOUBLE,
                      allResults.data(), recvCounts.data(), displs.data(), 
                      MPI_DOUBLE, MPI_COMM_WORLD);
        
        // Reconstruct result matrix
        for (int i = 0; i < size; i++)
            for (int j = 0; j < size; j++)
                result[i][j] = allResults[i * size + j];
        
        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();
        return (end - start) * 1000.0; // Convert to milliseconds
    }

    void generateRandomMatrices() {
        srand(42 + rank);
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                matrixA[i][j] = static_cast<double>(rand() % 100);
                matrixB[i][j] = static_cast<double>(rand() % 100);
            }
        }
    }

    void broadcastMatrices() {
        // Broadcast size from root
        MPI_Bcast(&size, 1, MPI_INT, 0, MPI_COMM_WORLD);
        
        if (rank != 0) {
            matrixA.resize(size, vector<double>(size));
            matrixB.resize(size, vector<double>(size));
            result.resize(size, vector<double>(size));
        }
        
        // Broadcast matrices
        for (int i = 0; i < size; i++) {
            MPI_Bcast(matrixA[i].data(), size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            MPI_Bcast(matrixB[i].data(), size, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        }
    }

    bool saveResultToFile(const string& filename) {
        if (rank != 0) return true;
        
        ofstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot create file " << filename << endl;
            return false;
        }
        
        file << size << endl;
        file << fixed << setprecision(6);
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                file << result[i][j] << " ";
            }
            file << endl;
        }
        file.close();
        cout << "Result saved to " << filename << endl;
        return true;
    }

    void saveStatistics(const string& filename, double execTime) {
        if (rank != 0) return;
        
        ofstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot open statistics file" << endl;
            return;
        }
        
        long operations = 2L * size * size * size;
        double mflops = (operations / execTime) / 1000000.0;
        
        file << "===== MPI Matrix Multiplication Statistics =====" << endl;
        file << "Matrix size: " << size << "x" << size << endl;
        file << "Number of processes: " << numProcesses << endl;
        file << "Execution time: " << fixed << setprecision(2) << execTime << " ms" << endl;
        file << "Total operations: " << operations << endl;
        file << "Performance: " << fixed << setprecision(2) << mflops << " MFLOPS" << endl;
        file << "================================================" << endl;
        file.close();
    }

    int getSize() const { return size; }
};

void printUsage(const string& progName, int rank) {
    if (rank != 0) return;
    cout << "Usage: mpirun -np <procs> " << progName << " [options]" << endl;
    cout << "Options:" << endl;
    cout << "  -i <filename>   Input file with matrices" << endl;
    cout << "  -o <filename>   Output file for result matrix" << endl;
    cout << "  -s <filename>   Statistics output file" << endl;
    cout << "  -n <size>       Matrix size (for random generation)" << endl;
    cout << "  -r              Generate random matrices" << endl;
    cout << "  -h              Show this help message" << endl;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    
    int rank, numProcesses;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcesses);
    
    string inputFile = "";
    string outputFile = "result_matrix_mpi.txt";
    string statsFile = "statistics_mpi.txt";
    int matrixSize = 100;
    bool randomMode = false;
    
    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "-h") {
            printUsage(argv[0], rank);
            MPI_Finalize();
            return 0;
        } else if (arg == "-i" && i + 1 < argc) {
            inputFile = argv[++i];
        } else if (arg == "-o" && i + 1 < argc) {
            outputFile = argv[++i];
        } else if (arg == "-s" && i + 1 < argc) {
            statsFile = argv[++i];
        } else if (arg == "-n" && i + 1 < argc) {
            matrixSize = stoi(argv[++i]);
        } else if (arg == "-r") {
            randomMode = true;
        }
    }
    
    if (rank == 0) {
        cout << "===== MPI Matrix Multiplication =====" << endl;
        cout << "Number of processes: " << numProcesses << endl;
    }
    
    MatrixMultiplicationMPI mm(randomMode ? matrixSize : 0, rank, numProcesses);
    
    if (randomMode) {
        if (rank == 0) {
            mm.generateRandomMatrices();
        }
        mm.broadcastMatrices();
    } else {
        if (rank == 0) {
            if (inputFile.empty()) {
                cerr << "Error: Input file not specified. Use -i <filename> or -r for random mode." << endl;
                MPI_Finalize();
                return 1;
            }
            if (!mm.readMatricesFromFile(inputFile)) {
                MPI_Finalize();
                return 1;
            }
        }
        mm.broadcastMatrices();
    }
    
    double execTime;
    if (numProcesses == 1) {
        if (rank == 0) cout << "Running sequential multiplication..." << endl;
        execTime = mm.multiplySequential();
    } else {
        if (rank == 0) cout << "Running parallel multiplication with " << numProcesses << " processes..." << endl;
        execTime = mm.multiplyParallel();
    }
    
    if (rank == 0) {
        cout << "Execution time: " << execTime << " ms" << endl;
        mm.saveResultToFile(outputFile);
        mm.saveStatistics(statsFile, execTime);
        
        cout << "\n===== Performance Summary =====" << endl;
        cout << "Execution time: " << execTime << " ms" << endl;
        cout << "Result saved to: " << outputFile << endl;
        cout << "Statistics saved to: " << statsFile << endl;
        cout << "=================================" << endl;
    }
    
    MPI_Finalize();
    return 0;
}