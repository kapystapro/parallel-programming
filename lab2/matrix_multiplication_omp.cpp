// matrix_multiplication_omp.cpp
#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <cmath>
#include <omp.h>
using namespace std;
using namespace std::chrono;

class MatrixMultiplicationOMP {
private:
    vector<vector<double>> matrixA;
    vector<vector<double>> matrixB;
    vector<vector<double>> result;
    int size;

public:
    MatrixMultiplicationOMP(int n) : size(n) {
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
        cout << "Matrices loaded successfully. Size: " << size << "x" << size << endl;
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

    double multiplyParallel(int numThreads) {
        omp_set_num_threads(numThreads);
        auto start = high_resolution_clock::now();
        
        #pragma omp parallel for collapse(2) schedule(dynamic)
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

    void generateRandomMatrices() {
        srand(42);
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                matrixA[i][j] = static_cast<double>(rand() % 100);
                matrixB[i][j] = static_cast<double>(rand() % 100);
            }
        }
        cout << "Random matrices generated. Size: " << size << "x" << size << endl;
    }

    bool saveResultToFile(const string& filename) {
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

    void saveStatistics(const string& filename, double execTime, int numThreads) {
        ofstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot open statistics file" << endl;
            return;
        }
        
        long operations = 2L * size * size * size;
        double mflops = (operations / execTime) / 1000000.0;
        
        file << "===== OpenMP Matrix Multiplication Statistics =====" << endl;
        file << "Matrix size: " << size << "x" << size << endl;
        file << "Number of threads: " << numThreads << endl;
        file << "Execution time: " << fixed << setprecision(2) << execTime << " ms" << endl;
        file << "Total operations: " << operations << endl;
        file << "Performance: " << fixed << setprecision(2) << mflops << " MFLOPS" << endl;
        file << "===================================================" << endl;
        file.close();
    }

    int getSize() const { return size; }
};

void printUsage(const string& progName) {
    cout << "Usage: " << progName << " [options]" << endl;
    cout << "Options:" << endl;
    cout << "  -i <filename>   Input file with matrices" << endl;
    cout << "  -o <filename>   Output file for result matrix" << endl;
    cout << "  -s <filename>   Statistics output file" << endl;
    cout << "  -n <size>       Matrix size (for random generation)" << endl;
    cout << "  -t <threads>    Number of threads (default: 1)" << endl;
    cout << "  -p              Use parallel mode (OpenMP)" << endl;
    cout << "  -r              Generate random matrices" << endl;
    cout << "  -h              Show this help message" << endl;
}

int main(int argc, char* argv[]) {
    string inputFile = "";
    string outputFile = "result_matrix_omp.txt";
    string statsFile = "statistics_omp.txt";
    int matrixSize = 100;
    int numThreads = 1;
    bool randomMode = false;
    bool parallelMode = false;

    for (int i = 1; i < argc; i++) {
        string arg = argv[i];
        if (arg == "-h") {
            printUsage(argv[0]);
            return 0;
        } else if (arg == "-i" && i + 1 < argc) {
            inputFile = argv[++i];
        } else if (arg == "-o" && i + 1 < argc) {
            outputFile = argv[++i];
        } else if (arg == "-s" && i + 1 < argc) {
            statsFile = argv[++i];
        } else if (arg == "-n" && i + 1 < argc) {
            matrixSize = stoi(argv[++i]);
        } else if (arg == "-t" && i + 1 < argc) {
            numThreads = stoi(argv[++i]);
        } else if (arg == "-p") {
            parallelMode = true;
        } else if (arg == "-r") {
            randomMode = true;
        }
    }

    cout << "===== OpenMP Matrix Multiplication =====" << endl;
    cout << "Mode: " << (parallelMode ? "Parallel" : "Sequential") << endl;
    cout << "Threads: " << numThreads << endl;
    
    MatrixMultiplicationOMP mm(randomMode ? matrixSize : 0);
    
    if (randomMode) {
        mm.generateRandomMatrices();
    } else {
        if (inputFile.empty()) {
            cerr << "Error: Input file not specified. Use -i <filename> or -r for random mode." << endl;
            return 1;
        }
        if (!mm.readMatricesFromFile(inputFile)) {
            return 1;
        }
    }

    double execTime;
    if (parallelMode) {
        cout << "Running parallel multiplication with " << numThreads << " threads..." << endl;
        execTime = mm.multiplyParallel(numThreads);
    } else {
        cout << "Running sequential multiplication..." << endl;
        execTime = mm.multiplySequential();
    }
    
    cout << "Execution time: " << execTime << " ms" << endl;
    
    mm.saveResultToFile(outputFile);
    mm.saveStatistics(statsFile, execTime, numThreads);
    
    cout << "\n===== Performance Summary =====" << endl;
    cout << "Execution time: " << execTime << " ms" << endl;
    cout << "Result saved to: " << outputFile << endl;
    cout << "Statistics saved to: " << statsFile << endl;
    cout << "=================================" << endl;
    
    return 0;
}