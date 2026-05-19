#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <string>
#include <cmath>

using namespace std;
using namespace std::chrono;

class MatrixMultiplication {
private:
    vector<vector<double>> matrixA;
    vector<vector<double>> matrixB;
    vector<vector<double>> result;
    int size;
    
public:
    MatrixMultiplication(int n) : size(n) {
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
        
        for (size_t i = 0; i < static_cast<size_t>(size); i++)
            for (size_t j = 0; j < static_cast<size_t>(size); j++)
                file >> matrixA[i][j];
        
        for (size_t i = 0; i < static_cast<size_t>(size); i++)
            for (size_t j = 0; j < static_cast<size_t>(size); j++)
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
    
    void saveStatistics(const string& filename, double execTime) {
        ofstream file(filename);
        if (!file.is_open()) {
            cerr << "Error: Cannot open statistics file" << endl;
            return;
        }
        
        long operations = 2L * size * size * size;
        double mflops = (operations / execTime) / 1000000.0;
        
        file << "===== Matrix Multiplication Statistics =====" << endl;
        file << "Matrix size: " << size << "x" << size << endl;
        file << "Execution time: " << fixed << setprecision(2) << execTime << " ms" << endl;
        file << "Total operations: " << operations << endl;
        file << "Performance: " << fixed << setprecision(2) << mflops << " MFLOPS" << endl;
        file << "============================================" << endl;
        
        file.close();
    }
    
    void generateRandomMatrices() {
        srand(42);
        for (size_t i = 0; i < static_cast<size_t>(size); i++) {
            for (size_t j = 0; j < static_cast<size_t>(size); j++) {
                matrixA[i][j] = static_cast<double>(rand() % 100);
                matrixB[i][j] = static_cast<double>(rand() % 100);
            }
        }
        cout << "Random matrices generated. Size: " << size << "x" << size << endl;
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
    cout << "  -r              Generate random matrices" << endl;
    cout << "  -h              Show this help message" << endl;
}

int main(int argc, char* argv[]) {
    string inputFile = "";
    string outputFile = "result_matrix.txt";
    string statsFile = "statistics.txt";
    int matrixSize = 100;
    bool randomMode = false;
    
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
        } else if (arg == "-r") {
            randomMode = true;
        }
    }
    
    cout << "===== Sequential Matrix Multiplication =====" << endl;
    
    MatrixMultiplication mm(randomMode ? matrixSize : 0);
    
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
    
    cout << "Running sequential multiplication..." << endl;
    double execTime = mm.multiplySequential();
    cout << "Execution time: " << execTime << " ms" << endl;
    
    mm.saveResultToFile(outputFile);
    mm.saveStatistics(statsFile, execTime);
    
    cout << "\n===== Performance Summary =====" << endl;
    cout << "Execution time: " << execTime << " ms" << endl;
    cout << "Result saved to: " << outputFile << endl;
    cout << "Statistics saved to: " << statsFile << endl;
    cout << "=================================" << endl;
    
    return 0;
}