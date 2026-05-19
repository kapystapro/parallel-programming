#include <iostream>
#include <fstream>
#include <cstdlib>
#include <ctime>
#include <iomanip>

using namespace std;

int main(int argc, char* argv[]) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <size> <output_file>" << endl;
        return 1;
    }
    
    int size = atoi(argv[1]);
    string filename = argv[2];
    
    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot create file " << filename << endl;
        return 1;
    }
    
    srand(42); 
    
    file << size << endl;
    file << fixed << setprecision(6);
    
    cout << "Generating matrix A (" << size << "x" << size << ")..." << endl;
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            file << (rand() % 100) << " ";
        }
        file << endl;
    }
    
    cout << "Generating matrix B (" << size << "x" << size << ")..." << endl;
    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            file << (rand() % 100) << " ";
        }
        file << endl;
    }
    
    file.close();
    cout << "Matrices saved to " << filename << endl;
    
    return 0;
}