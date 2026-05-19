import numpy as np
import sys

def verify_matrix_multiplication(input_file, result_file):
    """Verify matrix multiplication using NumPy."""
    with open(input_file, 'r') as f:
        size = int(f.readline().strip())
        A = []
        for _ in range(size):
            row = list(map(float, f.readline().split()))
            A.append(row)
        B = []
        for _ in range(size):
            row = list(map(float, f.readline().split()))
            B.append(row)
    
    with open(result_file, 'r') as f:
        size_result = int(f.readline().strip())
        C = []
        for _ in range(size_result):
            row = list(map(float, f.readline().split()))
            C.append(row)
    
    expected = np.dot(A, B)
    
    max_diff = 0.0
    for i in range(size):
        for j in range(size):
            diff = abs(C[i][j] - expected[i][j])
            max_diff = max(max_diff, diff)
    
    tolerance = 1e-6
    if max_diff < tolerance:
        print(f"✓ Verification PASSED! Max difference: {max_diff:.2e}")
        return True
    else:
        print(f"✗ Verification FAILED! Max difference: {max_diff:.2e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python3 verify_result.py <input_file> <result_file>")
        sys.exit(1)
    
    success = verify_matrix_multiplication(sys.argv[1], sys.argv[2])
    sys.exit(0 if success else 1)