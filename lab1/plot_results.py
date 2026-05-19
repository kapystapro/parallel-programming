"""
Plot execution time vs matrix size.
"""

import matplotlib.pyplot as plt
import csv

def read_results(filename='results.csv'):
    """Read results from CSV file."""
    sizes = []
    times = []
    
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            sizes.append(int(row['Matrix Size']))
            times.append(float(row['Execution Time (ms)']))
    
    return sizes, times

def plot_graph(sizes, times):
    """Create execution time plot."""
    plt.figure(figsize=(10, 6))
    plt.plot(sizes, times, 'o-', linewidth=2, markersize=8, color='blue')
    plt.xlabel('Matrix Size', fontsize=12)
    plt.ylabel('Execution Time (ms)', fontsize=12)
    plt.title('Matrix Multiplication: Execution Time vs Matrix Size', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('execution_time_graph.png', dpi=300)
    print("Graph saved to 'execution_time_graph.png'")
    plt.show()

def print_table(sizes, times):
    """Print results as a formatted table."""
    print("\n" + "="*50)
    print("RESULTS TABLE")
    print("="*50)
    print(f"{'Matrix Size':<15} {'Time (ms)':<15}")
    print("-"*50)
    
    for i in range(len(sizes)):
        print(f"{sizes[i]:<15} {times[i]:<15.2f}")
    
    print("="*50 + "\n")

def main():
    try:
        sizes, times = read_results('results.csv')
        print_table(sizes, times)
        plot_graph(sizes, times)
        
    except FileNotFoundError:
        print("Error: results.csv not found!")
        print("Run './run_experiments.sh' first.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()