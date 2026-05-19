"""
Plot OpenMP performance results: speedup, efficiency, execution time.
"""
import matplotlib.pyplot as plt
import csv
import numpy as np

def read_omp_results(filename='omp_results.csv'):
    """Read OpenMP results from CSV file."""
    data = {}
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            size = int(row['Matrix Size'])
            threads = int(row['Threads'])
            time_ms = float(row['Execution Time (ms)'])
            speedup = float(row['Speedup'])
            efficiency = float(row['Efficiency'])
            
            if size not in data:
                data[size] = {'threads': [], 'times': [], 'speedups': [], 'efficiencies': []}
            
            data[size]['threads'].append(threads)
            data[size]['times'].append(time_ms)
            data[size]['speedups'].append(speedup)
            data[size]['efficiencies'].append(efficiency)
    
    return data

def read_sequential_baseline(filename='sequential_baseline.csv'):
    """Read sequential baseline times."""
    sizes = []
    times = []
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            sizes.append(int(row[0]))
            times.append(float(row[1]))
    return sizes, times

def plot_speedup(data):
    """Plot speedup vs number of threads for different matrix sizes."""
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
    
    for idx, (size, values) in enumerate(sorted(data.items())):
        plt.plot(values['threads'], values['speedups'], 'o-', 
                linewidth=2, markersize=8, color=colors[idx],
                label=f'{size}×{size}')
    
    max_threads = max(max(values['threads']) for values in data.values())
    ideal_threads = list(range(1, max_threads + 1))
    plt.plot(ideal_threads, ideal_threads, 'k--', linewidth=2, label='Ideal Speedup')
    
    plt.xlabel('Number of Threads', fontsize=12)
    plt.ylabel('Speedup', fontsize=12)
    plt.title('OpenMP Speedup vs Number of Threads', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks([1, 2, 4, 8])
    plt.tight_layout()
    plt.savefig('speedup_plot.png', dpi=300)
    print("Speedup plot saved to 'speedup_plot.png'")
    plt.show()

def plot_efficiency(data):
    """Plot efficiency vs number of threads for different matrix sizes."""
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
    
    for idx, (size, values) in enumerate(sorted(data.items())):
        plt.plot(values['threads'], values['efficiencies'], 's-', 
                linewidth=2, markersize=8, color=colors[idx],
                label=f'{size}×{size}')
    
    plt.axhline(y=100, color='k', linestyle='--', linewidth=2, label='100% Efficiency')
    
    plt.xlabel('Number of Threads', fontsize=12)
    plt.ylabel('Efficiency (%)', fontsize=12)
    plt.title('OpenMP Parallel Efficiency vs Number of Threads', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.xticks([1, 2, 4, 8])
    plt.ylim(0, 120)
    plt.tight_layout()
    plt.savefig('efficiency_plot.png', dpi=300)
    print("Efficiency plot saved to 'efficiency_plot.png'")
    plt.show()

def plot_execution_time(data):
    """Plot execution time vs matrix size for different thread counts."""
    plt.figure(figsize=(12, 8))
    
    thread_data = {}
    for size, values in data.items():
        for i, threads in enumerate(values['threads']):
            if threads not in thread_data:
                thread_data[threads] = {'sizes': [], 'times': []}
            thread_data[threads]['sizes'].append(size)
            thread_data[threads]['times'].append(values['times'][i])
    
    colors = plt.cm.plasma(np.linspace(0, 1, len(thread_data)))
    
    for idx, (threads, values) in enumerate(sorted(thread_data.items())):
        plt.plot(values['sizes'], values['times'], 'o-', 
                linewidth=2, markersize=8, color=colors[idx],
                label=f'{threads} thread(s)')
    
    plt.xlabel('Matrix Size', fontsize=12)
    plt.ylabel('Execution Time (ms)', fontsize=12)
    plt.title('Execution Time vs Matrix Size (OpenMP)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('omp_execution_time.png', dpi=300)
    print("Execution time plot saved to 'omp_execution_time.png'")
    plt.show()

def print_summary_table(data):
    """Print summary table of results."""
    print("\n" + "="*80)
    print("OPENMP PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Matrix Size':<15} {'Threads':<10} {'Time (ms)':<15} {'Speedup':<12} {'Efficiency (%)':<15}")
    print("-"*80)
    
    for size in sorted(data.keys()):
        values = data[size]
        for i in range(len(values['threads'])):
            print(f"{size:<15} {values['threads'][i]:<10} {values['times'][i]:<15.2f} "
                  f"{values['speedups'][i]:<12.3f} {values['efficiencies'][i]:<15.2f}")
        print("-"*80)
    
    print("="*80 + "\n")

def main():
    try:
        data = read_omp_results('omp_results.csv')
        print_summary_table(data)
        
        plot_speedup(data)
        plot_efficiency(data)
        plot_execution_time(data)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Run './run_omp_experiments.sh' first.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()