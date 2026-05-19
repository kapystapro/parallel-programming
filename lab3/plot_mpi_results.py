"""
Plot MPI performance results: speedup, efficiency, execution time.
"""
import matplotlib.pyplot as plt
import csv
import numpy as np

def read_mpi_results(filename='mpi_results.csv'):
    """Read MPI results from CSV file."""
    data = {}
    with open(filename, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            size = int(row['Matrix Size'])
            procs = int(row['Processes'])
            time_ms = float(row['Execution Time (ms)'])
            speedup = float(row['Speedup'])
            efficiency = float(row['Efficiency'])
            
            if size not in data:
                data[size] = {'processes': [], 'times': [], 'speedups': [], 'efficiencies': []}
            
            data[size]['processes'].append(procs)
            data[size]['times'].append(time_ms)
            data[size]['speedups'].append(speedup)
            data[size]['efficiencies'].append(efficiency)
    
    return data

def read_sequential_baseline(filename='sequential_baseline_mpi.csv'):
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
    """Plot speedup vs number of processes for different matrix sizes."""
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
    
    for idx, (size, values) in enumerate(sorted(data.items())):
        plt.plot(values['processes'], values['speedups'], 'o-', 
                linewidth=2, markersize=8, color=colors[idx],
                label=f'{size}×{size}')
    
    max_procs = max(max(values['processes']) for values in data.values())
    ideal_procs = list(range(1, max_procs + 1))
    plt.plot(ideal_procs, ideal_procs, 'k--', linewidth=2, label='Ideal Speedup')
    
    plt.xlabel('Number of Processes', fontsize=12)
    plt.ylabel('Speedup', fontsize=12)
    plt.title('MPI Speedup vs Number of Processes', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.xticks([1, 2, 4, 8])
    plt.tight_layout()
    plt.savefig('mpi_speedup_plot.png', dpi=300)
    print("Speedup plot saved to 'mpi_speedup_plot.png'")
    plt.show()

def plot_efficiency(data):
    """Plot efficiency vs number of processes for different matrix sizes."""
    plt.figure(figsize=(12, 8))
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(data)))
    
    for idx, (size, values) in enumerate(sorted(data.items())):
        plt.plot(values['processes'], values['efficiencies'], 's-', 
                linewidth=2, markersize=8, color=colors[idx],
                label=f'{size}×{size}')
    
    plt.axhline(y=100, color='k', linestyle='--', linewidth=2, label='100% Efficiency')
    
    plt.xlabel('Number of Processes', fontsize=12)
    plt.ylabel('Efficiency (%)', fontsize=12)
    plt.title('MPI Parallel Efficiency vs Number of Processes', fontsize=14, fontweight='bold')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.xticks([1, 2, 4, 8])
    plt.ylim(0, 120)
    plt.tight_layout()
    plt.savefig('mpi_efficiency_plot.png', dpi=300)
    print("Efficiency plot saved to 'mpi_efficiency_plot.png'")
    plt.show()

def plot_execution_time(data):
    """Plot execution time vs matrix size for different process counts."""
    plt.figure(figsize=(12, 8))
    
    proc_data = {}
    for size, values in data.items():
        for i, procs in enumerate(values['processes']):
            if procs not in proc_data:
                proc_data[procs] = {'sizes': [], 'times': []}
            proc_data[procs]['sizes'].append(size)
            proc_data[procs]['times'].append(values['times'][i])
    
    colors = plt.cm.plasma(np.linspace(0, 1, len(proc_data)))
    
    for idx, (procs, values) in enumerate(sorted(proc_data.items())):
        plt.plot(values['sizes'], values['times'], 'o-', 
                linewidth=2, markersize=8, color=colors[idx],
                label=f'{procs} process(es)')
    
    plt.xlabel('Matrix Size', fontsize=12)
    plt.ylabel('Execution Time (ms)', fontsize=12)
    plt.title('Execution Time vs Matrix Size (MPI)', fontsize=14, fontweight='bold')
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('mpi_execution_time.png', dpi=300)
    print("Execution time plot saved to 'mpi_execution_time.png'")
    plt.show()

def print_summary_table(data):
    """Print summary table of results."""
    print("\n" + "="*80)
    print("MPI PERFORMANCE SUMMARY")
    print("="*80)
    print(f"{'Matrix Size':<15} {'Processes':<12} {'Time (ms)':<15} {'Speedup':<12} {'Efficiency (%)':<15}")
    print("-"*80)
    
    for size in sorted(data.keys()):
        values = data[size]
        for i in range(len(values['processes'])):
            print(f"{size:<15} {values['processes'][i]:<12} {values['times'][i]:<15.2f} "
                  f"{values['speedups'][i]:<12.3f} {values['efficiencies'][i]:<15.2f}")
        print("-"*80)
    
    print("="*80 + "\n")

def main():
    try:
        data = read_mpi_results('mpi_results.csv')
        print_summary_table(data)
        
        plot_speedup(data)
        plot_efficiency(data)
        plot_execution_time(data)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Run './run_mpi_experiments.sh' first.")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()