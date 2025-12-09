"""
Generate all plots and visualizations from experiment results.
Reads from individual JSON files in results/metrics/ and matches the exact design.

Paths:
- Reads JSON files from: results/metrics/ (relative to FLOWER_CODE folder)
- Writes plots to: results/plots/ (relative to FLOWER_CODE folder)

Run from FLOWER_CODE directory: python generate_plots.py
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
from glob import glob


def load_results_from_individual_files():
    """Load all experiment results from individual JSON files"""
    results_dir = Path("results/metrics")
    
    # Load federated results from individual files
    amazon_results = []
    cifar10_results = []
    
    # Load Amazon files
    amazon_files = list(results_dir.glob("amazon_fed_*_iid.json"))
    for filepath in amazon_files:
        with open(filepath, 'r') as f:
            data = json.load(f)
            # Extract final values and round-by-round data
            if 'test_accuracy' in data and len(data['test_accuracy']) > 0:
                result = {
                    'num_clients': data['num_clients'],
                    'num_rounds': data['num_rounds'],
                    'final_test_acc': data['test_accuracy'][-1],  # Last value
                    'final_test_loss': data['test_loss'][-1] if 'test_loss' in data else data['loss'][-1],
                    'final_train_acc': data['train_accuracy'][-1] if 'train_accuracy' in data else None,
                    'final_train_loss': data['train_loss'][-1] if 'train_loss' in data else None,
                    'metrics_history': {
                        'round': data['round'],
                        'test_accuracy': data['test_accuracy'],
                        'test_loss': data['test_loss'] if 'test_loss' in data else data['loss'],
                        'train_accuracy': data.get('train_accuracy', []),
                        'train_loss': data.get('train_loss', [])
                    }
                }
                amazon_results.append(result)
    
    # Load CIFAR-10 files
    cifar_files = list(results_dir.glob("cifar_fed_*_iid.json"))
    for filepath in cifar_files:
        with open(filepath, 'r') as f:
            data = json.load(f)
            if 'test_accuracy' in data and len(data['test_accuracy']) > 0:
                result = {
                    'num_clients': data['num_clients'],
                    'num_rounds': data['num_rounds'],
                    'final_test_acc': data['test_accuracy'][-1],
                    'final_test_loss': data['test_loss'][-1] if 'test_loss' in data else data['loss'][-1],
                    'final_train_acc': data['train_accuracy'][-1] if 'train_accuracy' in data else None,
                    'final_train_loss': data['train_loss'][-1] if 'train_loss' in data else None,
                    'metrics_history': {
                        'round': data['round'],
                        'test_accuracy': data['test_accuracy'],
                        'test_loss': data['test_loss'] if 'test_loss' in data else data['loss'],
                        'train_accuracy': data.get('train_accuracy', []),
                        'train_loss': data.get('train_loss', [])
                    }
                }
                cifar10_results.append(result)
    
    # Load centralized results
    amazon_centralized = None
    cifar10_centralized = None
    
    centralized_file = results_dir / "amazon_centralized_25epochs.json"
    if centralized_file.exists():
        with open(centralized_file, 'r') as f:
            data = json.load(f)
            if 'final_metrics' in data:
                amazon_centralized = {
                    'final_test_acc': data['final_metrics']['final_test_acc'],
                    'final_train_acc': data['final_metrics']['final_train_acc']
                }
            elif 'accuracy' in data and len(data['accuracy']) > 0:
                # Old format - use last epoch
                amazon_centralized = {
                    'final_test_acc': data['accuracy'][-1] / 100.0,
                    'final_train_acc': data['accuracy'][-1] / 100.0
                }
    
    return amazon_results, cifar10_results, amazon_centralized, cifar10_centralized


def create_all_plots():
    """Create all visualization plots - EXACT SAME STYLING AS MAIN RESULTS"""
    print("Generating all plots from JSON files with matching design...")
    
    amazon_results, cifar10_results, amazon_cent, cifar10_cent = load_results_from_individual_files()
    
    plots_dir = Path("results/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plots for each dataset
    for dataset_name, results, centralized in [
        ("amazon", amazon_results, amazon_cent),
        ("cifar10", cifar10_results, cifar10_cent)
    ]:
        if not results:
            print(f"No results for {dataset_name}, skipping...")
            continue
        
        print(f"\nProcessing {dataset_name} dataset ({len(results)} experiments)...")
        
        # Build round-by-round data from metrics_history
        plot_data = []
        for result in results:
            metrics = result['metrics_history']
            for i, round_num in enumerate(metrics['round']):
                plot_data.append({
                    'round': round_num,
                    'num_clients': result['num_clients'],
                    'num_rounds': result['num_rounds'],
                    'test_accuracy': metrics['test_accuracy'][i],
                    'test_loss': metrics['test_loss'][i]
                })
        
        df_rounds = pd.DataFrame(plot_data)
        df_final = pd.DataFrame(results)
        
        # 1. Accuracy vs Rounds - EXACT SAME STYLE
        plt.figure(figsize=(12, 6))
        for num_clients in sorted(df_final['num_clients'].unique()):
            # Get data for max rounds experiment (40 rounds)
            client_data = df_rounds[(df_rounds['num_clients'] == num_clients) & 
                                  (df_rounds['num_rounds'] == 40)]
            if len(client_data) > 0:
                grouped = client_data.groupby('round')['test_accuracy'].mean().reset_index()
                plt.plot(grouped['round'], grouped['test_accuracy'], 
                        marker='o', label=f'{num_clients} Clients', linewidth=2, markersize=4)
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Test Accuracy', fontsize=12)
        plt.title(f'Test Accuracy vs Rounds - {dataset_name.upper()} Dataset', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = f'accuracy_vs_rounds.png' if dataset_name == 'amazon' else f'cifar10_accuracy_vs_rounds.png'
        plt.savefig(plots_dir / filename, dpi=300)
        plt.close()
        print(f"  Created: {filename}")
        
        # 2. Loss vs Rounds - EXACT SAME STYLE
        plt.figure(figsize=(12, 6))
        for num_clients in sorted(df_final['num_clients'].unique())[::2]:  # Every other for clarity
            client_data = df_rounds[(df_rounds['num_clients'] == num_clients) & 
                                   (df_rounds['num_rounds'] == 40)]
            if len(client_data) > 0:
                grouped = client_data.groupby('round')['test_loss'].mean().reset_index()
                plt.plot(grouped['round'], grouped['test_loss'],
                        marker='o', label=f'{num_clients} Clients', linewidth=2, markersize=4)
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Test Loss', fontsize=12)
        plt.title(f'Test Loss vs Rounds - {dataset_name.upper()} Dataset', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = f'loss_vs_rounds.png' if dataset_name == 'amazon' else f'cifar10_loss_vs_rounds.png'
        plt.savefig(plots_dir / filename, dpi=300)
        plt.close()
        print(f"  Created: {filename}")
        
        # 3. Final Accuracy vs Clients - EXACT SAME STYLE
        plt.figure(figsize=(12, 6))
        for num_rounds in sorted(df_final['num_rounds'].unique())[::2]:  # Show some rounds
            rounds_data = df_final[df_final['num_rounds'] == num_rounds]
            rounds_data = rounds_data.groupby('num_clients')['final_test_acc'].mean().reset_index()
            plt.plot(rounds_data['num_clients'], rounds_data['final_test_acc'],
                    marker='s', label=f'{num_rounds} Rounds', linewidth=2)
        
        plt.xlabel('Number of Clients', fontsize=12)
        plt.ylabel('Final Test Accuracy', fontsize=12)
        plt.title(f'Final Test Accuracy vs Number of Clients - {dataset_name.upper()}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = f'final_accuracy_vs_clients.png' if dataset_name == 'amazon' else f'cifar10_final_accuracy_vs_clients.png'
        plt.savefig(plots_dir / filename, dpi=300)
        plt.close()
        print(f"  Created: {filename}")
        
        # 4. Heatmap - EXACT SAME STYLE
        pivot_data = df_final.groupby(['num_clients', 'num_rounds'])['final_test_acc'].mean().reset_index()
        pivot_table = pivot_data.pivot(index='num_clients', columns='num_rounds', values='final_test_acc')
        
        plt.figure(figsize=(14, 8))
        sns.heatmap(pivot_table, annot=True, fmt='.3f', cmap='YlOrRd', cbar_kws={'label': 'Test Accuracy'})
        plt.xlabel('Number of Rounds', fontsize=12)
        plt.ylabel('Number of Clients', fontsize=12)
        plt.title(f'Test Accuracy Heatmap: Clients vs Rounds - {dataset_name.upper()}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        filename = f'accuracy_heatmap.png' if dataset_name == 'amazon' else f'cifar10_accuracy_heatmap.png'
        plt.savefig(plots_dir / filename, dpi=300)
        plt.close()
        print(f"  Created: {filename}")
        
        # 5. Convergence Analysis - EXACT SAME STYLE
        plt.figure(figsize=(12, 6))
        for num_clients in sorted(df_final['num_clients'].unique()):
            client_data = df_rounds[(df_rounds['num_clients'] == num_clients) & 
                                  (df_rounds['num_rounds'] == 40)]
            if len(client_data) > 0:
                grouped = client_data.groupby('round')['test_accuracy'].mean().reset_index()
                if len(grouped) > 0:
                    final_acc = grouped['test_accuracy'].iloc[-1]
                    grouped['convergence'] = abs(grouped['test_accuracy'] - final_acc)
                    plt.plot(grouped['round'], grouped['convergence'],
                            marker='o', label=f'{num_clients} Clients', linewidth=2, alpha=0.7, markersize=4)
        
        plt.xlabel('Round', fontsize=12)
        plt.ylabel('Convergence (|Accuracy - Final Accuracy|)', fontsize=12)
        plt.title(f'Model Convergence Analysis - {dataset_name.upper()}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        filename = f'convergence_analysis.png' if dataset_name == 'amazon' else f'cifar10_convergence_analysis.png'
        plt.savefig(plots_dir / filename, dpi=300)
        plt.close()
        print(f"  Created: {filename}")
        
        # 6. Centralized vs Federated - EXACT SAME STYLE
        if centralized:
            plt.figure(figsize=(14, 6))
            
            # Left: Accuracy vs Rounds
            plt.subplot(1, 2, 1)
            for num_clients in sorted(df_final['num_clients'].unique()):
                subset = df_final[df_final['num_clients'] == num_clients].sort_values('num_rounds')
                plt.plot(subset['num_rounds'], subset['final_test_acc'] * 100,
                        marker='o', label=f'{num_clients} Clients (FL)', linewidth=2, markersize=4)
            
            plt.axhline(y=centralized['final_test_acc'] * 100,
                       color='r', linestyle='--', linewidth=2.5,
                       label='Centralized (Baseline)', alpha=0.8)
            
            plt.xlabel('Number of Rounds', fontsize=12)
            plt.ylabel('Test Accuracy (%)', fontsize=12)
            plt.title(f'{dataset_name.upper()}: Federated vs Centralized', fontsize=13, fontweight='bold')
            plt.legend(fontsize=9)
            plt.grid(True, alpha=0.3)
            
            # Right: Bar comparison
            plt.subplot(1, 2, 2)
            best_fl = df_final['final_test_acc'].max() * 100
            centralized_acc = centralized['final_test_acc'] * 100
            
            categories = ['Centralized\n(Baseline)', 'Best Federated']
            values = [centralized_acc, best_fl]
            colors = ['#e74c3c', '#3498db']
            
            bars = plt.bar(categories, values, color=colors, alpha=0.7, width=0.6)
            plt.ylabel('Test Accuracy (%)', fontsize=12)
            plt.title(f'{dataset_name.upper()}: Performance Comparison', fontsize=13, fontweight='bold')
            plt.grid(True, alpha=0.3, axis='y')
            
            for bar, val in zip(bars, values):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        f'{val:.2f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
            
            plt.tight_layout()
            filename = f'{dataset_name}_centralized_vs_federated.png'
            plt.savefig(plots_dir / filename, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  Created: {filename}")
    
    print(f"\nAll plots saved to {plots_dir}/")


if __name__ == "__main__":
    create_all_plots()
