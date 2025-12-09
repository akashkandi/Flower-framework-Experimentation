"""
Run federated learning experiments for CIFAR-10.
Supports both IID and non-IID data distribution.
"""

import os
import sys
import json
import pickle
from datetime import datetime
import flwr as fl
import numpy as np

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from cifar_data import CIFAR10DataPartitioner
from cifar_client import create_cifar_client_fn
from cifar_server import create_cifar_strategy


class CIFAR10ExperimentRunner:
    """Runs CIFAR-10 federated learning experiments"""
    
    def __init__(self, results_dir: str = "../results"):
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)
        self.all_results = []
    
    def run_experiment(
        self,
        num_clients: int,
        num_rounds: int,
        dataset_size: int = 10000,
        iid: bool = False,
        epochs: int = 1,
        batch_size: int = 32
    ):
        """Run a single CIFAR-10 experiment"""
        print(f"\n{'='*60}")
        print(f"CIFAR-10 Experiment: {num_clients} clients, {num_rounds} rounds")
        print(f"Data Distribution: {'IID' if iid else 'Non-IID'}")
        print(f"{'='*60}")
        
        # Load and partition data
        partitioner = CIFAR10DataPartitioner(num_clients=num_clients)
        images, labels = partitioner.load_dataset(subset_size=dataset_size)
        
        if iid:
            client_data = partitioner.partition_iid(images, labels)
        else:
            client_data = partitioner.partition_non_iid(images, labels)
        
        stats = partitioner.get_statistics(client_data)
        
        # Create client function
        client_fn = create_cifar_client_fn(
            client_data,
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Create strategy
        strategy = create_cifar_strategy(
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=min(2, num_clients),
            min_evaluate_clients=min(2, num_clients),
            min_available_clients=num_clients
        )
        
        # Run simulation
        print(f"\nStarting Flower simulation...")
        print(f"  Clients: {num_clients}")
        print(f"  Rounds: {num_rounds}")
        print(f"  Train samples: {stats['total_train_samples']}")
        print(f"  Test samples: {stats['total_test_samples']}")
        
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=num_clients,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
            client_resources={"num_cpus": 1, "num_gpus": 0}
        )
        
        # Get metrics
        metrics_history = strategy.get_metrics_history()
        
        # Prepare result
        result = {
            'experiment_id': f"cifar10_clients_{num_clients}_rounds_{num_rounds}_iid_{iid}",
            'dataset_name': 'cifar10',
            'num_clients': num_clients,
            'num_rounds': num_rounds,
            'iid': iid,
            'dataset_size': dataset_size,
            'data_stats': stats,
            'metrics_history': metrics_history,
            'timestamp': datetime.now().isoformat()
        }
        
        if metrics_history['test_accuracy']:
            final_test_acc = metrics_history['test_accuracy'][-1]
            final_train_acc = metrics_history['train_accuracy'][-1]
            print(f"\nExperiment Complete!")
            print(f"  Final Train Accuracy: {final_train_acc:.4f}")
            print(f"  Final Test Accuracy: {final_test_acc:.4f}")
        
        return result
    
    def run_all_experiments(
        self,
        client_counts: list = [25, 50, 75, 100],
        round_counts: list = [5, 10, 15, 20, 25, 30, 35, 40],
        iid: bool = False,
        dataset_size: int = 10000
    ):
        """Run all experiment combinations"""
        print(f"\n{'#'*60}")
        print(f"Starting All CIFAR-10 Experiments")
        print(f"  Distribution: {'IID' if iid else 'Non-IID'}")
        print(f"  Client counts: {client_counts}")
        print(f"  Round counts: {round_counts}")
        print(f"{'#'*60}\n")
        
        total = len(client_counts) * len(round_counts)
        current = 0
        
        for num_clients in client_counts:
            for num_rounds in round_counts:
                current += 1
                print(f"\nProgress: {current}/{total}")
                
                try:
                    result = self.run_experiment(
                        num_clients=num_clients,
                        num_rounds=num_rounds,
                        dataset_size=dataset_size,
                        iid=iid
                    )
                    self.all_results.append(result)
                    self.save_results()
                except Exception as e:
                    print(f"Error: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        
        print(f"\n{'#'*60}")
        print(f"All CIFAR-10 Experiments Complete!")
        print(f"{'#'*60}\n")
    
    def save_results(self):
        """Save results"""
        pickle_path = os.path.join(self.results_dir, "metrics", "cifar10_results.pkl")
        os.makedirs(os.path.dirname(pickle_path), exist_ok=True)
        with open(pickle_path, 'wb') as f:
            pickle.dump(self.all_results, f)
        
        json_path = os.path.join(self.results_dir, "metrics", "cifar10_results.json")
        json_results = []
        for result in self.all_results:
            json_results.append({
                'experiment_id': result['experiment_id'],
                'num_clients': result['num_clients'],
                'num_rounds': result['num_rounds'],
                'iid': result['iid'],
                'final_train_acc': result['metrics_history']['train_accuracy'][-1] if result['metrics_history']['train_accuracy'] else 0.0,
                'final_test_acc': result['metrics_history']['test_accuracy'][-1] if result['metrics_history']['test_accuracy'] else 0.0,
                'timestamp': result['timestamp']
            })
        
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        print(f"Results saved to {json_path}")


if __name__ == "__main__":
    # Configuration
    CLIENT_COUNTS = [25, 50, 75, 100]
    ROUND_COUNTS = [5, 10, 15, 20, 25, 30, 35, 40]
    
    # Run non-IID experiments (as per results)
    runner = CIFAR10ExperimentRunner(results_dir="../results")
    runner.run_all_experiments(
        client_counts=CLIENT_COUNTS,
        round_counts=ROUND_COUNTS,
        iid=False,  # Non-IID (matches our results)
        dataset_size=10000
    )

