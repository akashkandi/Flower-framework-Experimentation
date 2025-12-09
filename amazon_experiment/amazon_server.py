"""
Flower Server for Amazon Reviews with metrics collection.
"""

import flwr as fl
from flwr.server.strategy import FedAvg
from flwr.common import Metrics
from typing import Dict, List, Tuple, Optional
import numpy as np


class AmazonMetricsStrategy(FedAvg):
    """Custom strategy that collects metrics"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.metrics_history = {
            'round': [],
            'train_loss': [],
            'train_accuracy': [],
            'test_loss': [],
            'test_accuracy': [],
            'num_clients': []
        }
        self.current_round = -1
    
    def aggregate_fit(
        self,
        rnd: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.FitRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[fl.common.Parameters], Dict[str, fl.common.Scalar]]:
        """Aggregate training results"""
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(rnd, results, failures)
        
        train_losses = []
        train_accuracies = []
        num_samples = []
        
        for _, fit_res in results:
            if fit_res.metrics:
                if "loss" in fit_res.metrics:
                    train_losses.append(fit_res.metrics["loss"])
                if "accuracy" in fit_res.metrics:
                    train_accuracies.append(fit_res.metrics["accuracy"])
                if "num_examples" in fit_res.metrics:
                    num_samples.append(fit_res.metrics["num_examples"])
        
        if train_losses and num_samples:
            total_samples = sum(num_samples)
            weighted_train_loss = sum(l * n for l, n in zip(train_losses, num_samples)) / total_samples
            weighted_train_acc = sum(a * n for a, n in zip(train_accuracies, num_samples)) / total_samples if train_accuracies else 0.0
        else:
            weighted_train_loss = train_losses[0] if train_losses else 0.0
            weighted_train_acc = train_accuracies[0] if train_accuracies else 0.0
        
        self.current_round = rnd
        self.metrics_history['round'].append(rnd)
        self.metrics_history['train_loss'].append(weighted_train_loss)
        self.metrics_history['train_accuracy'].append(weighted_train_acc)
        self.metrics_history['num_clients'].append(len(results))
        
        return aggregated_parameters, aggregated_metrics
    
    def aggregate_evaluate(
        self,
        rnd: int,
        results: List[Tuple[fl.server.client_proxy.ClientProxy, fl.common.EvaluateRes]],
        failures: List[BaseException],
    ) -> Tuple[Optional[float], Dict[str, fl.common.Scalar]]:
        """Aggregate evaluation results"""
        aggregated_loss, aggregated_metrics = super().aggregate_evaluate(rnd, results, failures)
        
        test_losses = []
        test_accuracies = []
        num_samples = []
        
        for _, eval_res in results:
            if eval_res.metrics:
                if "loss" in eval_res.metrics:
                    test_losses.append(eval_res.metrics["loss"])
                if "accuracy" in eval_res.metrics:
                    test_accuracies.append(eval_res.metrics["accuracy"])
                if "num_examples" in eval_res.metrics:
                    num_samples.append(eval_res.metrics["num_examples"])
        
        if test_losses and num_samples:
            total_samples = sum(num_samples)
            weighted_test_loss = sum(l * n for l, n in zip(test_losses, num_samples)) / total_samples
            weighted_test_acc = sum(a * n for a, n in zip(test_accuracies, num_samples)) / total_samples if test_accuracies else 0.0
        else:
            weighted_test_loss = test_losses[0] if test_losses else 0.0
            weighted_test_acc = test_accuracies[0] if test_accuracies else 0.0
        
        if self.current_round == rnd:
            self.metrics_history['test_loss'].append(weighted_test_loss)
            self.metrics_history['test_accuracy'].append(weighted_test_acc)
        
        return aggregated_loss, aggregated_metrics
    
    def get_metrics_history(self) -> Dict:
        """Return collected metrics"""
        return self.metrics_history


def create_amazon_strategy(
    fraction_fit: float = 1.0,
    fraction_evaluate: float = 1.0,
    min_fit_clients: int = 2,
    min_evaluate_clients: int = 2,
    min_available_clients: int = 2
) -> AmazonMetricsStrategy:
    """Create Amazon strategy"""
    return AmazonMetricsStrategy(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_evaluate,
        min_fit_clients=min_fit_clients,
        min_evaluate_clients=min_evaluate_clients,
        min_available_clients=min_available_clients,
        on_fit_config_fn=lambda rnd: {"epochs": 1},
        on_evaluate_config_fn=lambda rnd: {}
    )

