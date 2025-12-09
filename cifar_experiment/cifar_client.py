"""
Flower Client for CIFAR-10 Federated Learning.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import flwr as fl
from typing import Dict, List, Tuple
import numpy as np
import sys
import os

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cifar_model import CIFAR10Model
from cifar_data import CIFAR10Dataset


class CIFAR10Client(fl.client.NumPyClient):
    """Flower client for CIFAR-10"""
    
    def __init__(
        self,
        client_id: int,
        train_data: List,
        train_labels: List[int],
        test_data: List,
        test_labels: List[int],
        epochs: int = 1,
        batch_size: int = 32,
        learning_rate: float = 0.001
    ):
        self.client_id = client_id
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model
        self.model = CIFAR10Model().to(self.device)
        
        # Data transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        self.train_dataset = CIFAR10Dataset(train_data, train_labels, transform)
        self.test_dataset = CIFAR10Dataset(test_data, test_labels, transform)
        
        self.train_loader = DataLoader(self.train_dataset, batch_size=batch_size, shuffle=True)
        self.test_loader = DataLoader(self.test_dataset, batch_size=batch_size, shuffle=False)
        
        # Optimizer and loss
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
    
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """Return model parameters"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]
    
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        """Set model parameters"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = {k: torch.tensor(v) for k, v in params_dict}
        self.model.load_state_dict(state_dict, strict=False)
    
    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """Train the model on local data"""
        self.set_parameters(parameters)
        
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for epoch in range(self.epochs):
            for batch in self.train_loader:
                images = batch['image'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(self.train_loader) if len(self.train_loader) > 0 else 0.0
        
        return self.get_parameters({}), len(self.train_dataset), {
            "loss": float(avg_loss),
            "accuracy": float(accuracy)
        }
    
    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        """Evaluate the model on local test data"""
        self.set_parameters(parameters)
        
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in self.test_loader:
                images = batch['image'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0
        
        return float(avg_loss), len(self.test_dataset), {
            "accuracy": float(accuracy),
            "loss": float(avg_loss)
        }


def create_cifar_client_fn(
    client_data: Dict,
    epochs: int = 1,
    batch_size: int = 32
):
    """Factory function to create CIFAR-10 clients"""
    def client_fn(cid: str) -> CIFAR10Client:
        client_id = int(cid)
        return CIFAR10Client(
            client_id=client_id,
            train_data=client_data[client_id]['train_data'],
            train_labels=client_data[client_id]['train_labels'],
            test_data=client_data[client_id]['test_data'],
            test_labels=client_data[client_id]['test_labels'],
            epochs=epochs,
            batch_size=batch_size
        )
    return client_fn

