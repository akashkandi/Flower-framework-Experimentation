"""
Centralized Training Baseline for CIFAR-10.
Trains the same model on all data together (no federated learning).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from cifar_experiment.cifar_model import CIFAR10Model
from cifar_experiment.cifar_data import CIFAR10Dataset
import numpy as np
from typing import Dict, List
import os
import json
from datetime import datetime


def train_centralized_cifar10(
    dataset_size: int = 10000,
    epochs: int = 30,
    batch_size: int = 32,
    learning_rate: float = 0.001
) -> Dict:
    """
    Train CIFAR-10 model in centralized manner (all data together).
    
    Returns:
        Dictionary with training history and final metrics
    """
    print("="*60)
    print("CENTRALIZED TRAINING - CIFAR-10")
    print("="*60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading CIFAR-10 dataset...")
    cifar10_train = datasets.CIFAR10(
        root='./data',
        train=True,
        download=True,
        transform=None
    )
    
    cifar10_test = datasets.CIFAR10(
        root='./data',
        train=False,
        download=True,
        transform=None
    )
    
    # Convert to numpy
    train_images = np.array([np.array(img) for img, _ in cifar10_train])
    train_labels = [label for _, label in cifar10_train]
    test_images = np.array([np.array(img) for img, _ in cifar10_test])
    test_labels = [label for _, label in cifar10_test]
    
    # Limit dataset size if specified
    if dataset_size:
        indices = np.random.choice(len(train_images), dataset_size, replace=False)
        train_images = train_images[indices]
        train_labels = [train_labels[i] for i in indices]
    
    print(f"Train samples: {len(train_images)}")
    print(f"Test samples: {len(test_images)}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    train_dataset = CIFAR10Dataset(train_images, train_labels, train_transform)
    test_dataset = CIFAR10Dataset(test_images, test_labels, test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    model = CIFAR10Model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training history
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_loss': [],
        'test_accuracy': [],
        'epoch': []
    }
    
    # Training loop
    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch in train_loader:
            images = batch['image'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
        
        train_acc = train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Evaluate
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for batch in test_loader:
                images = batch['image'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_acc = test_correct / test_total
        avg_test_loss = test_loss / len(test_loader)
        
        # Store history
        history['epoch'].append(epoch + 1)
        history['train_loss'].append(avg_train_loss)
        history['train_accuracy'].append(train_acc)
        history['test_loss'].append(avg_test_loss)
        history['test_accuracy'].append(test_acc)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
    
    result = {
        'dataset_name': 'cifar10',
        'training_type': 'centralized',
        'dataset_size': dataset_size,
        'epochs': epochs,
        'history': history,
        'final_train_acc': history['train_accuracy'][-1],
        'final_test_acc': history['test_accuracy'][-1],
        'final_train_loss': history['train_loss'][-1],
        'final_test_loss': history['test_loss'][-1],
        'timestamp': datetime.now().isoformat()
    }
    
    print(f"\n{'='*60}")
    print("CENTRALIZED TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Final Train Accuracy: {result['final_train_acc']:.4f}")
    print(f"Final Test Accuracy: {result['final_test_acc']:.4f}")
    
    return result


if __name__ == "__main__":
    result = train_centralized_cifar10(
        dataset_size=10000,
        epochs=30
    )
    
    # Save result
    os.makedirs("../results/metrics", exist_ok=True)
    with open("../results/metrics/cifar10_centralized.json", 'w') as f:
        json.dump(result, f, indent=2)
    
    print("\nResult saved to ../results/metrics/cifar10_centralized.json")


