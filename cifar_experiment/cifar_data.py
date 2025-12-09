"""
CIFAR-10 Data Loading and Partitioning for Federated Learning.
Handles both IID and non-IID data distribution.
"""

import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict, Optional
import torch


class CIFAR10Dataset(Dataset):
    """PyTorch Dataset for CIFAR-10"""
    
    def __init__(self, images: np.ndarray, labels: List[int], transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return {
            'image': image,
            'labels': torch.tensor(label, dtype=torch.long)
        }


class CIFAR10DataPartitioner:
    """Handles CIFAR-10 dataset loading and partitioning"""
    
    def __init__(self, num_clients: int, seed: int = 42):
        self.num_clients = num_clients
        self.seed = seed
        np.random.seed(seed)
    
    def load_dataset(self, subset_size: Optional[int] = None) -> Tuple[np.ndarray, List[int]]:
        """Load CIFAR-10 dataset"""
        print("Loading CIFAR-10 dataset...")
        try:
            cifar10_train = datasets.CIFAR10(
                root='./data', 
                train=True, 
                download=True, 
                transform=None
            )
            
            images = np.array([np.array(img) for img, _ in cifar10_train])
            labels = [label for _, label in cifar10_train]
            
            if subset_size:
                indices = np.random.choice(len(images), subset_size, replace=False)
                images = images[indices]
                labels = [labels[i] for i in indices]
            
            print(f"Loaded {len(images)} images")
            print(f"Label distribution: {np.bincount(labels)}")
            
            return images, labels
        except Exception as e:
            print(f"Error loading CIFAR-10: {e}")
            raise
    
    def partition_iid(self, images: np.ndarray, labels: List[int]) -> Dict[int, Dict]:
        """Partition data in IID (Identical and Independent) manner"""
        print(f"\nPartitioning CIFAR-10 data IID among {self.num_clients} clients...")
        
        # Split train/test
        train_images, test_images, train_labels, test_labels = train_test_split(
            images, labels, test_size=0.2, random_state=self.seed
        )
        
        # Split test into test/val
        test_images, val_images, test_labels, val_labels = train_test_split(
            test_images, test_labels, test_size=0.5, random_state=self.seed
        )
        
        # Shuffle and split evenly
        indices = np.random.permutation(len(train_images))
        client_data = {}
        
        samples_per_client = len(train_images) // self.num_clients
        remainder = len(train_images) % self.num_clients
        
        for client_id in range(self.num_clients):
            start_idx = client_id * samples_per_client + min(client_id, remainder)
            end_idx = start_idx + samples_per_client + (1 if client_id < remainder else 0)
            
            client_indices = indices[start_idx:end_idx]
            
            client_data[client_id] = {
                'train_data': [train_images[i] for i in client_indices],
                'train_labels': [train_labels[i] for i in client_indices],
                'test_data': test_images,
                'test_labels': test_labels,
                'val_data': val_images,
                'val_labels': val_labels
            }
        
        print(f"Partitioned: ~{samples_per_client} samples per client")
        return client_data
    
    def partition_non_iid(self, images: np.ndarray, labels: List[int]) -> Dict[int, Dict]:
        """Partition data in non-IID manner (different label distributions per client)"""
        print(f"\nPartitioning CIFAR-10 data non-IID among {self.num_clients} clients...")
        
        # Split train/test
        train_images, test_images, train_labels, test_labels = train_test_split(
            images, labels, test_size=0.2, random_state=self.seed
        )
        
        # Split test into test/val
        test_images, val_images, test_labels, val_labels = train_test_split(
            test_images, test_labels, test_size=0.5, random_state=self.seed
        )
        
        client_data = {}
        samples_per_client = len(train_images) // self.num_clients
        
        for client_id in range(self.num_clients):
            # Determine class distribution for this client
            if client_id < self.num_clients // 4:
                # First quarter: bias toward classes 0-2
                class_weights = [0.3, 0.3, 0.2, 0.05, 0.05, 0.03, 0.02, 0.02, 0.02, 0.01]
            elif client_id < self.num_clients // 2:
                # Second quarter: balanced
                class_weights = [0.1] * 10
            elif client_id < 3 * self.num_clients // 4:
                # Third quarter: bias toward classes 7-9
                class_weights = [0.01, 0.02, 0.02, 0.02, 0.03, 0.05, 0.05, 0.2, 0.3, 0.3]
            else:
                # Last quarter: balanced
                class_weights = [0.1] * 10
            
            # Select samples based on class distribution
            selected_indices = []
            for class_idx in range(10):
                class_indices = [i for i, label in enumerate(train_labels) if label == class_idx]
                num_from_class = int(samples_per_client * class_weights[class_idx])
                if num_from_class > 0 and len(class_indices) > 0:
                    selected = np.random.choice(
                        class_indices,
                        min(num_from_class, len(class_indices)),
                        replace=False
                    )
                    selected_indices.extend(selected)
            
            # Fill remaining slots randomly
            if len(selected_indices) < samples_per_client:
                remaining = samples_per_client - len(selected_indices)
                all_indices = list(range(len(train_images)))
                remaining_indices = [i for i in all_indices if i not in selected_indices]
                if remaining_indices:
                    additional = np.random.choice(
                        remaining_indices,
                        min(remaining, len(remaining_indices)),
                        replace=False
                    )
                    selected_indices.extend(additional)
            
            selected_indices = selected_indices[:samples_per_client]
            
            client_data[client_id] = {
                'train_data': [train_images[i] for i in selected_indices],
                'train_labels': [train_labels[i] for i in selected_indices],
                'test_data': test_images,
                'test_labels': test_labels,
                'val_data': val_images,
                'val_labels': val_labels
            }
        
        print(f"Partitioned: ~{samples_per_client} samples per client (non-IID)")
        return client_data
    
    def get_statistics(self, client_data: Dict) -> Dict:
        """Get data statistics"""
        total_train = sum(len(client_data[c]['train_labels']) for c in client_data)
        total_test = len(client_data[0]['test_labels']) if client_data else 0
        total_val = len(client_data[0]['val_labels']) if client_data else 0
        
        return {
            'total_train_samples': total_train,
            'total_test_samples': total_test,
            'total_val_samples': total_val,
            'num_clients': len(client_data)
        }


