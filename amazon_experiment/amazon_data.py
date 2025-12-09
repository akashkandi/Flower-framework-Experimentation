"""
Amazon Review Dataset Loading and Partitioning for Federated Learning.
Handles both IID and non-IID data distribution.
"""

import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from typing import List, Tuple, Dict, Optional
import pandas as pd


class AmazonDataPartitioner:
    """Handles Amazon Review dataset loading and partitioning"""
    
    def __init__(self, num_clients: int, seed: int = 42):
        self.num_clients = num_clients
        self.seed = seed
        np.random.seed(seed)
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    
    def load_dataset(self, subset_size: Optional[int] = None) -> Tuple[List[str], List[int]]:
        """Load Amazon Review dataset"""
        print("Loading Amazon Review dataset...")
        try:
            dataset = load_dataset("amazon_reviews_multi", "en", split="train")
            df = pd.DataFrame(dataset)
            df = df[df['review_body'].notna()].copy()
            
            # Convert to binary labels (1-2 stars = 0, 4-5 stars = 1)
            df['label'] = df['stars'].apply(lambda x: 1 if x >= 4 else 0)
            df['text'] = df['review_body'].astype(str)
            
            if subset_size:
                df = df.sample(n=min(subset_size, len(df)), random_state=self.seed)
            
            texts = df['text'].tolist()
            labels = df['label'].tolist()
            
            print(f"Loaded {len(texts)} reviews")
            print(f"Positive: {sum(labels)} ({100*sum(labels)/len(labels):.2f}%)")
            print(f"Negative: {len(labels)-sum(labels)} ({100*(len(labels)-sum(labels))/len(labels):.2f}%)")
            
            return texts, labels
        except Exception as e:
            print(f"Error loading Amazon dataset: {e}")
            return self._create_synthetic_data(subset_size or 20000)
    
    def partition_iid(self, texts: List[str], labels: List[int]) -> Dict[int, Dict]:
        """Partition data in IID manner"""
        print(f"\nPartitioning Amazon data IID among {self.num_clients} clients...")
        
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=self.seed, stratify=labels
        )
        
        test_texts, val_texts, test_labels, val_labels = train_test_split(
            test_texts, test_labels, test_size=0.5, random_state=self.seed, stratify=test_labels
        )
        
        # Shuffle and split evenly
        indices = np.random.permutation(len(train_texts))
        client_data = {}
        
        samples_per_client = len(train_texts) // self.num_clients
        remainder = len(train_texts) % self.num_clients
        
        for client_id in range(self.num_clients):
            start_idx = client_id * samples_per_client + min(client_id, remainder)
            end_idx = start_idx + samples_per_client + (1 if client_id < remainder else 0)
            
            client_indices = indices[start_idx:end_idx]
            
            client_data[client_id] = {
                'train_data': [train_texts[i] for i in client_indices],
                'train_labels': [train_labels[i] for i in client_indices],
                'test_data': test_texts,
                'test_labels': test_labels,
                'val_data': val_texts,
                'val_labels': val_labels
            }
        
        print(f"Partitioned: ~{samples_per_client} samples per client")
        return client_data
    
    def partition_non_iid(self, texts: List[str], labels: List[int]) -> Dict[int, Dict]:
        """Partition data in non-IID manner"""
        print(f"\nPartitioning Amazon data non-IID among {self.num_clients} clients...")
        
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=self.seed, stratify=labels
        )
        
        test_texts, val_texts, test_labels, val_labels = train_test_split(
            test_texts, test_labels, test_size=0.5, random_state=self.seed, stratify=test_labels
        )
        
        client_data = {}
        samples_per_client = len(train_texts) // self.num_clients
        
        for client_id in range(self.num_clients):
            # Determine label distribution
            if client_id < self.num_clients // 4:
                pos_ratio = 0.7  # More positive
            elif client_id < self.num_clients // 2:
                pos_ratio = 0.5  # Balanced
            elif client_id < 3 * self.num_clients // 4:
                pos_ratio = 0.3  # More negative
            else:
                pos_ratio = 0.5  # Balanced
            
            # Select samples
            positive_indices = [i for i, label in enumerate(train_labels) if label == 1]
            negative_indices = [i for i, label in enumerate(train_labels) if label == 0]
            
            num_positive = int(samples_per_client * pos_ratio)
            num_negative = samples_per_client - num_positive
            
            selected_positive = np.random.choice(
                positive_indices,
                min(num_positive, len(positive_indices)),
                replace=False
            )
            selected_negative = np.random.choice(
                negative_indices,
                min(num_negative, len(negative_indices)),
                replace=False
            )
            
            selected_indices = np.concatenate([selected_positive, selected_negative])
            
            client_data[client_id] = {
                'train_data': [train_texts[i] for i in selected_indices],
                'train_labels': [train_labels[i] for i in selected_indices],
                'test_data': test_texts,
                'test_labels': test_labels,
                'val_data': val_texts,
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
    
    def _create_synthetic_data(self, num_samples: int) -> Tuple[List[str], List[int]]:
        """Create synthetic data if real dataset unavailable"""
        positive_templates = [
            "Great product! Highly recommend.",
            "Excellent quality and fast shipping.",
            "Love this item, works perfectly.",
        ]
        negative_templates = [
            "Poor quality, disappointed.",
            "Not as described, waste of money.",
            "Defective product, do not buy.",
        ]
        
        texts = []
        labels = []
        for _ in range(num_samples):
            if np.random.random() > 0.5:
                texts.append(np.random.choice(positive_templates))
                labels.append(1)
            else:
                texts.append(np.random.choice(negative_templates))
                labels.append(0)
        
        return texts, labels


