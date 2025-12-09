# Federated Learning Project - Flower Framework

This project experiments federated learning using the Flower framework for two datasets:
- **CIFAR-10**: Image classification (CNN model)
- **Amazon Review Dataset**: Text sentiment analysis (DistilBERT model)

## Project Structure

```
FLOWER_CODE/
├── cifar_experiment/
│   ├── cifar_data.py          # Data loading and partitioning (IID/non-IID)
│   ├── cifar_model.py          # CNN model for CIFAR-10
│   ├── cifar_client.py         # Flower client implementation
│   ├── cifar_server.py         # Flower server with metrics
│   └── run_cifar_experiments.py # Main experiment runner
│
├── amazon_experiment/
│   ├── amazon_data.py          # Data loading and partitioning (IID/non-IID)
│   ├── amazon_model.py         # DistilBERT model for sentiment analysis
│   ├── amazon_client.py         # Flower client implementation
│   ├── amazon_server.py        # Flower server with metrics
│   └── run_amazon_experiments.py # Main experiment runner
│
├── centralized/
│   ├── cifar_centralized.py    # Centralized training baseline (CIFAR-10)
│   └── amazon_centralized.py   # Centralized training baseline (Amazon)
│
├── results/
│   ├── plots/                  # Generated visualization graphs
│   └── metrics/                # Experiment results (JSON, pickle)
│
├── requirements.txt            # Python dependencies
├── generate_plots.py           # Script to generate all plots
└── README.md                   # This file
```

## Features

### ✅ Implemented

1. **Federated Learning Framework**
   - Client-server architecture using Flower
   - Federated Averaging (FedAvg) aggregation
   - Non-IID data distribution
   - Metrics collection per round

2. **Two Datasets**
   - CIFAR-10: Image classification (10 classes, CNN)
   - Amazon Reviews: Sentiment analysis (binary, DistilBERT)

3. **Experiments**
   - Client counts: 25, 50, 75, 100
   - Round counts: 5, 10, 15, 20, 25, 30, 35, 40
   - Both IID and non-IID data distributions

4. **Centralized Baseline**
   - Same models trained on all data together
   - Used for comparison with federated learning

5. **Visualizations**
   - Accuracy vs rounds
   - Loss vs rounds
   - Final accuracy vs clients
   - Heatmaps
   - Federated vs centralized comparison

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure NumPy >= 1.20.0:
```bash
pip install --upgrade "numpy>=1.20.0"
```

## Usage

### Run CIFAR-10 Experiments

```bash
cd cifar_experiment
python run_cifar_experiments.py
```

### Run Amazon Experiments

```bash
cd amazon_experiment
python run_amazon_experiments.py
```

### Run Centralized Baselines

```bash
cd centralized
python cifar_centralized.py
python amazon_centralized.py
```

### Generate Plots

```bash
python generate_plots.py
```

## Experiment Configuration

### Client Counts
- 25, 50, 75, 100 clients

### Round Counts
- 5, 10, 15, 20, 25, 30, 35, 40 rounds

### Data Distribution
- **Non-IID** (default): Different label distributions per client
- **IID**: Uniform distribution across clients

## Results

Results are saved in `results/metrics/`:
- `amazon_results.json` / `amazon_results.pkl`
- `cifar10_results.json` / `cifar10_results.pkl`
- `amazon_centralized.json`
- `cifar10_centralized.json`

Plots are saved in `results/plots/`:
- Accuracy vs rounds graphs
- Loss vs rounds graphs
- Final accuracy vs clients
- Heatmaps
- Comparison graphs

## Non-IID Distribution

### Amazon Reviews
- Clients 0-24: 70% positive reviews
- Clients 25-49: 50% positive (balanced)
- Clients 50-74: 30% positive reviews
- Clients 75-99: 50% positive (balanced)

### CIFAR-10
- Clients 0-24: Bias toward classes 0-2
- Clients 25-49: Balanced (uniform)
- Clients 50-74: Bias toward classes 7-9
- Clients 75-99: Balanced (uniform)
