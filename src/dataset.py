import os
import torch
from torch_geometric.datasets import UPFD
from torch_geometric.loader import DataLoader
from torch.utils.data import ConcatDataset

def get_dataloaders(root_dir='./data', name='politifact', feature='profile', batch_size=128):
    """
    Downloads and prepares the UPFD dataset loaders.
    
    Args:
        root_dir (str): Directory to store the downloaded dataset.
        name (str): The dataset name, 'gossipcop', 'politifact', or 'all' for both.
        feature (str): Node feature type ('profile', 'spacy', 'bert', 'content').
        batch_size (int): Size of batches for DataLoader.
        
    Returns:
        tuple: (train_loader, val_loader, test_loader, num_node_features)
    """
    os.makedirs(root_dir, exist_ok=True)
    
    if name == 'all':
        names = ['politifact', 'gossipcop']
    else:
        names = [name]
        
    train_datasets = []
    val_datasets = []
    test_datasets = []
    
    for n in names:
        print(f"Loading {n} dataset with {feature} features...")
        train_datasets.append(UPFD(root=root_dir, name=n, feature=feature, split='train'))
        val_datasets.append(UPFD(root=root_dir, name=n, feature=feature, split='val'))
        test_datasets.append(UPFD(root=root_dir, name=n, feature=feature, split='test'))
        
    if len(names) > 1:
        train_dataset = ConcatDataset(train_datasets)
        val_dataset = ConcatDataset(val_datasets)
        test_dataset = ConcatDataset(test_datasets)
        num_features = train_datasets[0].num_features
    else:
        train_dataset = train_datasets[0]
        val_dataset = val_datasets[0]
        test_dataset = test_datasets[0]
        num_features = train_dataset.num_features
    
    # Create DataLoaders
    # shuffle=True for training to ensure model generalizes well
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Dataset loaded! Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")
    print(f"Number of node features: {num_features}")
    
    return train_loader, val_loader, test_loader, num_features

if __name__ == "__main__":
    # Test the loader if the script is run directly
    loaders = get_dataloaders()
