import torch
import torch_geometric
from torch_geometric.utils import to_networkx
import networkx as nx
import matplotlib.pyplot as plt
import json
import os
import warnings

# Suppress some noisy Matplotlib warnings with NetworkX
warnings.filterwarnings("ignore", category=UserWarning)

def plot_tree(dataset, index, title):
    """
    Visualizes a single graph (news propagation tree).
    
    Args:
        dataset: The PyG Dataset containing the graphs.
        index: Which graph to visualize.
        title: Title of the output plot.
    """
    data = dataset[index]
    
    # Convert PyG Data to NetworkX graph
    G = to_networkx(data, to_undirected=True)
    
    plt.figure(figsize=(10, 8))
    
    # We color the root differently. The first node in UPFD usually represents the root source.
    node_colors = ['red' if i == 0 else 'skyblue' for i in range(G.number_of_nodes())]
    node_sizes = [600 if i == 0 else 100 for i in range(G.number_of_nodes())]
    
    # Use a spring layout or Kamada Kawai for tree-like representations
    pos = nx.spring_layout(G, seed=42)
    
    nx.draw(G, pos, with_labels=False, node_color=node_colors, 
            node_size=node_sizes, edge_color='gray', width=1.0, alpha=0.8)
    
    plt.title(title, fontsize=16)
    filename = f'{title.replace(" ", "_").lower()}.png'
    os.makedirs('assets', exist_ok=True)
    filepath = os.path.join('assets', filename)
    plt.savefig(filepath)
    plt.close()
    print(f"Saved tree visualization to '{filepath}'")

def visualize_samples():
    print("Loading a subset of data to visualize 'True' vs 'Fake' trees...")
    # Load dataset directly without DataLoader strictly to get individual graphs
    dataset = torch_geometric.datasets.UPFD(root='./data', name='politifact', feature='bert', split='train')
    
    # Find a fake (class 1) and a true (class 0) news sample
    fake_idx = -1
    true_idx = -1
    
    for i in range(len(dataset)):
        if dataset[i].y.item() == 1 and fake_idx == -1:
            fake_idx = i
        elif dataset[i].y.item() == 0 and true_idx == -1:
            true_idx = i
            
        if fake_idx != -1 and true_idx != -1:
            break
            
    if true_idx != -1:
        plot_tree(dataset, true_idx, "Real News Spreading Tree")
    if fake_idx != -1:
        plot_tree(dataset, fake_idx, "Fake News Spreading Tree")

def plot_training_metrics():
    """
    Plots the training accuracy and loss over epochs from the saved JSON history.
    """
    if not os.path.exists('logs/training_history.json'):
        print("No training history found. Please run src/train.py first to generate the metrics.")
        return
        
    with open('logs/training_history.json', 'r') as f:
        history = json.load(f)
        
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Acc Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_acc'], 'b-', label='Train', linewidth=2)
    plt.plot(epochs, history['val_acc'], 'r-', label='Validation', linewidth=2)
    plt.title('Cascade-Guard Accuracy Over Time')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train', linewidth=2)
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation', linewidth=2)
    plt.title('Model Loss Over Time')
    plt.xlabel('Epochs')
    plt.ylabel('CrossEntropy Loss')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/accuracy_map.png')
    plt.close()
    print("Saved training metrics to 'assets/accuracy_map.png'")

if __name__ == "__main__":
    visualize_samples()
    plot_training_metrics()
