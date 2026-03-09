import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_max_pool

class CascadeGuardGAT(torch.nn.Module):
    def __init__(self, num_features, hidden_channels=64, num_classes=2):
        """
        Initializes the Graph Attention Network for Cascade-Guard.
        
        Args:
            num_features (int): Number of input features per node.
            hidden_channels (int): Dimensionality of hidden layers.
            num_classes (int): Number of output classes (0 for True, 1 for Fake).
        """
        super(CascadeGuardGAT, self).__init__()
        
        # Step 3: The "Smart Eyeglasses" (Graph Attention Layers)
        # GAT Convolutions help the model pay attention to important Spreaders in the tree
        self.conv1 = GATConv(num_features, hidden_channels)
        self.conv2 = GATConv(hidden_channels, hidden_channels)
        self.conv3 = GATConv(hidden_channels, hidden_channels)
        
        # Output classification head
        self.lin = torch.nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch):
        """
        Forward pass for the GAT network.
        
        Args:
            x (Tensor): Node features.
            edge_index (Tensor): Graph connectivity (edges).
            batch (Tensor): Batch grouping for nodes.
        """
        # 1. Node embeddings via Attention mechanism
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        
        x = self.conv3(x, edge_index)
        x = F.relu(x)

        # 2. Graph Pooling (Readout Layer)
        # Summarize the entire social graph into a single vector using max pooling
        # Max pooling works well here as it identifies the strongest "signals" of a fake cascade
        x = global_max_pool(x, batch)  

        # 3. Final Prediction
        x = F.dropout(x, p=0.5, training=self.training)
        out = self.lin(x)
        
        # We don't apply softmax here because PyTorch's CrossEntropyLoss does it internally,
        # but the prediction step (later) will use softmax/argmax.
        return out
