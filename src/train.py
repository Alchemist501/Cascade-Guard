import torch
import os
from dataset import get_dataloaders
from model import CascadeGuardGAT
import json

def train(model, loader, optimizer, criterion, device):
    """
    Trains the model for one epoch.
    """
    model.train() # Set to training mode (enables dropout)
    total_loss = 0
    correct = 0
    total = 0
    
    for data in loader:
        # Move data to GPU if available
        data = data.to(device)
        optimizer.zero_grad() # Clear gradients
        
        # Forward pass (Step 4: Predict)
        out = model(data.x, data.edge_index, data.batch)
        
        # Calculate loss against labels
        loss = criterion(out, data.y)
        loss.backward() # Backpropagation
        optimizer.step()
        
        total_loss += loss.item() * data.num_graphs
        
        # Evaluate accuracy
        pred = out.argmax(dim=1)
        correct += int((pred == data.y).sum())
        total += data.num_graphs
        
    return total_loss / total, correct / total

def test(model, loader, criterion, device):
    """
    Evaluates the model on validation/test set without updating weights.
    """
    model.eval() # Set to evaluation mode (disables dropout)
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad(): # Don't compute gradients to save memory and speed up
        for data in loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            
            loss = criterion(out, data.y)
            total_loss += loss.item() * data.num_graphs
            
            pred = out.argmax(dim=1)
            correct += int((pred == data.y).sum())
            total += data.num_graphs
            
    return total_loss / total, correct / total

def main():
    print("--- Cascade-Guard Setup ---")
    # Configuration
    dataset_name = 'all' # 'all' combines politifact and gossipcop
    feature_type = 'bert' # can be 'profile', 'spacy', 'bert', 'content'
    batch_size = 128
    epochs = 40
    learning_rate = 0.001
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Data
    train_loader, val_loader, test_loader, num_features = get_dataloaders(
        name=dataset_name, feature=feature_type, batch_size=batch_size
    )
    
    # 2. Initialize Model
    model = CascadeGuardGAT(num_features=num_features).to(device)
    
    # 3. Setup Optimizer and Loss
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4) # Added weight decay for regularization
    criterion = torch.nn.CrossEntropyLoss()
    
    # Track metrics for visualization
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    print("\n--- Starting Training Phase ---")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = test(model, val_loader, criterion, device)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        if epoch % 5 == 0 or epoch == 1:
            print(f'Epoch: {epoch:03d}, '
                  f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
            
    print("\n--- Evaluating on Test Set ---")
    test_loss, test_acc = test(model, test_loader, criterion, device)
    print(f'Test Accuracy: {test_acc*100:.2f}%, Test Loss: {test_loss:.4f}')
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    torch.save(model.state_dict(), 'models/cascade_guard_model.pth')
    print("Model saved to 'models/cascade_guard_model.pth'.")
    
    # Save training history
    os.makedirs('logs', exist_ok=True)
    with open('logs/training_history.json', 'w') as f:
        json.dump(history, f)
    print("Training history saved to 'logs/training_history.json'.")

if __name__ == "__main__":
    main()
