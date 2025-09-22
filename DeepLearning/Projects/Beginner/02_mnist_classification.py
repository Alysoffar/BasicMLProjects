#!/usr/bin/env python3
"""
MNIST Handwritten Digit Classification
======================================

Build your first image classification neural network using PyTorch.
Learn to work with image data, build CNNs, and understand computer vision basics.

Author: AI Learning Project
Date: 2025
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import time

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class MNISTClassifier(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[128, 64], num_classes=10, dropout_rate=0.2):
        """
        Simple feedforward neural network for MNIST classification
        
        Args:
            input_size: Size of input (28*28 = 784 for MNIST)
            hidden_sizes: List of hidden layer sizes
            num_classes: Number of output classes (10 for digits 0-9)
            dropout_rate: Dropout probability for regularization
        """
        super(MNISTClassifier, self).__init__()
        
        # Build layers dynamically
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
        
        # Output layer (no activation, will use softmax in forward)
        layers.append(nn.Linear(prev_size, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        # Flatten the input images
        x = x.view(x.size(0), -1)  # (batch_size, 784)
        return self.network(x)

def load_data(batch_size=64):
    """Load and preprocess MNIST dataset"""
    
    # Define transformations
    transform = transforms.Compose([
        transforms.ToTensor(),  # Convert PIL Image to tensor
        transforms.Normalize((0.1307,), (0.3081,))  # Normalize with MNIST mean and std
    ])
    
    # Download and load datasets
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader

def visualize_samples(train_loader, num_samples=8):
    """Visualize sample images from the dataset"""
    
    # Get a batch of training data
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    
    # Plot samples
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle('Sample MNIST Images', fontsize=16)
    
    for i in range(num_samples):
        row = i // 4
        col = i % 4
        
        # Convert tensor to numpy and remove normalization for visualization
        img = images[i].squeeze()
        
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'Label: {labels[i].item()}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def train_model(model, train_loader, test_loader, num_epochs=10, learning_rate=0.001):
    """Train the neural network"""
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training history
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    
    print("Starting training...")
    print("=" * 50)
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            output = model(data)
            loss = criterion(output, target)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total_train += target.size(0)
            correct_train += (predicted == target).sum().item()
            
            # Print progress every 200 batches
            if batch_idx % 200 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Calculate training metrics
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100. * correct_train / total_train
        
        # Validation phase
        test_loss, test_accuracy = evaluate_model(model, test_loader, criterion)
        
        # Store metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        
        # Print epoch results
        epoch_time = time.time() - start_time
        print(f'Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s):')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'  Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.2f}%')
        print('-' * 50)
    
    return {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_losses': test_losses,
        'test_accuracies': test_accuracies
    }

def evaluate_model(model, test_loader, criterion):
    """Evaluate the model on test data"""
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    test_loss /= len(test_loader)
    accuracy = 100. * correct / total
    
    return test_loss, accuracy

def plot_training_history(history):
    """Plot training and validation metrics"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Plot losses
    ax1.plot(epochs, history['train_losses'], 'bo-', label='Training Loss')
    ax1.plot(epochs, history['test_losses'], 'ro-', label='Validation Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracies
    ax2.plot(epochs, history['train_accuracies'], 'bo-', label='Training Accuracy')
    ax2.plot(epochs, history['test_accuracies'], 'ro-', label='Validation Accuracy')
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def visualize_predictions(model, test_loader, num_samples=12):
    """Visualize model predictions on test samples"""
    
    model.eval()
    
    # Get a batch of test data
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images, labels = images.to(device), labels.to(device)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(images)
        _, predictions = torch.max(outputs, 1)
        probabilities = F.softmax(outputs, dim=1)
    
    # Plot predictions
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.suptitle('Model Predictions on Test Images', fontsize=16)
    
    for i in range(num_samples):
        row = i // 4
        col = i % 4
        
        # Convert tensor to numpy for visualization
        img = images[i].cpu().squeeze()
        true_label = labels[i].cpu().item()
        pred_label = predictions[i].cpu().item()
        confidence = probabilities[i][pred_label].cpu().item()
        
        # Color: green if correct, red if incorrect
        color = 'green' if true_label == pred_label else 'red'
        
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'True: {true_label}, Pred: {pred_label}\n'
                                f'Confidence: {confidence:.2f}', color=color)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(model, test_loader):
    """Plot confusion matrix for the model"""
    
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(target.cpu().numpy())
    
    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.show()
    
    # Print classification report
    print("\nClassification Report:")
    print("=" * 50)
    print(classification_report(all_labels, all_predictions, 
                              target_names=[str(i) for i in range(10)]))

def analyze_misclassified(model, test_loader, num_samples=8):
    """Analyze misclassified examples"""
    
    model.eval()
    misclassified_images = []
    misclassified_labels = []
    misclassified_predictions = []
    misclassified_confidences = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            probabilities = F.softmax(output, dim=1)
            
            # Find misclassified examples
            mask = predicted != target
            if mask.any():
                misclassified_images.extend(data[mask].cpu())
                misclassified_labels.extend(target[mask].cpu())
                misclassified_predictions.extend(predicted[mask].cpu())
                
                # Get confidence for predicted class
                for i, pred in enumerate(predicted[mask]):
                    conf = probabilities[mask][i][pred].cpu().item()
                    misclassified_confidences.append(conf)
            
            # Stop when we have enough samples
            if len(misclassified_images) >= num_samples:
                break
    
    # Plot misclassified examples
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    fig.suptitle('Misclassified Examples', fontsize=16)
    
    for i in range(min(num_samples, len(misclassified_images))):
        row = i // 4
        col = i % 4
        
        img = misclassified_images[i].squeeze()
        true_label = misclassified_labels[i].item()
        pred_label = misclassified_predictions[i].item()
        confidence = misclassified_confidences[i]
        
        axes[row, col].imshow(img, cmap='gray')
        axes[row, col].set_title(f'True: {true_label}, Pred: {pred_label}\n'
                                f'Confidence: {confidence:.2f}', color='red')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run the MNIST classification project"""
    
    print("🔢 MNIST Handwritten Digit Classification")
    print("=" * 50)
    
    # Load data
    print("📊 Loading MNIST dataset...")
    train_loader, test_loader = load_data(batch_size=64)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Visualize some samples
    print("\n👀 Visualizing sample images...")
    visualize_samples(train_loader)
    
    # Create model
    print("\n🏗️ Creating neural network...")
    model = MNISTClassifier(
        input_size=784,
        hidden_sizes=[128, 64],
        num_classes=10,
        dropout_rate=0.2
    ).to(device)
    
    print(f"Model architecture:\n{model}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train model
    print("\n🎯 Training the model...")
    history = train_model(model, train_loader, test_loader, num_epochs=10, learning_rate=0.001)
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(history)
    
    # Final evaluation
    print("\n🔍 Final evaluation...")
    criterion = nn.CrossEntropyLoss()
    final_test_loss, final_test_accuracy = evaluate_model(model, test_loader, criterion)
    print(f"Final Test Accuracy: {final_test_accuracy:.2f}%")
    
    # Visualize predictions
    print("\n🎨 Visualizing predictions...")
    visualize_predictions(model, test_loader)
    
    # Plot confusion matrix
    print("\n📊 Plotting confusion matrix...")
    plot_confusion_matrix(model, test_loader)
    
    # Analyze misclassified examples
    print("\n❌ Analyzing misclassified examples...")
    analyze_misclassified(model, test_loader)
    
    # Save the model
    print("\n💾 Saving the trained model...")
    torch.save(model.state_dict(), 'mnist_classifier.pth')
    print("Model saved as 'mnist_classifier.pth'")

if __name__ == "__main__":
    main()