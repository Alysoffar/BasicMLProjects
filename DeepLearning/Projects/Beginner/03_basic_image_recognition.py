#!/usr/bin/env python3
"""
Basic Image Recognition with CNNs
=================================

Introduction to Convolutional Neural Networks using the CIFAR-10 dataset.
Learn why CNNs are powerful for image recognition and how to build your first CNN.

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

# CIFAR-10 class names
CLASS_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10, dropout_rate=0.5):
        """
        Simple CNN for CIFAR-10 classification
        
        Architecture:
        - Conv2d(3, 32, 3) -> ReLU -> MaxPool2d(2)
        - Conv2d(32, 64, 3) -> ReLU -> MaxPool2d(2)
        - Conv2d(64, 128, 3) -> ReLU -> MaxPool2d(2)
        - FC(128*2*2, 512) -> ReLU -> Dropout
        - FC(512, num_classes)
        """
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # 32x32x32
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # 16x16x64
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)  # 8x8x128
        
        # Pooling layer
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 4 * 4, 512)  # After 3 pooling operations: 32->16->8->4
        self.fc2 = nn.Linear(512, num_classes)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        # Convolutional layers with ReLU and pooling
        x = self.pool(F.relu(self.conv1(x)))  # 32x32x32 -> 16x16x32
        x = self.pool(F.relu(self.conv2(x)))  # 16x16x64 -> 8x8x64
        x = self.pool(F.relu(self.conv3(x)))  # 8x8x128 -> 4x4x128
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)  # Flatten to (batch_size, 128*4*4)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

def load_cifar10_data(batch_size=32, augment=True):
    """Load and preprocess CIFAR-10 dataset"""
    
    # Base transformations
    base_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),  # ImageNet means
                           (0.229, 0.224, 0.225))   # ImageNet stds
    ])
    
    # Training transformations with augmentation
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
    else:
        train_transform = base_transform
    
    # Download and load datasets
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=base_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader

def visualize_cifar10_samples(train_loader, num_samples=12):
    """Visualize sample images from CIFAR-10"""
    
    # Get a batch of training data
    data_iter = iter(train_loader)
    images, labels = next(data_iter)
    
    # Denormalize images for visualization
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    
    def denormalize(tensor):
        for t, m, s in zip(tensor, mean, std):
            t.mul_(s).add_(m)
        return torch.clamp(tensor, 0, 1)
    
    # Plot samples
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.suptitle('Sample CIFAR-10 Images', fontsize=16)
    
    for i in range(num_samples):
        row = i // 4
        col = i % 4
        
        # Denormalize and convert to numpy
        img = denormalize(images[i].clone())
        img = img.permute(1, 2, 0).numpy()
        
        axes[row, col].imshow(img)
        axes[row, col].set_title(f'{CLASS_NAMES[labels[i].item()]}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def train_cnn(model, train_loader, test_loader, num_epochs=20, learning_rate=0.001):
    """Train the CNN"""
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    # Training history
    train_losses = []
    train_accuracies = []
    test_losses = []
    test_accuracies = []
    
    print("Starting CNN training...")
    print("=" * 60)
    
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
            
            # Print progress every 500 batches
            if batch_idx % 500 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        # Update learning rate
        scheduler.step()
        
        # Calculate training metrics
        train_loss = running_loss / len(train_loader)
        train_accuracy = 100. * correct_train / total_train
        
        # Validation phase
        test_loss, test_accuracy = evaluate_cnn(model, test_loader, criterion)
        
        # Store metrics
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)
        test_losses.append(test_loss)
        test_accuracies.append(test_accuracy)
        
        # Print epoch results
        epoch_time = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s, LR: {current_lr:.6f}):')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'  Test Loss: {test_loss:.4f}, Test Acc: {test_accuracy:.2f}%')
        print('-' * 60)
    
    return {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'test_losses': test_losses,
        'test_accuracies': test_accuracies
    }

def evaluate_cnn(model, test_loader, criterion):
    """Evaluate the CNN on test data"""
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

def visualize_cnn_predictions(model, test_loader, class_names, num_samples=12):
    """Visualize CNN predictions"""
    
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
    
    # Denormalize images for visualization
    mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).to(device)
    
    def denormalize(tensor):
        tensor = tensor.clone()
        for t, m, s in zip(tensor, mean, std):
            t.mul_(s).add_(m)
        return torch.clamp(tensor, 0, 1)
    
    # Plot predictions
    fig, axes = plt.subplots(3, 4, figsize=(15, 12))
    fig.suptitle('CNN Predictions on CIFAR-10 Test Images', fontsize=16)
    
    for i in range(num_samples):
        row = i // 4
        col = i % 4
        
        # Denormalize and convert to numpy
        img = denormalize(images[i]).cpu()
        img = img.permute(1, 2, 0).numpy()
        
        true_label = labels[i].cpu().item()
        pred_label = predictions[i].cpu().item()
        confidence = probabilities[i][pred_label].cpu().item()
        
        # Color: green if correct, red if incorrect
        color = 'green' if true_label == pred_label else 'red'
        
        axes[row, col].imshow(img)
        axes[row, col].set_title(f'True: {class_names[true_label]}\n'
                                f'Pred: {class_names[pred_label]}\n'
                                f'Conf: {confidence:.2f}', color=color, fontsize=10)
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_cifar10(model, test_loader, class_names):
    """Plot confusion matrix for CIFAR-10"""
    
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
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix - CIFAR-10 CNN')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.show()
    
    # Print classification report
    print("\nClassification Report:")
    print("=" * 60)
    print(classification_report(all_labels, all_predictions, target_names=class_names))

def visualize_feature_maps(model, test_loader, layer_name='conv1'):
    """Visualize feature maps from a convolutional layer"""
    
    model.eval()
    
    # Get one test image
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    sample_image = images[0:1].to(device)  # Take first image
    
    # Register hook to capture feature maps
    feature_maps = []
    
    def hook_function(module, input, output):
        feature_maps.append(output)
    
    # Register hook on the specified layer
    if layer_name == 'conv1':
        hook = model.conv1.register_forward_hook(hook_function)
    elif layer_name == 'conv2':
        hook = model.conv2.register_forward_hook(hook_function)
    elif layer_name == 'conv3':
        hook = model.conv3.register_forward_hook(hook_function)
    
    # Forward pass to trigger hook
    with torch.no_grad():
        _ = model(sample_image)
    
    # Remove hook
    hook.remove()
    
    # Get feature maps
    feature_map = feature_maps[0].squeeze(0)  # Remove batch dimension
    num_filters = min(16, feature_map.shape[0])  # Show max 16 filters
    
    # Plot feature maps
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    fig.suptitle(f'Feature Maps from {layer_name.upper()}', fontsize=16)
    
    for i in range(num_filters):
        row = i // 4
        col = i % 4
        
        feature = feature_map[i].cpu().numpy()
        axes[row, col].imshow(feature, cmap='viridis')
        axes[row, col].set_title(f'Filter {i+1}')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Show original image for reference
    plt.figure(figsize=(6, 6))
    original_img = images[0]
    # Denormalize
    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])
    for t, m, s in zip(original_img, mean, std):
        t.mul_(s).add_(m)
    original_img = torch.clamp(original_img, 0, 1)
    
    plt.imshow(original_img.permute(1, 2, 0))
    plt.title('Original Image')
    plt.axis('off')
    plt.show()

def compare_with_mlp(train_loader, test_loader, num_epochs=10):
    """Compare CNN with Multi-Layer Perceptron"""
    
    # Simple MLP for comparison
    class SimpleMLP(nn.Module):
        def __init__(self, input_size=32*32*3, hidden_sizes=[512, 256], num_classes=10):
            super(SimpleMLP, self).__init__()
            
            layers = []
            prev_size = input_size
            
            for hidden_size in hidden_sizes:
                layers.extend([
                    nn.Linear(prev_size, hidden_size),
                    nn.ReLU(),
                    nn.Dropout(0.5)
                ])
                prev_size = hidden_size
            
            layers.append(nn.Linear(prev_size, num_classes))
            self.network = nn.Sequential(*layers)
        
        def forward(self, x):
            x = x.view(x.size(0), -1)  # Flatten
            return self.network(x)
    
    # Create both models
    cnn_model = SimpleCNN().to(device)
    mlp_model = SimpleMLP().to(device)
    
    # Count parameters
    cnn_params = sum(p.numel() for p in cnn_model.parameters())
    mlp_params = sum(p.numel() for p in mlp_model.parameters())
    
    print(f"CNN Parameters: {cnn_params:,}")
    print(f"MLP Parameters: {mlp_params:,}")
    
    # Train both models (simplified training)
    criterion = nn.CrossEntropyLoss()
    
    # Train CNN
    print("\nTraining CNN...")
    cnn_optimizer = optim.Adam(cnn_model.parameters(), lr=0.001)
    cnn_accuracy = quick_train(cnn_model, train_loader, test_loader, criterion, cnn_optimizer, num_epochs)
    
    # Train MLP
    print("\nTraining MLP...")
    mlp_optimizer = optim.Adam(mlp_model.parameters(), lr=0.001)
    mlp_accuracy = quick_train(mlp_model, train_loader, test_loader, criterion, mlp_optimizer, num_epochs)
    
    print(f"\nFinal Results:")
    print(f"CNN Test Accuracy: {cnn_accuracy:.2f}%")
    print(f"MLP Test Accuracy: {mlp_accuracy:.2f}%")
    print(f"CNN Advantage: {cnn_accuracy - mlp_accuracy:.2f}%")

def quick_train(model, train_loader, test_loader, criterion, optimizer, num_epochs):
    """Quick training function for comparison"""
    
    for epoch in range(num_epochs):
        model.train()
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        
        # Evaluate every 2 epochs
        if (epoch + 1) % 2 == 0:
            _, accuracy = evaluate_cnn(model, test_loader, criterion)
            print(f'Epoch {epoch+1}: Test Accuracy = {accuracy:.2f}%')
    
    _, final_accuracy = evaluate_cnn(model, test_loader, criterion)
    return final_accuracy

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

def main():
    """Main function to run the CIFAR-10 CNN project"""
    
    print("🖼️ CIFAR-10 Image Classification with CNNs")
    print("=" * 60)
    
    # Load data
    print("📊 Loading CIFAR-10 dataset...")
    train_loader, test_loader = load_cifar10_data(batch_size=32, augment=True)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print(f"Classes: {CLASS_NAMES}")
    
    # Visualize some samples
    print("\n👀 Visualizing sample images...")
    visualize_cifar10_samples(train_loader)
    
    # Create CNN model
    print("\n🏗️ Creating CNN...")
    model = SimpleCNN(num_classes=10, dropout_rate=0.5).to(device)
    
    print(f"Model architecture:\n{model}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train CNN
    print("\n🎯 Training the CNN...")
    history = train_cnn(model, train_loader, test_loader, num_epochs=20, learning_rate=0.001)
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(history)
    
    # Final evaluation
    print("\n🔍 Final evaluation...")
    criterion = nn.CrossEntropyLoss()
    final_test_loss, final_test_accuracy = evaluate_cnn(model, test_loader, criterion)
    print(f"Final Test Accuracy: {final_test_accuracy:.2f}%")
    
    # Visualize predictions
    print("\n🎨 Visualizing predictions...")
    visualize_cnn_predictions(model, test_loader, CLASS_NAMES)
    
    # Plot confusion matrix
    print("\n📊 Plotting confusion matrix...")
    plot_confusion_matrix_cifar10(model, test_loader, CLASS_NAMES)
    
    # Visualize feature maps
    print("\n🔍 Visualizing feature maps...")
    visualize_feature_maps(model, test_loader, 'conv1')
    
    # Compare with MLP
    print("\n⚖️ Comparing CNN vs MLP...")
    compare_with_mlp(train_loader, test_loader, num_epochs=10)
    
    # Save the model
    print("\n💾 Saving the trained model...")
    torch.save(model.state_dict(), 'cifar10_cnn.pth')
    print("Model saved as 'cifar10_cnn.pth'")

if __name__ == "__main__":
    main()