"""
🚀 Custom Neural Network Architecture Design

This project explores cutting-edge neural network design principles. You'll implement 
attention mechanisms, residual connections, and custom architectures for specific tasks, 
understanding how to innovate beyond standard models.

Author: Deep Learning Course
Dataset: CIFAR-100 (100 classes)
Goal: Design custom architecture achieving >75% accuracy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import time
from collections import OrderedDict
import json

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

class AttentionModule(nn.Module):
    def __init__(self, in_channels, reduction_ratio=8):
        """
        Attention mechanism for feature refinement
        
        Args:
            in_channels: Number of input channels
            reduction_ratio: Channel reduction for efficiency
        """
        super(AttentionModule, self).__init__()
        
        # Channel attention
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, 1),
            nn.Sigmoid()
        )
        
        # Spatial attention
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Channel attention
        channel_weights = self.channel_attention(x)
        x = x * channel_weights
        
        # Spatial attention
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_pool, max_pool], dim=1)
        spatial_weights = self.spatial_attention(spatial_input)
        x = x * spatial_weights
        
        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None, use_attention=True):
        """
        Residual block with optional attention
        
        Args:
            in_channels: Input channels
            out_channels: Output channels
            stride: Convolution stride
            downsample: Downsampling layer for skip connection
            use_attention: Whether to use attention mechanism
        """
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        self.attention = AttentionModule(out_channels) if use_attention else None
        
        # Learnable scaling factor for residual connection
        self.alpha = nn.Parameter(torch.ones(1))
    
    def forward(self, x):
        identity = x
        
        # Main path
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # Apply attention if enabled
        if self.attention is not None:
            out = self.attention(out)
        
        # Skip connection
        if self.downsample is not None:
            identity = self.downsample(x)
        
        # Learnable residual scaling
        out = self.alpha * out + identity
        out = F.relu(out)
        
        return out

class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=8, dropout=0.1):
        """
        Multi-head self-attention mechanism
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super(SelfAttention, self).__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.query = nn.Linear(embed_dim, embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, embed_dim = x.size()
        
        # Linear projections
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if mask is not None:
            scores.masked_fill_(mask == 0, -1e9)
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        
        # Output projection
        output = self.out_proj(context)
        
        return output, attention_weights

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        """
        Transformer block with self-attention and feed-forward
        
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            ff_dim: Feed-forward hidden dimension
            dropout: Dropout probability
        """
        super(TransformerBlock, self).__init__()
        
        self.attention = SelfAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        
    def forward(self, x, mask=None):
        # Self-attention with residual connection
        attn_output, attn_weights = self.attention(x, mask)
        x = self.norm1(x + attn_output)
        
        # Feed-forward with residual connection
        ff_output = self.feed_forward(x)
        x = self.norm2(x + ff_output)
        
        return x, attn_weights

class CustomArchitecture(nn.Module):
    def __init__(self, num_classes=100, base_channels=64, use_attention=True, 
                 num_transformer_blocks=0, input_size=32):
        """
        Custom neural network architecture combining CNNs and Transformers
        
        Args:
            num_classes: Number of output classes
            base_channels: Base number of channels
            use_attention: Whether to use attention in conv blocks
            num_transformer_blocks: Number of transformer blocks to add
            input_size: Input image size
        """
        super(CustomArchitecture, self).__init__()
        
        self.input_size = input_size
        self.use_transformer = num_transformer_blocks > 0
        
        # Initial convolution
        self.conv1 = nn.Conv2d(3, base_channels, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        
        # Residual layers
        self.layer1 = self._make_layer(base_channels, base_channels, 2, use_attention)
        self.layer2 = self._make_layer(base_channels, base_channels*2, 2, use_attention, stride=2)
        self.layer3 = self._make_layer(base_channels*2, base_channels*4, 2, use_attention, stride=2)
        self.layer4 = self._make_layer(base_channels*4, base_channels*8, 2, use_attention, stride=2)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature dimension after conv layers
        self.feature_dim = base_channels * 8
        
        # Optional transformer blocks
        if self.use_transformer:
            self.transformer_blocks = nn.ModuleList([
                TransformerBlock(self.feature_dim, num_heads=8, ff_dim=self.feature_dim*2)
                for _ in range(num_transformer_blocks)
            ])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(self.feature_dim // 2, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, use_attention, stride=1):
        """Create a layer with multiple residual blocks"""
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, stride, downsample, use_attention))
        
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, use_attention=use_attention))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize network weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Convolutional feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        # Optional transformer processing
        if self.use_transformer:
            # Reshape for transformer: (batch, sequence, features)
            x = x.unsqueeze(1)  # (batch, 1, features)
            
            for transformer_block in self.transformer_blocks:
                x, attn_weights = transformer_block(x)
            
            x = x.squeeze(1)  # (batch, features)
        
        # Classification
        x = self.classifier(x)
        
        return x

class ArchitectureSearchSpace:
    """Define search space for neural architecture search"""
    
    def __init__(self):
        self.operations = [
            'conv3x3',
            'conv5x5',
            'conv1x1',
            'maxpool3x3',
            'avgpool3x3',
            'skip_connect',
            'dilated_conv3x3',
            'separable_conv3x3'
        ]
        
        self.channels = [32, 64, 128, 256]
        self.depths = [2, 3, 4, 5]
        self.attention_options = [True, False]
        self.transformer_blocks = [0, 1, 2, 3]
    
    def sample_architecture(self):
        """Sample a random architecture from the search space"""
        config = {
            'base_channels': np.random.choice(self.channels),
            'depth': np.random.choice(self.depths),
            'use_attention': np.random.choice(self.attention_options),
            'num_transformer_blocks': np.random.choice(self.transformer_blocks),
            'operations': [np.random.choice(self.operations) for _ in range(4)]
        }
        return config

def create_architecture_from_config(config, num_classes=100):
    """Create architecture from configuration"""
    return CustomArchitecture(
        num_classes=num_classes,
        base_channels=config['base_channels'],
        use_attention=config['use_attention'],
        num_transformer_blocks=config['num_transformer_blocks']
    )

def load_cifar100(batch_size=128):
    """Load CIFAR-100 dataset with augmentation"""
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Test transform (no augmentation)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])
    
    # Load datasets
    train_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR100(
        root='./data', train=False, download=True, transform=test_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, test_loader

def train_model(model, train_loader, test_loader, num_epochs=50, learning_rate=0.001):
    """Train the custom architecture"""
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': [],
        'learning_rates': []
    }
    
    print(f"Training custom architecture for {num_epochs} epochs...")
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
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total_train += target.size(0)
            correct_train += (predicted == target).sum().item()
            
            if batch_idx % 100 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        scheduler.step()
        
        # Calculate metrics
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct_train / total_train
        test_acc = evaluate_model(model, test_loader)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Store history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['learning_rates'].append(current_lr)
        
        # Print epoch results
        epoch_time = time.time() - start_time
        print(f'Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s, LR: {current_lr:.6f}):')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Test Acc: {test_acc:.2f}%')
        print('-' * 60)
    
    return history

def evaluate_model(model, test_loader):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    return 100. * correct / total

def architecture_search(search_space, train_loader, test_loader, num_trials=10, epochs_per_trial=5):
    """Perform neural architecture search"""
    
    print(f"\nStarting Neural Architecture Search with {num_trials} trials...")
    print("=" * 60)
    
    results = []
    
    for trial in range(num_trials):
        print(f"\nTrial {trial+1}/{num_trials}")
        
        # Sample architecture
        config = search_space.sample_architecture()
        print(f"Config: {config}")
        
        # Create and train model
        model = create_architecture_from_config(config, num_classes=100).to(device)
        
        # Quick training
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        # Train for a few epochs
        model.train()
        for epoch in range(epochs_per_trial):
            for batch_idx, (data, target) in enumerate(train_loader):
                if batch_idx > 50:  # Quick evaluation
                    break
                
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
        
        # Evaluate
        accuracy = evaluate_model(model, test_loader)
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        
        results.append({
            'config': config,
            'accuracy': accuracy,
            'num_params': num_params,
            'efficiency': accuracy / (num_params / 1e6)  # Accuracy per million params
        })
        
        print(f"Accuracy: {accuracy:.2f}%, Params: {num_params:,}, Efficiency: {results[-1]['efficiency']:.2f}")
    
    # Sort by efficiency
    results.sort(key=lambda x: x['efficiency'], reverse=True)
    
    print("\nTop 3 Architectures by Efficiency:")
    for i, result in enumerate(results[:3]):
        print(f"{i+1}. Accuracy: {result['accuracy']:.2f}%, "
              f"Params: {result['num_params']:,}, "
              f"Efficiency: {result['efficiency']:.2f}")
        print(f"   Config: {result['config']}")
    
    return results

def visualize_attention_weights(model, test_loader, save_path='attention_viz.png'):
    """Visualize attention weights for transformer blocks"""
    
    if not model.use_transformer:
        print("Model doesn't use transformer blocks")
        return
    
    model.eval()
    
    # Get a batch of test data
    data_iter = iter(test_loader)
    images, labels = next(data_iter)
    images = images[:4].to(device)  # Take first 4 images
    
    # Forward pass with attention weights
    with torch.no_grad():
        # Extract features before transformer
        x = F.relu(model.bn1(model.conv1(images)))
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        x = x.view(x.size(0), -1).unsqueeze(1)
        
        # Get attention weights from transformer blocks
        attention_weights_list = []
        for transformer_block in model.transformer_blocks:
            x, attn_weights = transformer_block(x)
            attention_weights_list.append(attn_weights)
    
    # Plot attention weights
    num_blocks = len(attention_weights_list)
    fig, axes = plt.subplots(num_blocks, 4, figsize=(16, 4*num_blocks))
    
    if num_blocks == 1:
        axes = axes.reshape(1, -1)
    
    for block_idx, attn_weights in enumerate(attention_weights_list):
        for img_idx in range(4):
            # Average across heads and sequence dimension
            weights = attn_weights[img_idx].mean(0).cpu().numpy()
            
            axes[block_idx, img_idx].imshow(weights, cmap='hot', interpolation='nearest')
            axes[block_idx, img_idx].set_title(f'Block {block_idx+1}, Image {img_idx+1}')
            axes[block_idx, img_idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_architecture_comparison(results):
    """Plot comparison of different architectures"""
    
    # Extract data
    accuracies = [r['accuracy'] for r in results]
    param_counts = [r['num_params'] / 1e6 for r in results]  # In millions
    efficiencies = [r['efficiency'] for r in results]
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))
    
    # Accuracy distribution
    ax1.hist(accuracies, bins=10, alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Test Accuracy (%)')
    ax1.set_ylabel('Number of Architectures')
    ax1.set_title('Accuracy Distribution')
    ax1.grid(True, alpha=0.3)
    
    # Parameter count vs accuracy
    ax2.scatter(param_counts, accuracies, alpha=0.7)
    ax2.set_xlabel('Parameters (Millions)')
    ax2.set_ylabel('Test Accuracy (%)')
    ax2.set_title('Parameters vs Accuracy')
    ax2.grid(True, alpha=0.3)
    
    # Efficiency distribution
    ax3.hist(efficiencies, bins=10, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Efficiency (Accuracy/Million Params)')
    ax3.set_ylabel('Number of Architectures')
    ax3.set_title('Efficiency Distribution')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_training_history(history):
    """Plot training history"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Training loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Cross Entropy Loss')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Accuracies
    ax2.plot(epochs, history['train_acc'], 'g-', label='Training Accuracy')
    ax2.plot(epochs, history['test_acc'], 'r-', label='Test Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Learning rate
    ax3.plot(epochs, history['learning_rates'], 'purple', label='Learning Rate')
    ax3.set_title('Learning Rate Schedule')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    # Accuracy gap
    acc_gap = [train - test for train, test in zip(history['train_acc'], history['test_acc'])]
    ax4.plot(epochs, acc_gap, 'orange', label='Overfitting Gap')
    ax4.set_title('Training-Test Accuracy Gap')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy Difference (%)')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    plt.show()

def main():
    """Main function to run the custom architecture project"""
    
    print("🚀 Custom Neural Network Architecture Design")
    print("=" * 60)
    
    # Load data
    print("📊 Loading CIFAR-100 dataset...")
    train_loader, test_loader = load_cifar100(batch_size=128)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    print("Classes: 100 (fine-grained classification)")
    
    # Create custom architecture
    print("\n🏗️ Creating custom architecture...")
    model = CustomArchitecture(
        num_classes=100,
        base_channels=64,
        use_attention=True,
        num_transformer_blocks=2,
        input_size=32
    ).to(device)
    
    # Model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Train the model
    print("\n🎯 Training custom architecture...")
    history = train_model(model, train_loader, test_loader, num_epochs=30, learning_rate=0.001)
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(history)
    
    # Visualize attention if using transformers
    if model.use_transformer:
        print("\n🎨 Visualizing attention weights...")
        visualize_attention_weights(model, test_loader)
    
    # Neural Architecture Search
    print("\n🔍 Performing Neural Architecture Search...")
    search_space = ArchitectureSearchSpace()
    nas_results = architecture_search(search_space, train_loader, test_loader, 
                                    num_trials=8, epochs_per_trial=3)
    
    # Plot architecture comparison
    print("\n📊 Plotting architecture comparison...")
    plot_architecture_comparison(nas_results)
    
    # Train best architecture
    print("\n🏆 Training best architecture...")
    best_config = nas_results[0]['config']
    best_model = create_architecture_from_config(best_config, num_classes=100).to(device)
    
    print(f"Best architecture config: {best_config}")
    best_history = train_model(best_model, train_loader, test_loader, 
                             num_epochs=20, learning_rate=0.001)
    
    # Final comparison
    print("\n📊 Final Results:")
    final_custom_acc = history['test_acc'][-1]
    final_best_acc = best_history['test_acc'][-1]
    
    print(f"Custom Architecture: {final_custom_acc:.2f}%")
    print(f"Best NAS Architecture: {final_best_acc:.2f}%")
    print(f"Improvement: {final_best_acc - final_custom_acc:.2f}%")
    
    # Save models
    print("\n💾 Saving trained models...")
    torch.save(model.state_dict(), 'custom_architecture.pth')
    torch.save(best_model.state_dict(), 'best_nas_architecture.pth')
    
    # Save configurations
    with open('model_configs.json', 'w') as f:
        json.dump({
            'custom_config': {
                'base_channels': 64,
                'use_attention': True,
                'num_transformer_blocks': 2
            },
            'best_nas_config': best_config,
            'custom_accuracy': final_custom_acc,
            'best_accuracy': final_best_acc
        }, f, indent=2)
    
    print("Models and configurations saved!")
    
    print("\n✅ Custom architecture design complete!")
    print("\nKey insights:")
    print("- Attention mechanisms improve feature quality")
    print("- Hybrid CNN-Transformer architectures are powerful")
    print("- Architecture search finds unexpected combinations")
    print("- Efficiency matters as much as accuracy")

if __name__ == "__main__":
    main()