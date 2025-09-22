# 🔢 MNIST Handwritten Digit Classification

## 📋 Project Overview

**Difficulty:** Beginner  
**Time:** 2-3 hours  
**Goal:** Build your first image classification neural network  
**Files:** `02_mnist_classification.py`

This project uses PyTorch to classify handwritten digits (0-9) from the famous MNIST dataset. You'll learn to work with image data, build a simple feedforward neural network, and understand the basics of computer vision.

## 🎯 Learning Objectives

- Work with image data and understand data preprocessing
- Build a neural network using PyTorch
- Learn about training loops, validation, and testing
- Understand accuracy metrics and confusion matrices
- Visualize predictions and model performance

## 📊 Dataset

**MNIST Dataset:**

- 70,000 grayscale images of handwritten digits (0-9)
- 28x28 pixels per image
- 60,000 training images + 10,000 test images
- Classic benchmark dataset for machine learning

## 🚀 How to Run

```bash
# Navigate to the project directory
cd DeepLearning/Projects/Beginner

# Install required packages (if not already installed)
pip install torch torchvision matplotlib seaborn scikit-learn

# Run the MNIST classification
python 02_mnist_classification.py
```

## 📁 Project Structure

```text
02_mnist_classification.py          # Main implementation
02_MNIST_Classification.md          # This documentation
data/                              # MNIST data (auto-downloaded)
mnist_classifier.pth               # Saved model (after training)
```

## 🔑 Key Concepts Explained

### 1. **Data Preprocessing**

- **Normalization**: Scale pixel values to have mean=0.1307, std=0.3081
- **Tensor Conversion**: Convert PIL images to PyTorch tensors
- **Flattening**: Convert 28×28 images to 784-dimensional vectors

### 2. **Neural Network Architecture**

```text
Input (784) → Hidden (128) → ReLU → Dropout → Hidden (64) → ReLU → Dropout → Output (10)
```

### 3. **Training Loop**

- **Forward Pass**: Compute predictions
- **Loss Calculation**: Cross-entropy loss for multi-class classification
- **Backward Pass**: Compute gradients using backpropagation
- **Parameter Update**: Update weights using Adam optimizer

### 4. **Evaluation Metrics**

- **Accuracy**: Percentage of correct predictions
- **Confusion Matrix**: Shows which digits are confused with each other
- **Per-class Precision/Recall**: Detailed performance per digit

## 📊 What You'll See

When you run the project, you'll get:

1. **Sample Images**: 8 random MNIST digits with their labels
2. **Training Progress**: Loss and accuracy for each epoch
3. **Training History**: Plots showing learning curves
4. **Prediction Visualization**: Model predictions on test images
5. **Confusion Matrix**: Heatmap showing classification performance
6. **Misclassified Examples**: Images the model got wrong

## 🔬 Code Highlights

### Model Definition

```python
class MNISTClassifier(nn.Module):
    def __init__(self, input_size=784, hidden_sizes=[128, 64], num_classes=10):
        # Dynamic layer creation
        # Xavier initialization
        # Dropout for regularization
```

### Training Function

```python
def train_model(model, train_loader, test_loader, num_epochs=10):
    # Training loop with validation
    # Progress tracking
    # Metric calculation
```

### Visualization Functions

- `visualize_samples()` - Show sample images
- `plot_training_history()` - Training/validation curves
- `visualize_predictions()` - Model predictions
- `plot_confusion_matrix()` - Classification performance
- `analyze_misclassified()` - Error analysis

## 📈 Expected Results

- **Training Accuracy**: ~99%
- **Test Accuracy**: ~97-98%
- **Training Time**: ~5-10 minutes on CPU, ~1-2 minutes on GPU
- **Common Confusions**: 4↔9, 3↔8, 5↔6

## 🎓 What You'll Learn

1. **Image Data Handling**: Loading, preprocessing, and visualizing image datasets
2. **PyTorch Basics**: Building models, training loops, and evaluation
3. **Multi-class Classification**: Softmax, cross-entropy, and accuracy metrics
4. **Model Analysis**: Confusion matrices, misclassification analysis
5. **Deep Learning Workflow**: Complete pipeline from data to deployment

## 🔧 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use CPU
2. **Slow Training**: Enable GPU if available
3. **Poor Accuracy**: Check data preprocessing and model architecture
4. **Import Errors**: Install required packages

### Performance Tips

1. **Use GPU**: Set `device = torch.device('cuda')`
2. **Adjust Batch Size**: Balance memory usage and training speed
3. **Monitor Overfitting**: Watch train vs validation accuracy gap
4. **Early Stopping**: Stop training when validation accuracy plateaus

## 🚀 Extensions to Try

### 1. **Architecture Variations**

```python
# Deeper network
model_deep = MNISTClassifier(hidden_sizes=[256, 128, 64, 32])

# Wider network
model_wide = MNISTClassifier(hidden_sizes=[512, 256])

# No dropout
model_no_dropout = MNISTClassifier(dropout_rate=0.0)
```

### 2. **Hyperparameter Tuning**

```python
# Different learning rates
learning_rates = [0.0001, 0.001, 0.01, 0.1]

# Different batch sizes
batch_sizes = [16, 32, 64, 128]

# Different optimizers
optimizers = ['Adam', 'SGD', 'RMSprop']
```

### 3. **Data Augmentation**

```python
transform_augmented = transforms.Compose([
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
```

## 📝 Exercises

1. **Experiment with different activation functions** (Sigmoid, Tanh, LeakyReLU)
2. **Implement early stopping** to prevent overfitting
3. **Add batch normalization** and compare performance
4. **Visualize the learned weights** in the first layer
5. **Create a function to classify your own handwritten digits**

## 🔗 Next Steps

After completing this project:

1. **Add Convolutional Layers**: Try CNNs for better performance
2. **Data Augmentation**: Improve generalization with transforms
3. **Different Datasets**: Try Fashion-MNIST or CIFAR-10
4. **Model Deployment**: Save and load models for inference
5. **Advanced Architectures**: Explore ResNet, VGG, etc.

---

**🎯 Success Criteria**: Achieve >95% test accuracy and understand the complete training pipeline!