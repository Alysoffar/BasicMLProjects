#!/usr/bin/env python3
"""
Basic Image Classification with Computer Vision - Beginner AI Project

This project demonstrates fundamental computer vision concepts by building
an image classifier for geometric shapes using traditional ML techniques.

Author: AI Learning Assistant
Project: Beginner AI Projects Series
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Try to import OpenCV (install if needed)
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    print("⚠️ OpenCV not available. Using basic image processing with NumPy.")
    OPENCV_AVAILABLE = False

# Try to import skimage for additional features
try:
    from skimage.feature import local_binary_pattern, hog
    from skimage.measure import regionprops, label
    SKIMAGE_AVAILABLE = True
except ImportError:
    print("⚠️ scikit-image not available. Using basic feature extraction.")
    SKIMAGE_AVAILABLE = False

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class BasicImageClassifier:
    """
    Basic Image Classification System for Geometric Shapes
    
    This class implements a complete computer vision pipeline including:
    - Synthetic image generation with geometric shapes
    - Image preprocessing and enhancement
    - Feature extraction (color, shape, texture)
    - Traditional ML classification
    """
    
    def __init__(self, image_size=64, random_state=42):
        self.image_size = image_size
        self.random_state = random_state
        np.random.seed(random_state)
        
        self.images = []
        self.labels = []
        self.features = None
        self.models = {}
        self.scaler = StandardScaler()
        
        # Shape categories
        self.shape_classes = ['circle', 'rectangle', 'triangle', 'star']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.shape_classes)}
    
    def generate_synthetic_dataset(self, n_per_class=250):
        """Generate synthetic dataset with geometric shapes"""
        
        print("🖼️ Generating Synthetic Image Dataset...")
        print("=" * 40)
        
        self.images = []
        self.labels = []
        
        for class_name in self.shape_classes:
            print(f"  Generating {n_per_class} {class_name} images...")
            
            for i in range(n_per_class):
                # Generate base image
                image = self._generate_shape_image(class_name)
                
                # Apply random augmentations
                if np.random.random() < 0.7:  # 70% chance of augmentation
                    image = self._apply_augmentation(image)
                
                self.images.append(image)
                self.labels.append(self.class_to_idx[class_name])
        
        self.images = np.array(self.images)
        self.labels = np.array(self.labels)
        
        print(f"✅ Generated {len(self.images)} images")
        print(f"   Image shape: {self.images[0].shape}")
        print(f"   Classes: {self.shape_classes}")
        print(f"   Class distribution: {dict(zip(self.shape_classes, [n_per_class]*len(self.shape_classes)))}")
        
        return self.images, self.labels
    
    def _generate_shape_image(self, shape_type):
        """Generate a single image with specified shape"""
        
        # Create blank image
        image = np.zeros((self.image_size, self.image_size), dtype=np.uint8)
        
        # Shape parameters
        center_x = self.image_size // 2 + np.random.randint(-10, 11)
        center_y = self.image_size // 2 + np.random.randint(-10, 11)
        size = np.random.randint(15, min(self.image_size//2 - 5, 25))
        intensity = np.random.randint(150, 256)
        
        if shape_type == 'circle':
            image = self._draw_circle(image, center_x, center_y, size, intensity)
        elif shape_type == 'rectangle':
            image = self._draw_rectangle(image, center_x, center_y, size, intensity)
        elif shape_type == 'triangle':
            image = self._draw_triangle(image, center_x, center_y, size, intensity)
        elif shape_type == 'star':
            image = self._draw_star(image, center_x, center_y, size, intensity)
        
        return image
    
    def _draw_circle(self, image, cx, cy, radius, intensity):
        """Draw a circle on the image"""
        y, x = np.ogrid[:self.image_size, :self.image_size]
        mask = (x - cx)**2 + (y - cy)**2 <= radius**2
        image[mask] = intensity
        return image
    
    def _draw_rectangle(self, image, cx, cy, size, intensity):
        """Draw a rectangle on the image"""
        width = size + np.random.randint(-5, 6)
        height = size + np.random.randint(-5, 6)
        
        x1 = max(0, cx - width//2)
        x2 = min(self.image_size, cx + width//2)
        y1 = max(0, cy - height//2)
        y2 = min(self.image_size, cy + height//2)
        
        image[y1:y2, x1:x2] = intensity
        return image
    
    def _draw_triangle(self, image, cx, cy, size, intensity):
        """Draw a triangle on the image"""
        # Create triangle vertices
        angle_offset = np.random.uniform(0, 2*np.pi)
        
        vertices = []
        for i in range(3):
            angle = 2 * np.pi * i / 3 + angle_offset
            x = cx + size * np.cos(angle)
            y = cy + size * np.sin(angle)
            vertices.append([int(x), int(y)])
        
        vertices = np.array(vertices)
        
        # Fill triangle using basic rasterization
        if OPENCV_AVAILABLE:
            cv2.fillPoly(image, [vertices], intensity)
        else:
            # Basic triangle filling
            self._fill_triangle_basic(image, vertices, intensity)
        
        return image
    
    def _fill_triangle_basic(self, image, vertices, intensity):
        """Basic triangle filling without OpenCV"""
        x_coords = vertices[:, 0]
        y_coords = vertices[:, 1]
        
        min_x, max_x = max(0, min(x_coords)), min(self.image_size-1, max(x_coords))
        min_y, max_y = max(0, min(y_coords)), min(self.image_size-1, max(y_coords))
        
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                if self._point_in_triangle(x, y, vertices):
                    image[y, x] = intensity
    
    def _point_in_triangle(self, x, y, vertices):
        """Check if point is inside triangle using barycentric coordinates"""
        v0, v1, v2 = vertices
        
        def sign(p1, p2, p3):
            return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
        
        d1 = sign([x, y], v0, v1)
        d2 = sign([x, y], v1, v2)
        d3 = sign([x, y], v2, v0)
        
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        
        return not (has_neg and has_pos)
    
    def _draw_star(self, image, cx, cy, size, intensity):
        """Draw a star on the image"""
        n_points = 5
        outer_radius = size
        inner_radius = size * 0.5
        
        vertices = []
        for i in range(n_points * 2):
            angle = np.pi * i / n_points
            if i % 2 == 0:
                radius = outer_radius
            else:
                radius = inner_radius
            
            x = cx + radius * np.cos(angle - np.pi/2)
            y = cy + radius * np.sin(angle - np.pi/2)
            vertices.append([int(x), int(y)])
        
        vertices = np.array(vertices)
        
        if OPENCV_AVAILABLE:
            cv2.fillPoly(image, [vertices], intensity)
        else:
            # Basic star filling using triangles
            for i in range(0, len(vertices), 2):
                if i + 2 < len(vertices):
                    triangle = np.array([vertices[i], vertices[i+1], vertices[i+2]])
                    self._fill_triangle_basic(image, triangle, intensity)
        
        return image
    
    def _apply_augmentation(self, image):
        """Apply random augmentations to image"""
        
        # Rotation
        if np.random.random() < 0.5:
            angle = np.random.uniform(-30, 30)
            if OPENCV_AVAILABLE:
                center = (self.image_size // 2, self.image_size // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(image, rotation_matrix, (self.image_size, self.image_size))
            else:
                # Basic rotation simulation with noise
                pass
        
        # Add noise
        if np.random.random() < 0.3:
            noise = np.random.normal(0, 10, image.shape)
            image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        # Brightness adjustment
        if np.random.random() < 0.3:
            brightness_factor = np.random.uniform(0.7, 1.3)
            image = np.clip(image * brightness_factor, 0, 255).astype(np.uint8)
        
        # Blur
        if np.random.random() < 0.2:
            if OPENCV_AVAILABLE:
                image = cv2.GaussianBlur(image, (3, 3), 0)
            else:
                # Simple averaging blur
                kernel = np.ones((3, 3)) / 9
                # Basic convolution simulation
                pass
        
        return image
    
    def visualize_dataset(self, n_samples=12):
        """Visualize sample images from the dataset"""
        
        print("\n📊 Dataset Visualization")
        print("=" * 25)
        
        if len(self.images) == 0:
            self.generate_synthetic_dataset()
        
        # Select random samples from each class
        fig, axes = plt.subplots(4, 3, figsize=(12, 16))
        
        for class_idx, class_name in enumerate(self.shape_classes):
            class_images = self.images[self.labels == class_idx]
            
            # Show 3 samples per class
            for i in range(3):
                if i < len(class_images):
                    axes[class_idx, i].imshow(class_images[i], cmap='gray')
                    axes[class_idx, i].set_title(f'{class_name.title()} - Sample {i+1}')
                    axes[class_idx, i].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        # Show class distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        class_names = [self.shape_classes[i] for i in unique]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(class_names, counts, color=['red', 'blue', 'green', 'orange'], alpha=0.7)
        plt.title('Class Distribution in Dataset')
        plt.xlabel('Shape Class')
        plt.ylabel('Number of Images')
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            plt.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    str(count), ha='center', va='bottom')
        
        plt.show()
    
    def extract_features(self):
        """Extract features from images"""
        
        print("\n🔧 Feature Extraction")
        print("=" * 20)
        
        if len(self.images) == 0:
            self.generate_synthetic_dataset()
        
        all_features = []
        feature_names = []
        
        print("  Extracting features for each image...")
        
        for i, image in enumerate(self.images):
            if i % 200 == 0:
                print(f"    Processing image {i+1}/{len(self.images)}")
            
            image_features = []
            
            # Basic intensity features
            intensity_features = self._extract_intensity_features(image)
            image_features.extend(intensity_features)
            
            # Shape features
            shape_features = self._extract_shape_features(image)
            image_features.extend(shape_features)
            
            # Texture features (if available)
            if SKIMAGE_AVAILABLE:
                texture_features = self._extract_texture_features(image)
                image_features.extend(texture_features)
            
            all_features.append(image_features)
        
        self.features = np.array(all_features)
        
        # Create feature names
        feature_names = self._get_feature_names()
        
        print(f"✅ Extracted {self.features.shape[1]} features per image")
        print(f"   Feature matrix shape: {self.features.shape}")
        print(f"   Feature types: Intensity, Shape, Texture")
        
        return self.features, feature_names
    
    def _extract_intensity_features(self, image):
        """Extract intensity-based features"""
        
        features = []
        
        # Basic statistics
        features.append(np.mean(image))          # Mean intensity
        features.append(np.std(image))           # Standard deviation
        features.append(np.min(image))           # Minimum intensity
        features.append(np.max(image))           # Maximum intensity
        features.append(np.median(image))        # Median intensity
        
        # Histogram features (simplified)
        hist, _ = np.histogram(image, bins=8, range=(0, 256))
        hist = hist / np.sum(hist)  # Normalize
        features.extend(hist)
        
        return features
    
    def _extract_shape_features(self, image):
        """Extract shape-based features"""
        
        features = []
        
        # Binarize image
        binary = image > np.mean(image)
        
        # Basic shape properties
        total_pixels = binary.size
        object_pixels = np.sum(binary)
        features.append(object_pixels / total_pixels)  # Fill ratio
        
        # Find contours or connected components
        if OPENCV_AVAILABLE:
            contours, _ = cv2.findContours(binary.astype(np.uint8), 
                                         cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Use largest contour
                largest_contour = max(contours, key=cv2.contourArea)
                
                # Contour properties
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                
                if perimeter > 0:
                    features.append(area)
                    features.append(perimeter)
                    features.append(4 * np.pi * area / (perimeter ** 2))  # Circularity
                else:
                    features.extend([0, 0, 0])
                
                # Bounding rectangle
                x, y, w, h = cv2.boundingRect(largest_contour)
                features.append(w / h if h > 0 else 1)  # Aspect ratio
                features.append(area / (w * h) if w * h > 0 else 0)  # Extent
                
                # Convex hull
                hull = cv2.convexHull(largest_contour)
                hull_area = cv2.contourArea(hull)
                features.append(area / hull_area if hull_area > 0 else 0)  # Solidity
            else:
                features.extend([0] * 6)
        else:
            # Basic shape features without OpenCV
            moments = self._calculate_moments(binary)
            features.extend(moments[:6])
        
        return features
    
    def _calculate_moments(self, binary_image):
        """Calculate basic image moments"""
        
        # Find center of mass
        y_indices, x_indices = np.where(binary_image)
        
        if len(x_indices) == 0:
            return [0] * 6
        
        # Centroid
        cx = np.mean(x_indices)
        cy = np.mean(y_indices)
        
        # Second moments
        mu_20 = np.mean((x_indices - cx)**2)
        mu_02 = np.mean((y_indices - cy)**2)
        mu_11 = np.mean((x_indices - cx) * (y_indices - cy))
        
        # Derived features
        area = len(x_indices)
        major_axis = mu_20 + mu_02 + np.sqrt(4*mu_11**2 + (mu_20 - mu_02)**2)
        minor_axis = mu_20 + mu_02 - np.sqrt(4*mu_11**2 + (mu_20 - mu_02)**2)
        
        eccentricity = minor_axis / major_axis if major_axis > 0 else 0
        
        return [area, cx, cy, mu_20, mu_02, eccentricity]
    
    def _extract_texture_features(self, image):
        """Extract texture features using scikit-image"""
        
        features = []
        
        if SKIMAGE_AVAILABLE:
            # Local Binary Pattern
            radius = 1
            n_points = 8 * radius
            lbp = local_binary_pattern(image, n_points, radius, method='uniform')
            
            # LBP histogram
            lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
            lbp_hist = lbp_hist / np.sum(lbp_hist)  # Normalize
            features.extend(lbp_hist[:8])  # Use first 8 bins
            
            # HOG features (simplified)
            try:
                hog_features = hog(image, orientations=9, pixels_per_cell=(8, 8),
                                 cells_per_block=(2, 2), feature_vector=True)
                # Use first 20 HOG features
                features.extend(hog_features[:20])
            except:
                features.extend([0] * 20)
        else:
            # Basic texture features without scikit-image
            # Edge density
            edges = self._simple_edge_detection(image)
            edge_density = np.mean(edges)
            features.append(edge_density)
            
            # Add more basic features to match expected size
            features.extend([0] * 27)  # Placeholder features
        
        return features
    
    def _simple_edge_detection(self, image):
        """Simple edge detection using gradients"""
        
        # Calculate gradients
        grad_x = np.diff(image.astype(float), axis=1)
        grad_y = np.diff(image.astype(float), axis=0)
        
        # Pad to original size
        grad_x = np.pad(grad_x, ((0, 0), (0, 1)), mode='constant')
        grad_y = np.pad(grad_y, ((0, 1), (0, 0)), mode='constant')
        
        # Magnitude
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        return magnitude > np.mean(magnitude)
    
    def _get_feature_names(self):
        """Get descriptive names for features"""
        
        names = []
        
        # Intensity features
        names.extend(['mean_intensity', 'std_intensity', 'min_intensity', 
                     'max_intensity', 'median_intensity'])
        names.extend([f'hist_bin_{i}' for i in range(8)])
        
        # Shape features
        if OPENCV_AVAILABLE:
            names.extend(['fill_ratio', 'area', 'perimeter', 'circularity', 
                         'aspect_ratio', 'extent', 'solidity'])
        else:
            names.extend(['area', 'centroid_x', 'centroid_y', 'moment_20', 
                         'moment_02', 'eccentricity'])
        
        # Texture features
        if SKIMAGE_AVAILABLE:
            names.extend([f'lbp_bin_{i}' for i in range(8)])
            names.extend([f'hog_feature_{i}' for i in range(20)])
        else:
            names.extend(['edge_density'])
            names.extend([f'texture_feature_{i}' for i in range(27)])
        
        return names
    
    def train_models(self):
        """Train multiple classification models"""
        
        print("\n🤖 Training Classification Models")
        print("=" * 35)
        
        # Extract features if not already done
        if self.features is None:
            self.extract_features()
        
        # Prepare data
        X = self.features
        y = self.labels
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models_config = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100, random_state=self.random_state
            ),
            'SVM': SVC(
                random_state=self.random_state, probability=True
            ),
            'K-Nearest Neighbors': KNeighborsClassifier(
                n_neighbors=5
            )
        }
        
        results = {}
        
        # Train each model
        for model_name, model in models_config.items():
            print(f"\n📊 Training {model_name}...")
            
            # Use scaled features for SVM and KNN
            if model_name in ['SVM', 'K-Nearest Neighbors']:
                X_train_model = X_train_scaled
                X_test_model = X_test_scaled
            else:
                X_train_model = X_train
                X_test_model = X_test
            
            # Train model
            model.fit(X_train_model, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_model)
            y_pred_proba = model.predict_proba(X_test_model) if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train_model, y_train, cv=5, scoring='accuracy')
            
            results[model_name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'use_scaled': model_name in ['SVM', 'K-Nearest Neighbors']
            }
            
            print(f"    Test Accuracy: {accuracy:.3f}")
            print(f"    CV Score: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
        
        self.models = results
        self.X_test = X_test
        self.X_test_scaled = X_test_scaled
        self.y_test = y_test
        
        # Find best model
        best_model_name = max(results.keys(), key=lambda k: results[k]['cv_mean'])
        print(f"\n🏆 Best Model: {best_model_name}")
        print(f"   CV Score: {results[best_model_name]['cv_mean']:.3f}")
        
        return results
    
    def evaluate_models(self):
        """Evaluate and compare model performance"""
        
        print("\n📈 Model Evaluation and Comparison")
        print("=" * 40)
        
        if not self.models:
            self.train_models()
        
        # Create evaluation plots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Model comparison
        model_names = list(self.models.keys())
        accuracies = [self.models[name]['accuracy'] for name in model_names]
        cv_scores = [self.models[name]['cv_mean'] for name in model_names]
        
        x_pos = np.arange(len(model_names))
        width = 0.35
        
        axes[0, 0].bar(x_pos - width/2, accuracies, width, label='Test Accuracy', alpha=0.8)
        axes[0, 0].bar(x_pos + width/2, cv_scores, width, label='CV Score', alpha=0.8)
        axes[0, 0].set_xlabel('Model')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Model Performance Comparison')
        axes[0, 0].set_xticks(x_pos)
        axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for i, (acc, cv) in enumerate(zip(accuracies, cv_scores)):
            axes[0, 0].text(i - width/2, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
            axes[0, 0].text(i + width/2, cv + 0.01, f'{cv:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Confusion matrix for best model
        best_model_name = max(self.models.keys(), key=lambda k: self.models[k]['cv_mean'])
        best_predictions = self.models[best_model_name]['predictions']
        
        cm = confusion_matrix(self.y_test, best_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1])
        axes[0, 1].set_title(f'Confusion Matrix: {best_model_name}')
        axes[0, 1].set_xlabel('Predicted')
        axes[0, 1].set_ylabel('Actual')
        axes[0, 1].set_xticklabels(self.shape_classes)
        axes[0, 1].set_yticklabels(self.shape_classes)
        
        # 3. Feature importance (Random Forest)
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']['model']
            feature_names = self._get_feature_names()
            importances = rf_model.feature_importances_
            
            # Get top 15 features
            top_indices = np.argsort(importances)[-15:]
            top_features = [feature_names[i] for i in top_indices]
            top_importances = importances[top_indices]
            
            axes[1, 0].barh(range(len(top_features)), top_importances, color='lightgreen')
            axes[1, 0].set_yticks(range(len(top_features)))
            axes[1, 0].set_yticklabels(top_features, fontsize=8)
            axes[1, 0].set_xlabel('Feature Importance')
            axes[1, 0].set_title('Top 15 Most Important Features')
        
        # 4. Per-class accuracy
        class_accuracies = []
        for class_idx in range(len(self.shape_classes)):
            class_mask = self.y_test == class_idx
            if np.sum(class_mask) > 0:
                class_pred = best_predictions[class_mask]
                class_acc = np.mean(class_pred == class_idx)
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0)
        
        axes[1, 1].bar(self.shape_classes, class_accuracies, color=['red', 'blue', 'green', 'orange'], alpha=0.7)
        axes[1, 1].set_xlabel('Shape Class')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Per-Class Accuracy')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Add value labels
        for i, acc in enumerate(class_accuracies):
            axes[1, 1].text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
        
        # Print detailed classification report
        print(f"\n📊 Detailed Report for Best Model: {best_model_name}")
        print("=" * 50)
        print(classification_report(self.y_test, best_predictions, 
                                  target_names=self.shape_classes))
        
        return self.models
    
    def predict_new_image(self, image):
        """Predict class for a new image"""
        
        if not self.models:
            print("❌ No trained models available. Please train models first.")
            return None
        
        # Get best model
        best_model_name = max(self.models.keys(), key=lambda k: self.models[k]['cv_mean'])
        model_info = self.models[best_model_name]
        model = model_info['model']
        
        # Extract features from image
        features = []
        
        # Intensity features
        intensity_features = self._extract_intensity_features(image)
        features.extend(intensity_features)
        
        # Shape features
        shape_features = self._extract_shape_features(image)
        features.extend(shape_features)
        
        # Texture features
        if SKIMAGE_AVAILABLE:
            texture_features = self._extract_texture_features(image)
            features.extend(texture_features)
        
        features = np.array(features).reshape(1, -1)
        
        # Scale if needed
        if model_info['use_scaled']:
            features = self.scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0] if hasattr(model, 'predict_proba') else None
        
        predicted_class = self.shape_classes[prediction]
        confidence = probability[prediction] if probability is not None else None
        
        result = {
            'predicted_class': predicted_class,
            'class_index': prediction,
            'confidence': confidence,
            'probabilities': probability
        }
        
        print(f"\n🖼️ Image Classification Result:")
        print(f"   Predicted Class: {predicted_class}")
        print(f"   Model Used: {best_model_name}")
        if confidence:
            print(f"   Confidence: {confidence:.3f}")
            print(f"   All Probabilities:")
            for i, (cls, prob) in enumerate(zip(self.shape_classes, probability)):
                print(f"     {cls}: {prob:.3f}")
        
        return result
    
    def run_complete_analysis(self):
        """Run the complete image classification analysis"""
        
        print("🖼️ Basic Image Classification System")
        print("Complete Computer Vision Project")
        print("=" * 45)
        
        # Step 1: Generate and visualize dataset
        self.generate_synthetic_dataset()
        self.visualize_dataset()
        
        # Step 2: Extract features
        self.extract_features()
        
        # Step 3: Train and evaluate models
        self.train_models()
        self.evaluate_models()
        
        # Step 4: Test with sample images
        print(f"\n🧪 Testing with Sample Images:")
        
        # Test with some images from the dataset
        test_indices = np.random.choice(len(self.images), 3, replace=False)
        
        for i, idx in enumerate(test_indices):
            test_image = self.images[idx]
            true_label = self.labels[idx]
            true_class = self.shape_classes[true_label]
            
            print(f"\n--- Test Image {i+1} ---")
            print(f"True Class: {true_class}")
            
            result = self.predict_new_image(test_image)
            
            # Display image
            plt.figure(figsize=(4, 4))
            plt.imshow(test_image, cmap='gray')
            plt.title(f'True: {true_class}, Predicted: {result["predicted_class"]}')
            plt.axis('off')
            plt.show()
        
        print("\n✅ Image Classification Analysis Complete!")
        print("   📊 Check the model performance comparisons above")
        print("   📈 Review the feature importance and confusion matrices")
        print("   🎯 Test the system with your own images")
        
        return {
            'images': self.images,
            'labels': self.labels,
            'features': self.features,
            'models': self.models,
            'shape_classes': self.shape_classes
        }

def main():
    """Main function to run the image classification project"""
    
    print("🚀 Starting Basic Image Classification Project")
    print("Beginner AI Project - Computer Vision")
    print("=" * 50)
    
    # Initialize the classifier
    classifier = BasicImageClassifier(image_size=64, random_state=42)
    
    # Run complete analysis
    results = classifier.run_complete_analysis()
    
    print(f"\n🎓 Project Learning Summary:")
    print(f"   ✅ Generated synthetic geometric shape dataset")
    print(f"   ✅ Applied image preprocessing and augmentation techniques")
    print(f"   ✅ Extracted comprehensive features (intensity, shape, texture)")
    print(f"   ✅ Trained and compared multiple classification algorithms")
    print(f"   ✅ Evaluated model performance with detailed metrics")
    print(f"   ✅ Analyzed feature importance and classification errors")
    print(f"   ✅ Built a working image classification system")
    
    return classifier, results

if __name__ == "__main__":
    image_classifier, analysis_results = main()