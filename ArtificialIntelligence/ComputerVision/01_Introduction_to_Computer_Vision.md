# 👁️ Introduction to Computer Vision

## 📋 Overview

Computer Vision is a field of AI that enables computers to interpret and understand visual information from the world. It involves extracting meaningful information from images and videos, ranging from basic image processing to complex scene understanding.

## 🎯 Learning Objectives

- **Understand** fundamental concepts of computer vision and image processing
- **Master** image representation, manipulation, and basic operations
- **Explore** feature extraction and image descriptors
- **Learn** classical computer vision techniques
- **Apply** computer vision to real-world problems

## 🖼️ Image Fundamentals

### Digital Image Representation

Digital images are represented as arrays of pixels, where each pixel contains intensity values for different color channels.

```python
import numpy as np
import matplotlib.pyplot as plt
import cv2
from skimage import data, io, filters, feature, measure, segmentation, morphology
from skimage.transform import resize, rotate
from skimage.color import rgb2gray, rgb2hsv
from scipy import ndimage
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

class ImageProcessor:
    """Comprehensive image processing toolkit"""
    
    def __init__(self):
        pass
    
    def load_sample_images(self):
        """Load sample images for demonstration"""
        images = {
            'coins': data.coins(),
            'camera': data.camera(),
            'astronaut': data.astronaut(),
            'checkerboard': data.checkerboard(),
            'binary_blobs': data.binary_blobs()
        }
        
        return images
    
    def create_synthetic_image(self, width=256, height=256, pattern='gradient'):
        """Create synthetic images for testing"""
        if pattern == 'gradient':
            x = np.linspace(0, 1, width)
            y = np.linspace(0, 1, height)
            X, Y = np.meshgrid(x, y)
            image = X + Y
        
        elif pattern == 'circles':
            x = np.linspace(-1, 1, width)
            y = np.linspace(-1, 1, height)
            X, Y = np.meshgrid(x, y)
            
            # Create multiple circles
            image = np.zeros((height, width))
            centers = [(0.3, 0.3), (-0.3, -0.3), (0.5, -0.5)]
            radii = [0.2, 0.3, 0.15]
            
            for (cx, cy), r in zip(centers, radii):
                circle = ((X - cx)**2 + (Y - cy)**2) <= r**2
                image += circle * np.random.uniform(0.5, 1.0)
        
        elif pattern == 'noise':
            image = np.random.random((height, width))
        
        elif pattern == 'checkerboard':
            image = np.zeros((height, width))
            block_size = 32
            for i in range(0, height, block_size):
                for j in range(0, width, block_size):
                    if ((i // block_size) + (j // block_size)) % 2 == 0:
                        image[i:i+block_size, j:j+block_size] = 1
        
        return image
    
    def analyze_image_properties(self, image):
        """Analyze basic properties of an image"""
        properties = {}
        
        # Basic properties
        properties['shape'] = image.shape
        properties['dtype'] = image.dtype
        properties['min_value'] = np.min(image)
        properties['max_value'] = np.max(image)
        properties['mean'] = np.mean(image)
        properties['std'] = np.std(image)
        
        # Histogram statistics
        if len(image.shape) == 2:  # Grayscale
            hist, bins = np.histogram(image.ravel(), bins=256, range=(0, 1))
            properties['histogram'] = hist
            properties['histogram_bins'] = bins
        else:  # Color
            properties['channels'] = image.shape[2]
            for i in range(image.shape[2]):
                hist, bins = np.histogram(image[:, :, i].ravel(), bins=256, range=(0, 1))
                properties[f'histogram_channel_{i}'] = hist
        
        return properties
    
    def demonstrate_image_basics(self):
        """Demonstrate basic image concepts"""
        
        print("👁️ Image Fundamentals Demonstration")
        print("=" * 45)
        
        # Create and analyze different types of images
        synthetic_images = {
            'Gradient': self.create_synthetic_image(pattern='gradient'),
            'Circles': self.create_synthetic_image(pattern='circles'),
            'Noise': self.create_synthetic_image(pattern='noise'),
            'Checkerboard': self.create_synthetic_image(pattern='checkerboard')
        }
        
        # Load real images
        real_images = self.load_sample_images()
        
        # Combine for analysis
        all_images = {**synthetic_images, **real_images}
        
        # Visualize images and their histograms
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        
        for idx, (name, image) in enumerate(list(all_images.items())[:4]):
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                image_gray = rgb2gray(image)
            else:
                image_gray = image
            
            # Display image
            axes[0, idx].imshow(image_gray, cmap='gray')
            axes[0, idx].set_title(f'{name}')
            axes[0, idx].axis('off')
            
            # Analyze properties
            props = self.analyze_image_properties(image_gray)
            
            # Display histogram
            axes[1, idx].hist(image_gray.ravel(), bins=50, alpha=0.7, color='blue')
            axes[1, idx].set_title(f'Histogram - {name}')
            axes[1, idx].set_xlabel('Pixel Intensity')
            axes[1, idx].set_ylabel('Frequency')
            
            # Display properties
            prop_text = f"Shape: {props['shape']}\n"
            prop_text += f"Mean: {props['mean']:.3f}\n"
            prop_text += f"Std: {props['std']:.3f}\n"
            prop_text += f"Range: [{props['min_value']:.3f}, {props['max_value']:.3f}]"
            
            axes[2, idx].text(0.1, 0.5, prop_text, fontsize=10, 
                             verticalalignment='center', transform=axes[2, idx].transAxes)
            axes[2, idx].axis('off')
            axes[2, idx].set_title(f'Properties - {name}')
        
        plt.tight_layout()
        plt.show()
        
        return all_images

# Initialize and demonstrate
processor = ImageProcessor()
sample_images = processor.demonstrate_image_basics()
```

## 🔧 Basic Image Operations

### Point Operations and Transformations

```python
class ImageOperations:
    """Basic image operations and transformations"""
    
    def __init__(self):
        pass
    
    def point_operations(self, image):
        """Demonstrate point operations"""
        operations = {}
        
        # Ensure image is float and normalized
        if image.dtype != np.float64:
            image = image.astype(np.float64)
        if np.max(image) > 1:
            image = image / 255.0
        
        # Basic point operations
        operations['original'] = image
        operations['negative'] = 1 - image
        operations['log_transform'] = np.log(1 + image)
        operations['power_law_gamma_0.5'] = np.power(image, 0.5)
        operations['power_law_gamma_2.0'] = np.power(image, 2.0)
        operations['threshold_0.5'] = (image > 0.5).astype(float)
        
        # Contrast stretching
        min_val, max_val = np.min(image), np.max(image)
        if max_val > min_val:
            operations['contrast_stretch'] = (image - min_val) / (max_val - min_val)
        else:
            operations['contrast_stretch'] = image
        
        # Histogram equalization (simplified)
        hist, bins = np.histogram(image.ravel(), bins=256, range=(0, 1))
        cdf = hist.cumsum()
        cdf_normalized = cdf / cdf[-1]
        
        # Map original values to equalized values
        image_eq = np.interp(image.ravel(), bins[:-1], cdf_normalized)
        operations['histogram_equalized'] = image_eq.reshape(image.shape)
        
        return operations
    
    def geometric_transformations(self, image):
        """Demonstrate geometric transformations"""
        transformations = {}
        
        transformations['original'] = image
        
        # Rotation
        transformations['rotated_45'] = rotate(image, 45, resize=False)
        transformations['rotated_90'] = rotate(image, 90, resize=False)
        
        # Scaling
        h, w = image.shape[:2]
        transformations['scaled_0.5'] = resize(image, (h//2, w//2), anti_aliasing=True)
        transformations['scaled_1.5'] = resize(image, (int(h*1.5), int(w*1.5)), anti_aliasing=True)
        
        # Flipping
        transformations['flipped_horizontal'] = np.fliplr(image)
        transformations['flipped_vertical'] = np.flipud(image)
        
        # Translation (using affine transformation)
        from skimage.transform import AffineTransform, warp
        
        # Translate by (50, 30) pixels
        translation = AffineTransform(translation=(50, 30))
        transformations['translated'] = warp(image, translation.inverse)
        
        # Shearing
        shear = AffineTransform(shear=0.2)
        transformations['sheared'] = warp(image, shear.inverse)
        
        return transformations
    
    def demonstrate_operations(self, image):
        """Demonstrate various image operations"""
        
        print("\n🔧 Image Operations Demonstration")
        print("=" * 40)
        
        # Convert to grayscale for demonstration
        if len(image.shape) == 3:
            image_gray = rgb2gray(image)
        else:
            image_gray = image
        
        # Point operations
        point_ops = self.point_operations(image_gray)
        
        # Visualize point operations
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for idx, (name, img) in enumerate(list(point_ops.items())[:8]):
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(name.replace('_', ' ').title())
            axes[idx].axis('off')
        
        plt.suptitle('Point Operations', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # Geometric transformations
        geo_transforms = self.geometric_transformations(image_gray)
        
        # Visualize geometric transformations
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for idx, (name, img) in enumerate(list(geo_transforms.items())[:8]):
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(name.replace('_', ' ').title())
            axes[idx].axis('off')
        
        plt.suptitle('Geometric Transformations', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        return point_ops, geo_transforms

# Demonstrate operations
ops = ImageOperations()
point_results, geo_results = ops.demonstrate_operations(sample_images['camera'])
```

## 🌊 Image Filtering and Enhancement

### Spatial Domain Filtering

```python
class ImageFiltering:
    """Image filtering and enhancement techniques"""
    
    def __init__(self):
        pass
    
    def create_kernels(self):
        """Create various convolution kernels"""
        kernels = {}
        
        # Smoothing kernels
        kernels['box_3x3'] = np.ones((3, 3)) / 9
        kernels['box_5x5'] = np.ones((5, 5)) / 25
        
        # Gaussian kernel (approximation)
        kernels['gaussian_3x3'] = np.array([
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1]
        ]) / 16
        
        kernels['gaussian_5x5'] = np.array([
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1]
        ]) / 256
        
        # Edge detection kernels
        kernels['sobel_x'] = np.array([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ])
        
        kernels['sobel_y'] = np.array([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ])
        
        kernels['laplacian'] = np.array([
            [0, -1, 0],
            [-1, 4, -1],
            [0, -1, 0]
        ])
        
        kernels['laplacian_diagonal'] = np.array([
            [-1, -1, -1],
            [-1, 8, -1],
            [-1, -1, -1]
        ])
        
        # Sharpening kernels
        kernels['sharpen'] = np.array([
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0]
        ])
        
        kernels['unsharp_mask'] = np.array([
            [-1, -1, -1],
            [-1, 9, -1],
            [-1, -1, -1]
        ])
        
        return kernels
    
    def apply_convolution(self, image, kernel):
        """Apply convolution with a kernel"""
        return ndimage.convolve(image, kernel, mode='reflect')
    
    def edge_detection_methods(self, image):
        """Various edge detection methods"""
        edges = {}
        
        # Sobel edge detection
        sobel_x = self.apply_convolution(image, np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]))
        sobel_y = self.apply_convolution(image, np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]))
        edges['sobel_magnitude'] = np.sqrt(sobel_x**2 + sobel_y**2)
        edges['sobel_direction'] = np.arctan2(sobel_y, sobel_x)
        
        # Prewitt edge detection
        prewitt_x = self.apply_convolution(image, np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]))
        prewitt_y = self.apply_convolution(image, np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]))
        edges['prewitt_magnitude'] = np.sqrt(prewitt_x**2 + prewitt_y**2)
        
        # Roberts cross-gradient
        roberts_x = self.apply_convolution(image, np.array([[1, 0], [0, -1]]))
        roberts_y = self.apply_convolution(image, np.array([[0, 1], [-1, 0]]))
        edges['roberts_magnitude'] = np.sqrt(roberts_x**2 + roberts_y**2)
        
        # Laplacian edge detection
        edges['laplacian'] = self.apply_convolution(image, np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]]))
        
        # Canny edge detection (using skimage)
        edges['canny'] = feature.canny(image, sigma=1, low_threshold=0.1, high_threshold=0.2)
        
        return edges
    
    def noise_reduction_methods(self, image, noise_type='gaussian'):
        """Various noise reduction methods"""
        
        # Add noise to demonstrate
        if noise_type == 'gaussian':
            noise = np.random.normal(0, 0.1, image.shape)
            noisy_image = image + noise
        elif noise_type == 'salt_pepper':
            noisy_image = image.copy()
            # Salt noise
            salt = np.random.random(image.shape) < 0.05
            noisy_image[salt] = 1
            # Pepper noise
            pepper = np.random.random(image.shape) < 0.05
            noisy_image[pepper] = 0
        else:
            noisy_image = image
        
        # Clip values
        noisy_image = np.clip(noisy_image, 0, 1)
        
        denoised = {}
        denoised['original'] = image
        denoised['noisy'] = noisy_image
        
        # Mean filtering
        denoised['mean_3x3'] = self.apply_convolution(noisy_image, np.ones((3, 3)) / 9)
        denoised['mean_5x5'] = self.apply_convolution(noisy_image, np.ones((5, 5)) / 25)
        
        # Gaussian filtering
        denoised['gaussian_blur'] = filters.gaussian(noisy_image, sigma=1)
        
        # Median filtering
        denoised['median_3x3'] = filters.median(noisy_image, np.ones((3, 3)))
        denoised['median_5x5'] = filters.median(noisy_image, np.ones((5, 5)))
        
        # Bilateral filtering (simplified implementation)
        try:
            # Using OpenCV if available
            noisy_uint8 = (noisy_image * 255).astype(np.uint8)
            bilateral = cv2.bilateralFilter(noisy_uint8, 9, 75, 75)
            denoised['bilateral'] = bilateral.astype(np.float64) / 255
        except:
            # Fallback to Gaussian if OpenCV not available
            denoised['bilateral'] = filters.gaussian(noisy_image, sigma=1)
        
        return denoised
    
    def demonstrate_filtering(self, image):
        """Demonstrate various filtering techniques"""
        
        print("\n🌊 Image Filtering Demonstration")
        print("=" * 40)
        
        # Convert to grayscale
        if len(image.shape) == 3:
            image_gray = rgb2gray(image)
        else:
            image_gray = image
        
        # Create kernels
        kernels = self.create_kernels()
        
        # Apply basic filters
        filtered_images = {}
        filtered_images['original'] = image_gray
        
        for kernel_name, kernel in list(kernels.items())[:6]:
            filtered_images[kernel_name] = self.apply_convolution(image_gray, kernel)
        
        # Visualize basic filtering
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for idx, (name, img) in enumerate(list(filtered_images.items())[:8]):
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(name.replace('_', ' ').title())
            axes[idx].axis('off')
        
        plt.suptitle('Basic Image Filtering', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # Edge detection
        edges = self.edge_detection_methods(image_gray)
        
        # Visualize edge detection
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.ravel()
        
        edge_methods = ['sobel_magnitude', 'prewitt_magnitude', 'roberts_magnitude', 
                       'laplacian', 'canny']
        
        for idx, method in enumerate(edge_methods):
            if idx < len(axes):
                if method == 'canny':
                    axes[idx].imshow(edges[method], cmap='gray')
                else:
                    axes[idx].imshow(np.abs(edges[method]), cmap='gray')
                axes[idx].set_title(method.replace('_', ' ').title())
                axes[idx].axis('off')
        
        plt.suptitle('Edge Detection Methods', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # Noise reduction
        denoised = self.noise_reduction_methods(image_gray, 'gaussian')
        
        # Visualize noise reduction
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.ravel()
        
        for idx, (name, img) in enumerate(list(denoised.items())[:8]):
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(name.replace('_', ' ').title())
            axes[idx].axis('off')
        
        plt.suptitle('Noise Reduction Methods', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        return filtered_images, edges, denoised

# Demonstrate filtering
filtering = ImageFiltering()
filter_results, edge_results, denoise_results = filtering.demonstrate_filtering(sample_images['camera'])
```

## 🎨 Color Spaces and Analysis

### Color Space Conversions and Analysis

```python
class ColorAnalysis:
    """Color space analysis and processing"""
    
    def __init__(self):
        pass
    
    def convert_color_spaces(self, image):
        """Convert between different color spaces"""
        color_spaces = {}
        
        # Ensure image is RGB
        if len(image.shape) == 2:
            # Convert grayscale to RGB
            image = np.stack([image] * 3, axis=-1)
        
        color_spaces['RGB'] = image
        
        # Convert to other color spaces
        color_spaces['HSV'] = rgb2hsv(image)
        
        # Lab color space (simplified conversion)
        # Note: This is a simplified conversion for demonstration
        gray = rgb2gray(image)
        color_spaces['Grayscale'] = gray
        
        # Individual channels
        color_spaces['Red_Channel'] = image[:, :, 0]
        color_spaces['Green_Channel'] = image[:, :, 1]
        color_spaces['Blue_Channel'] = image[:, :, 2]
        
        if 'HSV' in color_spaces:
            hsv = color_spaces['HSV']
            color_spaces['Hue'] = hsv[:, :, 0]
            color_spaces['Saturation'] = hsv[:, :, 1]
            color_spaces['Value'] = hsv[:, :, 2]
        
        return color_spaces
    
    def analyze_color_distribution(self, image):
        """Analyze color distribution in image"""
        analysis = {}
        
        if len(image.shape) == 3:
            # RGB histogram
            colors = ['red', 'green', 'blue']
            for i, color in enumerate(colors):
                hist, bins = np.histogram(image[:, :, i].ravel(), bins=256, range=(0, 1))
                analysis[f'{color}_histogram'] = (hist, bins)
            
            # Dominant colors using K-means
            pixels = image.reshape(-1, 3)
            kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
            kmeans.fit(pixels)
            
            dominant_colors = kmeans.cluster_centers_
            labels = kmeans.labels_
            
            # Calculate color percentages
            unique_labels, counts = np.unique(labels, return_counts=True)
            percentages = counts / len(labels) * 100
            
            analysis['dominant_colors'] = dominant_colors
            analysis['color_percentages'] = percentages
        
        return analysis
    
    def color_segmentation(self, image, method='kmeans', n_segments=5):
        """Segment image based on color"""
        segmented = {}
        
        if method == 'kmeans':
            # Reshape image to pixels
            pixels = image.reshape(-1, 3)
            
            # Apply K-means
            kmeans = KMeans(n_clusters=n_segments, random_state=42, n_init=10)
            labels = kmeans.fit_predict(pixels)
            
            # Create segmented image
            segmented_image = kmeans.cluster_centers_[labels]
            segmented['kmeans'] = segmented_image.reshape(image.shape)
            
            # Create label image
            segmented['labels'] = labels.reshape(image.shape[:2])
        
        elif method == 'watershed':
            # Watershed segmentation
            gray = rgb2gray(image)
            
            # Apply gradient
            gradient = filters.sobel(gray)
            
            # Markers for watershed
            markers = measure.label(gradient < 0.1)
            
            # Apply watershed
            segmented_image = segmentation.watershed(gradient, markers)
            segmented['watershed'] = segmented_image
        
        return segmented
    
    def demonstrate_color_analysis(self, image):
        """Demonstrate color analysis techniques"""
        
        print("\n🎨 Color Analysis Demonstration")
        print("=" * 40)
        
        # Ensure we have a color image
        if len(image.shape) == 2:
            # Use astronaut image which is color
            image = sample_images['astronaut']
        
        # Color space conversions
        color_spaces = self.convert_color_spaces(image)
        
        # Visualize color spaces
        fig, axes = plt.subplots(3, 3, figsize=(12, 12))
        axes = axes.ravel()
        
        space_names = ['RGB', 'Grayscale', 'Red_Channel', 'Green_Channel', 'Blue_Channel',
                      'Hue', 'Saturation', 'Value']
        
        for idx, name in enumerate(space_names):
            if idx < len(axes) and name in color_spaces:
                img = color_spaces[name]
                if name in ['Hue', 'Saturation', 'Value', 'Grayscale', 'Red_Channel', 'Green_Channel', 'Blue_Channel']:
                    axes[idx].imshow(img, cmap='gray')
                else:
                    axes[idx].imshow(img)
                axes[idx].set_title(name.replace('_', ' '))
                axes[idx].axis('off')
        
        plt.suptitle('Color Space Representations', fontsize=16)
        plt.tight_layout()
        plt.show()
        
        # Color distribution analysis
        color_analysis = self.analyze_color_distribution(image)
        
        # Plot color histograms
        if 'red_histogram' in color_analysis:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            # RGB histograms
            colors = ['red', 'green', 'blue']
            for i, color in enumerate(colors):
                hist, bins = color_analysis[f'{color}_histogram']
                axes[0, 0].plot(bins[:-1], hist, color=color, alpha=0.7, label=color.capitalize())
            
            axes[0, 0].set_title('RGB Histograms')
            axes[0, 0].set_xlabel('Intensity')
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].legend()
            
            # Dominant colors
            if 'dominant_colors' in color_analysis:
                dominant_colors = color_analysis['dominant_colors']
                percentages = color_analysis['color_percentages']
                
                # Create color palette
                palette = np.zeros((50, len(dominant_colors) * 50, 3))
                for i, color in enumerate(dominant_colors):
                    palette[:, i*50:(i+1)*50] = color
                
                axes[0, 1].imshow(palette)
                axes[0, 1].set_title('Dominant Colors')
                axes[0, 1].axis('off')
                
                # Pie chart of color distribution
                axes[1, 0].pie(percentages, autopct='%1.1f%%', startangle=90,
                              colors=dominant_colors)
                axes[1, 0].set_title('Color Distribution')
            
            plt.tight_layout()
            plt.show()
        
        # Color segmentation
        segmented = self.color_segmentation(image, method='kmeans', n_segments=5)
        
        # Visualize segmentation
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        if 'kmeans' in segmented:
            axes[1].imshow(segmented['kmeans'])
            axes[1].set_title('K-means Segmentation')
            axes[1].axis('off')
        
        if 'labels' in segmented:
            axes[2].imshow(segmented['labels'], cmap='tab10')
            axes[2].set_title('Segmentation Labels')
            axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
        
        return color_spaces, color_analysis, segmented

# Demonstrate color analysis
color_analyzer = ColorAnalysis()
color_spaces, color_analysis, segmentation_results = color_analyzer.demonstrate_color_analysis(sample_images['astronaut'])
```

## 🔍 Feature Detection and Description

### Classical Computer Vision Features

```python
class FeatureDetection:
    """Feature detection and description methods"""
    
    def __init__(self):
        pass
    
    def harris_corner_detection(self, image, k=0.04, threshold=0.01):
        """Harris corner detection implementation"""
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = rgb2gray(image)
        else:
            gray = image
        
        # Compute image gradients
        Ix = filters.sobel_v(gray)
        Iy = filters.sobel_h(gray)
        
        # Compute products of derivatives
        Ixx = Ix * Ix
        Ixy = Ix * Iy
        Iyy = Iy * Iy
        
        # Apply Gaussian filter to smooth
        sigma = 1
        Ixx = filters.gaussian(Ixx, sigma)
        Ixy = filters.gaussian(Ixy, sigma)
        Iyy = filters.gaussian(Iyy, sigma)
        
        # Compute Harris response
        det_M = Ixx * Iyy - Ixy * Ixy
        trace_M = Ixx + Iyy
        
        harris_response = det_M - k * (trace_M ** 2)
        
        # Find corners
        corners = harris_response > threshold * harris_response.max()
        
        return harris_response, corners
    
    def detect_blob_features(self, image):
        """Detect blob features using LoG and DoG"""
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = rgb2gray(image)
        else:
            gray = image
        
        # Laplacian of Gaussian (LoG) blobs
        log_blobs = feature.blob_log(gray, max_sigma=30, num_sigma=10, threshold=0.1)
        
        # Difference of Gaussian (DoG) blobs
        dog_blobs = feature.blob_dog(gray, max_sigma=30, threshold=0.1)
        
        # Determinant of Hessian (DoH) blobs
        doh_blobs = feature.blob_doh(gray, max_sigma=30, threshold=0.01)
        
        return {
            'log': log_blobs,
            'dog': dog_blobs,
            'doh': doh_blobs
        }
    
    def extract_hog_features(self, image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
        """Extract Histogram of Oriented Gradients (HOG) features"""
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = rgb2gray(image)
        else:
            gray = image
        
        # Extract HOG features
        hog_features, hog_image = feature.hog(
            gray,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            visualize=True
        )
        
        return hog_features, hog_image
    
    def extract_lbp_features(self, image, radius=3, n_points=24):
        """Extract Local Binary Pattern (LBP) features"""
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = rgb2gray(image)
        else:
            gray = image
        
        # Convert to uint8
        gray_uint8 = (gray * 255).astype(np.uint8)
        
        # Extract LBP
        lbp = feature.local_binary_pattern(gray_uint8, n_points, radius, method='uniform')
        
        # Calculate histogram
        hist, bins = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2))
        
        return lbp, hist
    
    def demonstrate_feature_detection(self, image):
        """Demonstrate various feature detection methods"""
        
        print("\n🔍 Feature Detection Demonstration")
        print("=" * 40)
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = rgb2gray(image)
        else:
            gray = image
        
        # Harris corner detection
        harris_response, corners = self.harris_corner_detection(gray)
        
        # Blob detection
        blobs = self.detect_blob_features(gray)
        
        # HOG features
        hog_features, hog_image = self.extract_hog_features(gray)
        
        # LBP features
        lbp_image, lbp_hist = self.extract_lbp_features(gray)
        
        # Visualize results
        fig, axes = plt.subplots(3, 3, figsize=(15, 15))
        
        # Original image
        axes[0, 0].imshow(gray, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Harris corners
        axes[0, 1].imshow(gray, cmap='gray')
        # Overlay corners
        corner_coords = np.where(corners)
        axes[0, 1].plot(corner_coords[1], corner_coords[0], 'r+', markersize=10)
        axes[0, 1].set_title(f'Harris Corners ({len(corner_coords[0])} found)')
        axes[0, 1].axis('off')
        
        # Harris response
        axes[0, 2].imshow(harris_response, cmap='hot')
        axes[0, 2].set_title('Harris Response')
        axes[0, 2].axis('off')
        
        # Blob detection - LoG
        axes[1, 0].imshow(gray, cmap='gray')
        for blob in blobs['log']:
            y, x, r = blob
            circle = plt.Circle((x, y), r, color='red', fill=False, linewidth=2)
            axes[1, 0].add_patch(circle)
        axes[1, 0].set_title(f'LoG Blobs ({len(blobs["log"])} found)')
        axes[1, 0].axis('off')
        
        # Blob detection - DoG
        axes[1, 1].imshow(gray, cmap='gray')
        for blob in blobs['dog']:
            y, x, r = blob
            circle = plt.Circle((x, y), r, color='blue', fill=False, linewidth=2)
            axes[1, 1].add_patch(circle)
        axes[1, 1].set_title(f'DoG Blobs ({len(blobs["dog"])} found)')
        axes[1, 1].axis('off')
        
        # HOG visualization
        axes[1, 2].imshow(hog_image, cmap='gray')
        axes[1, 2].set_title('HOG Features')
        axes[1, 2].axis('off')
        
        # LBP image
        axes[2, 0].imshow(lbp_image, cmap='gray')
        axes[2, 0].set_title('LBP Image')
        axes[2, 0].axis('off')
        
        # LBP histogram
        axes[2, 1].bar(range(len(lbp_hist)), lbp_hist)
        axes[2, 1].set_title('LBP Histogram')
        axes[2, 1].set_xlabel('LBP Pattern')
        axes[2, 1].set_ylabel('Frequency')
        
        # Feature summary
        feature_info = f"Features Detected:\n"
        feature_info += f"Harris Corners: {len(corner_coords[0])}\n"
        feature_info += f"LoG Blobs: {len(blobs['log'])}\n"
        feature_info += f"DoG Blobs: {len(blobs['dog'])}\n"
        feature_info += f"DoH Blobs: {len(blobs['doh'])}\n"
        feature_info += f"HOG Features: {len(hog_features)}\n"
        feature_info += f"LBP Histogram bins: {len(lbp_hist)}"
        
        axes[2, 2].text(0.1, 0.5, feature_info, fontsize=10,
                       verticalalignment='center', transform=axes[2, 2].transAxes)
        axes[2, 2].axis('off')
        axes[2, 2].set_title('Feature Summary')
        
        plt.tight_layout()
        plt.show()
        
        return {
            'harris_response': harris_response,
            'corners': corners,
            'blobs': blobs,
            'hog_features': hog_features,
            'hog_image': hog_image,
            'lbp_image': lbp_image,
            'lbp_histogram': lbp_hist
        }

# Demonstrate feature detection
feature_detector = FeatureDetection()
feature_results = feature_detector.demonstrate_feature_detection(sample_images['coins'])
```

## 📚 Summary

We've covered fundamental computer vision concepts and techniques:

### Key Concepts Mastered

1. **Image Fundamentals**: Digital representation, properties, and basic analysis
2. **Image Operations**: Point operations, geometric transformations, and manipulations
3. **Image Filtering**: Spatial domain filtering, edge detection, and noise reduction
4. **Color Analysis**: Color spaces, segmentation, and distribution analysis
5. **Feature Detection**: Classical methods like Harris corners, blob detection, HOG, and LBP

### Technical Skills Developed

- Understanding digital image representation and properties
- Implementing basic image processing operations from scratch
- Applying various filtering techniques for enhancement and analysis
- Working with different color spaces and color-based segmentation
- Extracting and describing visual features for computer vision tasks

### Foundation for Advanced Topics

This foundation prepares you for:
- Deep learning approaches to computer vision
- Convolutional Neural Networks (CNNs)
- Object detection and recognition systems
- Advanced feature learning and representation
- Modern computer vision applications

---

**Ready to see through the eyes of machines? Let's process visual information! 👁️**