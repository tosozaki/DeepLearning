"""
Corrosion Detection from Images using Deep Learning

This module implements a CNN-based corrosion detection system that can:
1. Load and preprocess images
2. Detect corrosion spots in photos
3. Classify regions as corroded or non-corroded
4. Generate heatmaps showing corrosion locations

Author: Deep Learning Library
"""

import numpy as np
from typing import Tuple, List, Optional
import os


class ImagePreprocessor:
    """
    Image preprocessing utilities for corrosion detection.
    Handles image loading, normalization, and augmentation.
    """

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        """
        Initialize the preprocessor.

        Parameters:
        -----------
        target_size : tuple
            Target image size (height, width)
        """
        self.target_size = target_size

    def load_image(self, image_path: str) -> np.ndarray:
        """
        Load an image from file path.

        Parameters:
        -----------
        image_path : str
            Path to the image file

        Returns:
        --------
        image : np.ndarray
            Loaded image as numpy array
        """
        try:
            from PIL import Image
            img = Image.open(image_path)
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            # Resize to target size
            img = img.resize(self.target_size)
            # Convert to numpy array
            img_array = np.array(img, dtype=np.float32)
            return img_array
        except ImportError:
            raise ImportError("PIL (Pillow) is required. Install with: pip install Pillow")

    def normalize(self, image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1] range.

        Parameters:
        -----------
        image : np.ndarray
            Input image

        Returns:
        --------
        normalized : np.ndarray
            Normalized image
        """
        return image / 255.0

    def standardize(self, image: np.ndarray) -> np.ndarray:
        """
        Standardize image (zero mean, unit variance).

        Parameters:
        -----------
        image : np.ndarray
            Input image

        Returns:
        --------
        standardized : np.ndarray
            Standardized image
        """
        mean = np.mean(image, axis=(0, 1), keepdims=True)
        std = np.std(image, axis=(0, 1), keepdims=True) + 1e-7
        return (image - mean) / std

    def augment(self, image: np.ndarray,
                flip_horizontal: bool = False,
                flip_vertical: bool = False,
                rotation: int = 0) -> np.ndarray:
        """
        Apply data augmentation to image.

        Parameters:
        -----------
        image : np.ndarray
            Input image
        flip_horizontal : bool
            Whether to flip horizontally
        flip_vertical : bool
            Whether to flip vertically
        rotation : int
            Rotation angle (0, 90, 180, 270)

        Returns:
        --------
        augmented : np.ndarray
            Augmented image
        """
        result = image.copy()

        if flip_horizontal:
            result = np.fliplr(result)

        if flip_vertical:
            result = np.flipud(result)

        if rotation != 0:
            k = rotation // 90
            result = np.rot90(result, k=k)

        return result

    def preprocess(self, image_path: str,
                   normalize: bool = True,
                   standardize: bool = False) -> np.ndarray:
        """
        Complete preprocessing pipeline.

        Parameters:
        -----------
        image_path : str
            Path to image file
        normalize : bool
            Whether to normalize to [0, 1]
        standardize : bool
            Whether to standardize (zero mean, unit variance)

        Returns:
        --------
        processed : np.ndarray
            Preprocessed image
        """
        image = self.load_image(image_path)

        if normalize:
            image = self.normalize(image)

        if standardize:
            image = self.standardize(image)

        return image


class ConvolutionalLayer:
    """
    Convolutional layer for feature extraction.
    Implements 2D convolution operation.
    """

    def __init__(self, n_filters: int, filter_size: int, stride: int = 1, padding: int = 0):
        """
        Initialize convolutional layer.

        Parameters:
        -----------
        n_filters : int
            Number of filters (output channels)
        filter_size : int
            Size of convolutional filters (assumed square)
        stride : int
            Stride of convolution
        padding : int
            Padding size
        """
        self.n_filters = n_filters
        self.filter_size = filter_size
        self.stride = stride
        self.padding = padding
        self.filters = None
        self.bias = None

    def initialize_filters(self, input_channels: int):
        """
        Initialize filters using He initialization.

        Parameters:
        -----------
        input_channels : int
            Number of input channels
        """
        # He initialization for ReLU activation
        std = np.sqrt(2.0 / (self.filter_size * self.filter_size * input_channels))
        self.filters = np.random.randn(
            self.n_filters, input_channels, self.filter_size, self.filter_size
        ) * std
        self.bias = np.zeros(self.n_filters)

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass through convolutional layer.

        Parameters:
        -----------
        input_data : np.ndarray
            Input tensor (batch_size, channels, height, width)
            or (channels, height, width) for single image

        Returns:
        --------
        output : np.ndarray
            Convolved output
        """
        # Handle single image case
        single_image = False
        if input_data.ndim == 3:
            input_data = input_data[np.newaxis, ...]
            single_image = True

        batch_size, in_channels, in_h, in_w = input_data.shape

        # Initialize filters if not done
        if self.filters is None:
            self.initialize_filters(in_channels)

        # Calculate output dimensions
        out_h = (in_h + 2 * self.padding - self.filter_size) // self.stride + 1
        out_w = (in_w + 2 * self.padding - self.filter_size) // self.stride + 1

        # Apply padding if needed
        if self.padding > 0:
            input_data = np.pad(input_data,
                               ((0, 0), (0, 0),
                                (self.padding, self.padding),
                                (self.padding, self.padding)),
                               mode='constant')

        # Initialize output
        output = np.zeros((batch_size, self.n_filters, out_h, out_w))

        # Perform convolution
        for n in range(batch_size):
            for f in range(self.n_filters):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        h_end = h_start + self.filter_size
                        w_start = j * self.stride
                        w_end = w_start + self.filter_size

                        receptive_field = input_data[n, :, h_start:h_end, w_start:w_end]
                        output[n, f, i, j] = np.sum(receptive_field * self.filters[f]) + self.bias[f]

        if single_image:
            output = output[0]

        return output


class MaxPoolingLayer:
    """
    Max pooling layer for downsampling.
    """

    def __init__(self, pool_size: int = 2, stride: int = 2):
        """
        Initialize max pooling layer.

        Parameters:
        -----------
        pool_size : int
            Size of pooling window
        stride : int
            Stride of pooling
        """
        self.pool_size = pool_size
        self.stride = stride

    def forward(self, input_data: np.ndarray) -> np.ndarray:
        """
        Forward pass through max pooling layer.

        Parameters:
        -----------
        input_data : np.ndarray
            Input tensor

        Returns:
        --------
        output : np.ndarray
            Pooled output
        """
        # Handle single image case
        single_image = False
        if input_data.ndim == 3:
            input_data = input_data[np.newaxis, ...]
            single_image = True

        batch_size, channels, in_h, in_w = input_data.shape

        # Calculate output dimensions
        out_h = (in_h - self.pool_size) // self.stride + 1
        out_w = (in_w - self.pool_size) // self.stride + 1

        # Initialize output
        output = np.zeros((batch_size, channels, out_h, out_w))

        # Perform max pooling
        for n in range(batch_size):
            for c in range(channels):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        h_end = h_start + self.pool_size
                        w_start = j * self.stride
                        w_end = w_start + self.pool_size

                        pooling_region = input_data[n, c, h_start:h_end, w_start:w_end]
                        output[n, c, i, j] = np.max(pooling_region)

        if single_image:
            output = output[0]

        return output


class CorrosionDetectionCNN:
    """
    CNN-based corrosion detection model.

    Architecture:
    - Conv Layer 1: 32 filters, 3x3
    - ReLU + MaxPool
    - Conv Layer 2: 64 filters, 3x3
    - ReLU + MaxPool
    - Conv Layer 3: 128 filters, 3x3
    - ReLU + MaxPool
    - Fully Connected Layers
    - Output: Corrosion probability
    """

    def __init__(self, input_size: Tuple[int, int] = (224, 224)):
        """
        Initialize corrosion detection model.

        Parameters:
        -----------
        input_size : tuple
            Input image size (height, width)
        """
        self.input_size = input_size
        self.preprocessor = ImagePreprocessor(target_size=input_size)

        # Initialize layers
        self.conv1 = ConvolutionalLayer(n_filters=32, filter_size=3, padding=1)
        self.pool1 = MaxPoolingLayer(pool_size=2, stride=2)

        self.conv2 = ConvolutionalLayer(n_filters=64, filter_size=3, padding=1)
        self.pool2 = MaxPoolingLayer(pool_size=2, stride=2)

        self.conv3 = ConvolutionalLayer(n_filters=128, filter_size=3, padding=1)
        self.pool3 = MaxPoolingLayer(pool_size=2, stride=2)

        # Fully connected layers will be initialized during first forward pass
        self.fc_weights = None
        self.fc_bias = None

    def relu(self, x: np.ndarray) -> np.ndarray:
        """ReLU activation function."""
        return np.maximum(0, x)

    def sigmoid(self, x: np.ndarray) -> np.ndarray:
        """Sigmoid activation function."""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def forward(self, image: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Forward pass through the network.

        Parameters:
        -----------
        image : np.ndarray
            Input image (height, width, channels) in [0, 1] range

        Returns:
        --------
        corrosion_prob : float
            Probability of corrosion (0 to 1)
        feature_map : np.ndarray
            Feature map for visualization
        """
        # Convert from (H, W, C) to (C, H, W)
        x = np.transpose(image, (2, 0, 1))

        # Conv block 1
        x = self.conv1.forward(x)
        x = self.relu(x)
        x = self.pool1.forward(x)

        # Conv block 2
        x = self.conv2.forward(x)
        x = self.relu(x)
        x = self.pool2.forward(x)

        # Conv block 3
        x = self.conv3.forward(x)
        x = self.relu(x)
        feature_map = x.copy()  # Save for visualization
        x = self.pool3.forward(x)

        # Flatten
        x_flat = x.flatten()

        # Initialize FC layers if needed
        if self.fc_weights is None:
            self.fc_weights = np.random.randn(x_flat.shape[0], 1) * 0.01
            self.fc_bias = np.zeros(1)

        # Fully connected layer
        logits = np.dot(x_flat, self.fc_weights) + self.fc_bias
        corrosion_prob = self.sigmoid(logits)[0]

        return corrosion_prob, feature_map

    def detect_corrosion(self, image_path: str, threshold: float = 0.5) -> dict:
        """
        Detect corrosion in an image.

        Parameters:
        -----------
        image_path : str
            Path to the image file
        threshold : float
            Classification threshold (default: 0.5)

        Returns:
        --------
        result : dict
            Detection results containing:
            - has_corrosion: bool
            - confidence: float
            - corrosion_probability: float
            - image_path: str
        """
        # Preprocess image
        image = self.preprocessor.preprocess(image_path, normalize=True, standardize=False)

        # Forward pass
        corrosion_prob, feature_map = self.forward(image)

        # Make decision
        has_corrosion = corrosion_prob >= threshold

        return {
            'has_corrosion': bool(has_corrosion),
            'confidence': float(corrosion_prob if has_corrosion else 1 - corrosion_prob),
            'corrosion_probability': float(corrosion_prob),
            'image_path': image_path
        }

    def generate_heatmap(self, image_path: str) -> np.ndarray:
        """
        Generate a heatmap showing potential corrosion locations.

        Parameters:
        -----------
        image_path : str
            Path to the image file

        Returns:
        --------
        heatmap : np.ndarray
            Heatmap array showing corrosion intensity
        """
        # Preprocess image
        image = self.preprocessor.preprocess(image_path, normalize=True, standardize=False)

        # Forward pass to get feature maps
        _, feature_map = self.forward(image)

        # Average across channels to get single heatmap
        heatmap = np.mean(feature_map, axis=0)

        # Normalize to [0, 1]
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-7)

        # Resize heatmap to original image size
        try:
            from PIL import Image
            heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8))
            heatmap_img = heatmap_img.resize(self.input_size)
            heatmap = np.array(heatmap_img) / 255.0
        except ImportError:
            pass

        return heatmap

    def batch_detect(self, image_paths: List[str], threshold: float = 0.5) -> List[dict]:
        """
        Detect corrosion in multiple images.

        Parameters:
        -----------
        image_paths : list
            List of image file paths
        threshold : float
            Classification threshold

        Returns:
        --------
        results : list
            List of detection results for each image
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.detect_corrosion(image_path, threshold)
                results.append(result)
            except Exception as e:
                results.append({
                    'has_corrosion': None,
                    'confidence': 0.0,
                    'corrosion_probability': 0.0,
                    'image_path': image_path,
                    'error': str(e)
                })
        return results


class CorrosionDataset:
    """
    Dataset handler for corrosion detection.
    Manages loading and organizing corrosion images.
    """

    def __init__(self, data_dir: str):
        """
        Initialize dataset.

        Parameters:
        -----------
        data_dir : str
            Directory containing corrosion images
            Expected structure:
            data_dir/
                corroded/
                    image1.jpg
                    image2.jpg
                non_corroded/
                    image3.jpg
                    image4.jpg
        """
        self.data_dir = data_dir
        self.corroded_dir = os.path.join(data_dir, 'corroded')
        self.non_corroded_dir = os.path.join(data_dir, 'non_corroded')

    def load_dataset(self) -> Tuple[List[str], List[int]]:
        """
        Load all images and labels.

        Returns:
        --------
        image_paths : list
            List of image file paths
        labels : list
            List of labels (1 for corroded, 0 for non-corroded)
        """
        image_paths = []
        labels = []

        # Load corroded images
        if os.path.exists(self.corroded_dir):
            for filename in os.listdir(self.corroded_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    image_paths.append(os.path.join(self.corroded_dir, filename))
                    labels.append(1)

        # Load non-corroded images
        if os.path.exists(self.non_corroded_dir):
            for filename in os.listdir(self.non_corroded_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    image_paths.append(os.path.join(self.non_corroded_dir, filename))
                    labels.append(0)

        return image_paths, labels

    def split_dataset(self, train_ratio: float = 0.8) -> Tuple[List[str], List[int], List[str], List[int]]:
        """
        Split dataset into training and validation sets.

        Parameters:
        -----------
        train_ratio : float
            Ratio of training data (default: 0.8)

        Returns:
        --------
        train_paths : list
            Training image paths
        train_labels : list
            Training labels
        val_paths : list
            Validation image paths
        val_labels : list
            Validation labels
        """
        image_paths, labels = self.load_dataset()

        # Shuffle
        indices = np.random.permutation(len(image_paths))
        image_paths = [image_paths[i] for i in indices]
        labels = [labels[i] for i in indices]

        # Split
        split_idx = int(len(image_paths) * train_ratio)
        train_paths = image_paths[:split_idx]
        train_labels = labels[:split_idx]
        val_paths = image_paths[split_idx:]
        val_labels = labels[split_idx:]

        return train_paths, train_labels, val_paths, val_labels


# Example usage and testing
if __name__ == '__main__':
    print("=" * 60)
    print("Corrosion Detection System")
    print("=" * 60)

    # Initialize model
    print("\n1. Initializing corrosion detection model...")
    model = CorrosionDetectionCNN(input_size=(224, 224))
    print("   Model initialized successfully!")

    # Test with example image path (assuming user provides images)
    print("\n2. Usage Example:")
    print("   # Detect corrosion in a single image")
    print("   result = model.detect_corrosion('path/to/image.jpg')")
    print("   print(f'Has corrosion: {result[\"has_corrosion\"]}')")
    print("   print(f'Confidence: {result[\"confidence\"]:.2%}')")

    print("\n3. Batch Processing Example:")
    print("   # Process multiple images")
    print("   image_paths = ['img1.jpg', 'img2.jpg', 'img3.jpg']")
    print("   results = model.batch_detect(image_paths)")

    print("\n4. Generate Heatmap Example:")
    print("   # Generate corrosion heatmap")
    print("   heatmap = model.generate_heatmap('path/to/image.jpg')")
    print("   # Visualize heatmap using matplotlib")

    print("\n5. Dataset Structure:")
    print("   data/")
    print("   ├── corroded/")
    print("   │   ├── rust1.jpg")
    print("   │   └── rust2.jpg")
    print("   └── non_corroded/")
    print("       ├── clean1.jpg")
    print("       └── clean2.jpg")

    print("\n" + "=" * 60)
    print("Note: Install required dependencies:")
    print("  pip install numpy Pillow")
    print("=" * 60)
