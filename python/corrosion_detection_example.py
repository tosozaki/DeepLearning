"""
Corrosion Detection - Example Usage

This script demonstrates how to use the corrosion detection system
to analyze images and identify corrosion spots.

Examples include:
1. Single image detection
2. Batch processing of multiple images
3. Generating heatmaps
4. Working with datasets
"""

from corrosion_detection import (
    CorrosionDetectionCNN,
    ImagePreprocessor,
    CorrosionDataset
)
import numpy as np
import os


def example_1_single_image_detection():
    """
    Example 1: Detect corrosion in a single image
    """
    print("\n" + "=" * 60)
    print("Example 1: Single Image Detection")
    print("=" * 60)

    # Initialize the model
    model = CorrosionDetectionCNN(input_size=(224, 224))
    print("✓ Model initialized")

    # For demonstration, we'll create a synthetic test
    print("\n• This example requires an actual image file")
    print("• Usage: result = model.detect_corrosion('path/to/image.jpg')")
    print("\n• Expected output:")
    print("  {")
    print("    'has_corrosion': True/False,")
    print("    'confidence': 0.85,")
    print("    'corrosion_probability': 0.85,")
    print("    'image_path': 'path/to/image.jpg'")
    print("  }")

    # Example with actual image (user needs to provide)
    example_image_path = "example_rust.jpg"
    if os.path.exists(example_image_path):
        result = model.detect_corrosion(example_image_path, threshold=0.5)
        print(f"\n✓ Analysis complete:")
        print(f"  • Has corrosion: {result['has_corrosion']}")
        print(f"  • Confidence: {result['confidence']:.2%}")
        print(f"  • Corrosion probability: {result['corrosion_probability']:.2%}")
    else:
        print(f"\n⚠ Sample image not found: {example_image_path}")
        print("  To test with your own image, place it in the current directory")


def example_2_batch_processing():
    """
    Example 2: Process multiple images at once
    """
    print("\n" + "=" * 60)
    print("Example 2: Batch Processing")
    print("=" * 60)

    # Initialize model
    model = CorrosionDetectionCNN(input_size=(224, 224))
    print("✓ Model initialized")

    # List of images to process
    image_paths = [
        "metal_surface_1.jpg",
        "metal_surface_2.jpg",
        "metal_surface_3.jpg",
        "pipe_section.jpg",
        "bridge_beam.jpg"
    ]

    print(f"\n• Processing {len(image_paths)} images...")
    print("• Usage: results = model.batch_detect(image_paths)")

    # Check which images exist
    existing_images = [path for path in image_paths if os.path.exists(path)]

    if existing_images:
        results = model.batch_detect(existing_images, threshold=0.5)

        print(f"\n✓ Batch processing complete:")
        corroded_count = sum(1 for r in results if r.get('has_corrosion'))
        print(f"  • Images processed: {len(results)}")
        print(f"  • Corrosion detected: {corroded_count}")
        print(f"  • Clean surfaces: {len(results) - corroded_count}")

        print("\n  Detailed results:")
        for i, result in enumerate(results, 1):
            status = "🔴 CORRODED" if result.get('has_corrosion') else "🟢 CLEAN"
            conf = result.get('confidence', 0)
            path = result.get('image_path', '')
            print(f"    {i}. {status} ({conf:.1%}) - {os.path.basename(path)}")
    else:
        print("\n⚠ No sample images found")
        print("  Expected output format:")
        print("    1. 🔴 CORRODED (85.3%) - metal_surface_1.jpg")
        print("    2. 🟢 CLEAN (92.1%) - metal_surface_2.jpg")


def example_3_heatmap_generation():
    """
    Example 3: Generate corrosion heatmap
    """
    print("\n" + "=" * 60)
    print("Example 3: Heatmap Generation")
    print("=" * 60)

    # Initialize model
    model = CorrosionDetectionCNN(input_size=(224, 224))
    print("✓ Model initialized")

    print("\n• Heatmaps show WHERE corrosion is located in the image")
    print("• Usage: heatmap = model.generate_heatmap('image.jpg')")

    example_image = "corroded_pipe.jpg"
    if os.path.exists(example_image):
        print(f"\n• Generating heatmap for: {example_image}")
        heatmap = model.generate_heatmap(example_image)

        print(f"✓ Heatmap generated:")
        print(f"  • Shape: {heatmap.shape}")
        print(f"  • Min value: {heatmap.min():.3f}")
        print(f"  • Max value: {heatmap.max():.3f}")
        print(f"  • Mean intensity: {heatmap.mean():.3f}")

        # Save heatmap visualization
        try:
            from PIL import Image
            heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8))
            heatmap_img.save('corrosion_heatmap.png')
            print(f"  • Saved to: corrosion_heatmap.png")
        except ImportError:
            print("  • Install Pillow to save heatmap: pip install Pillow")
    else:
        print(f"\n⚠ Sample image not found: {example_image}")
        print("  Heatmap output: 2D array with intensity values [0, 1]")
        print("  • High values (bright) = likely corrosion")
        print("  • Low values (dark) = clean surface")


def example_4_image_preprocessing():
    """
    Example 4: Image preprocessing utilities
    """
    print("\n" + "=" * 60)
    print("Example 4: Image Preprocessing")
    print("=" * 60)

    # Initialize preprocessor
    preprocessor = ImagePreprocessor(target_size=(224, 224))
    print("✓ Preprocessor initialized")

    print("\n• Available preprocessing operations:")
    print("  1. Load and resize images")
    print("  2. Normalize to [0, 1] range")
    print("  3. Standardize (zero mean, unit variance)")
    print("  4. Data augmentation (flip, rotate)")

    # Create a sample synthetic image for demonstration
    print("\n• Creating synthetic test image...")
    test_image = np.random.randint(0, 256, (300, 300, 3), dtype=np.uint8)

    # Demonstrate preprocessing steps
    print("\n✓ Preprocessing steps:")

    # Normalize
    normalized = preprocessor.normalize(test_image.astype(np.float32))
    print(f"  1. Normalize: [{normalized.min():.2f}, {normalized.max():.2f}]")

    # Standardize
    standardized = preprocessor.standardize(normalized)
    print(f"  2. Standardize: mean={standardized.mean():.3f}, std={standardized.std():.3f}")

    # Augmentation examples
    augmented_h = preprocessor.augment(test_image, flip_horizontal=True)
    augmented_r = preprocessor.augment(test_image, rotation=90)
    print(f"  3. Augmentation:")
    print(f"     • Horizontal flip: {augmented_h.shape}")
    print(f"     • 90° rotation: {augmented_r.shape}")


def example_5_dataset_management():
    """
    Example 5: Managing corrosion datasets
    """
    print("\n" + "=" * 60)
    print("Example 5: Dataset Management")
    print("=" * 60)

    # Expected directory structure
    data_dir = "corrosion_data"

    print("• Expected dataset structure:")
    print(f"  {data_dir}/")
    print("  ├── corroded/")
    print("  │   ├── rust_sample_1.jpg")
    print("  │   ├── rust_sample_2.jpg")
    print("  │   └── ...")
    print("  └── non_corroded/")
    print("      ├── clean_sample_1.jpg")
    print("      ├── clean_sample_2.jpg")
    print("      └── ...")

    if os.path.exists(data_dir):
        dataset = CorrosionDataset(data_dir)
        print(f"\n✓ Dataset found: {data_dir}")

        # Load dataset
        image_paths, labels = dataset.load_dataset()
        corroded_count = sum(labels)
        clean_count = len(labels) - corroded_count

        print(f"\n✓ Dataset statistics:")
        print(f"  • Total images: {len(image_paths)}")
        print(f"  • Corroded samples: {corroded_count}")
        print(f"  • Clean samples: {clean_count}")

        # Split dataset
        train_paths, train_labels, val_paths, val_labels = dataset.split_dataset(train_ratio=0.8)
        print(f"\n✓ Train/validation split (80/20):")
        print(f"  • Training samples: {len(train_paths)}")
        print(f"  • Validation samples: {len(val_paths)}")
    else:
        print(f"\n⚠ Dataset directory not found: {data_dir}")
        print("  To create a dataset:")
        print(f"    1. Create directory: mkdir -p {data_dir}/{{corroded,non_corroded}}")
        print(f"    2. Add images to respective folders")
        print(f"    3. Run this script again")


def example_6_practical_workflow():
    """
    Example 6: Complete practical workflow
    """
    print("\n" + "=" * 60)
    print("Example 6: Practical Workflow")
    print("=" * 60)

    print("\n• Complete pipeline for corrosion inspection:")
    print("\n  Step 1: Initialize the model")
    print("    model = CorrosionDetectionCNN()")

    print("\n  Step 2: Analyze images from a directory")
    print("    import glob")
    print("    images = glob.glob('inspection_photos/*.jpg')")

    print("\n  Step 3: Batch detect corrosion")
    print("    results = model.batch_detect(images)")

    print("\n  Step 4: Generate report")
    print("    for result in results:")
    print("        if result['has_corrosion']:")
    print("            print(f'⚠ ALERT: {result[\"image_path\"]}')")
    print("            print(f'  Confidence: {result[\"confidence\"]:.1%}')")

    print("\n  Step 5: Create heatmaps for corroded images")
    print("    for result in results:")
    print("        if result['has_corrosion']:")
    print("            heatmap = model.generate_heatmap(result['image_path'])")
    print("            # Save or visualize heatmap")

    # If we have actual images, demonstrate
    inspection_dir = "inspection_photos"
    if os.path.exists(inspection_dir):
        import glob
        model = CorrosionDetectionCNN()

        images = glob.glob(os.path.join(inspection_dir, '*.jpg'))
        images.extend(glob.glob(os.path.join(inspection_dir, '*.png')))

        if images:
            print(f"\n✓ Found {len(images)} images in {inspection_dir}")
            results = model.batch_detect(images[:5])  # Process first 5

            print("\n✓ Inspection Results:")
            for result in results:
                if result.get('has_corrosion'):
                    print(f"  ⚠ ALERT: {os.path.basename(result['image_path'])}")
                    print(f"    Confidence: {result['confidence']:.1%}")
                else:
                    print(f"  ✓ OK: {os.path.basename(result['image_path'])}")


def create_sample_dataset():
    """
    Helper function to create a sample dataset structure
    """
    print("\n" + "=" * 60)
    print("Creating Sample Dataset Structure")
    print("=" * 60)

    data_dir = "corrosion_data"
    corroded_dir = os.path.join(data_dir, "corroded")
    non_corroded_dir = os.path.join(data_dir, "non_corroded")

    try:
        os.makedirs(corroded_dir, exist_ok=True)
        os.makedirs(non_corroded_dir, exist_ok=True)

        print(f"\n✓ Created dataset directories:")
        print(f"  • {corroded_dir}/")
        print(f"  • {non_corroded_dir}/")
        print("\n  Next steps:")
        print("    1. Add corrosion images to 'corroded' folder")
        print("    2. Add clean metal images to 'non_corroded' folder")
        print("    3. Run the detection examples")
    except Exception as e:
        print(f"\n✗ Error creating directories: {e}")


def main():
    """
    Main function - run all examples
    """
    print("\n" + "=" * 70)
    print(" " * 15 + "Corrosion Detection System")
    print(" " * 20 + "Usage Examples")
    print("=" * 70)

    print("\nThis script demonstrates various features of the corrosion")
    print("detection system. Each example is self-contained.\n")

    # Run all examples
    try:
        example_1_single_image_detection()
        example_2_batch_processing()
        example_3_heatmap_generation()
        example_4_image_preprocessing()
        example_5_dataset_management()
        example_6_practical_workflow()

        # Offer to create sample dataset structure
        print("\n" + "=" * 70)
        print("Setup Helper")
        print("=" * 70)
        print("\nWould you like to create the sample dataset structure?")
        print("This will create 'corrosion_data' directory with subfolders.")
        print("\nTo create it, run: create_sample_dataset()")

    except Exception as e:
        print(f"\n✗ Error during examples: {e}")
        import traceback
        traceback.print_exc()

    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print("\n✓ Corrosion detection system ready to use!")
    print("\nKey features:")
    print("  • Single image analysis")
    print("  • Batch processing")
    print("  • Heatmap generation")
    print("  • Image preprocessing")
    print("  • Dataset management")
    print("\nFor more information, see the documentation in corrosion_detection.py")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()
