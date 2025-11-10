# U-Net Segmentation for Microcracking Detection

A deep learning project implementing U-Net architecture with ResNet50 encoder for semantic segmentation, specifically focused on microcracking detection in fruit surfaces (primarily eggplant).

## Project Overview

This repository contains implementation of U-Net neural network architecture for image segmentation tasks, with applications in:
- Microcracking detection on fruit surfaces
- Pericarp structure analysis
- Fruit quality assessment

## Repository Structure

```
.
├── notebooks/
│   ├── main/               # Main U-Net implementation notebooks
│   │   ├── unet-with-pretrained-resnet50-Eggplant.ipynb
│   │   ├── unet-with-pretrained-resnet50-encoder-pytorch.ipynb
│   │   ├── unet-resnet50-for-scene-understanding-pytorch.ipynb
│   │   └── multiclass-semantic-segmentation-pytorch.ipynb
│   └── experiments/        # Experimental notebooks
│       ├── pre-processing.ipynb
│       ├── CIELAB.ipynb
│       ├── Kmeans.ipynb
│       ├── EEM_plot.ipynb
│       └── others...
├── src/                    # Python utility scripts
│   ├── json_file.py
│   ├── json_mskrcnn.py
│   ├── jsonmaskssameImage.py
│   └── overlay_mask.py
├── data/                   # Data files
│   ├── annotations/        # COCO format annotation files
│   └── csv/                # CSV data files
├── images/                 # Image files
│   ├── test_images/        # Test input images
│   └── results/            # Output/result images
└── docs/                   # Documentation
    └── The Impact of Pericarp structure on Fruit Shelf.pdf
```

## Key Features

- **U-Net Architecture**: Implementation using pretrained ResNet50 as encoder
- **Multi-class Segmentation**: Support for semantic segmentation with multiple classes
- **Data Processing**: Tools for COCO format annotations and mask generation
- **Color Space Analysis**: CIELAB color space processing for better feature extraction
- **Pre-processing Pipeline**: Comprehensive data preprocessing workflows

## Main Notebooks

### Core Implementations

1. **unet-with-pretrained-resnet50-Eggplant.ipynb**: U-Net model specifically trained for eggplant segmentation
2. **unet-with-pretrained-resnet50-encoder-pytorch.ipynb**: Generic U-Net implementation with ResNet50 encoder
3. **unet-resnet50-for-scene-understanding-pytorch.ipynb**: Scene understanding application
4. **multiclass-semantic-segmentation-pytorch.ipynb**: Multi-class segmentation framework

### Experimental Notebooks

- **pre-processing.ipynb**: Data preprocessing pipeline
- **CIELAB.ipynb**: Color space transformation experiments
- **Kmeans.ipynb**: K-means clustering for segmentation
- **EEM_plot.ipynb**: Excitation-emission matrix visualization
- **Json_file_processing.ipynb**: JSON annotation file processing

## Utility Scripts

- **json_file.py**: JSON file manipulation utilities
- **json_mskrcnn.py**: Mask R-CNN format conversion
- **jsonmaskssameImage.py**: Handle multiple masks for same image
- **overlay_mask.py**: Mask overlay visualization

## Data Format

The project uses COCO format for annotations:
- Training annotations in `data/annotations/`
- CSV files for additional metadata in `data/csv/`
- Support for multiple annotation formats (eggplant_train_coco.json, pepper_circles_coco.json, etc.)

## Requirements

```
pytorch
torchvision
numpy
opencv-python
scikit-learn
matplotlib
pandas
jupyter
```

## Usage

1. Clone the repository
2. Install dependencies
3. Navigate to `notebooks/main/` for main implementations
4. Open desired notebook in Jupyter
5. Follow notebook instructions for training/inference

## Model Architecture

The project primarily uses:
- **Encoder**: Pretrained ResNet50 for feature extraction
- **Decoder**: U-Net upsampling path with skip connections
- **Output**: Pixel-wise segmentation masks

## Results

Sample results and visualizations can be found in `images/results/`:
- Mask overlays
- One-hot encoded predictions
- Hue distribution analysis
- Box plots for analysis

## Research

Related research paper included in `docs/`:
- "The Impact of Pericarp structure on Fruit Shelf.pdf"

## License

Please refer to the repository license file.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

## Contact

For questions or collaboration inquiries, please open an issue in this repository.
