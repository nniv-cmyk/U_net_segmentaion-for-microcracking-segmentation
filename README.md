# U-Net Segmentation for Microcracking Detection

A deep learning project implementing U-Net with pretrained ResNet50 encoder for semantic segmentation of microcracks and surface defects in fruit pericarp structures.

## Overview

This project uses a U-Net architecture with a pretrained ResNet50 encoder to perform pixel-wise segmentation of microcracking patterns in eggplant fruit surfaces. The model is trained to identify and segment defect regions, which is crucial for understanding fruit shelf life and quality assessment.

## Features

- **U-Net Architecture** with pretrained ResNet50 encoder from ImageNet
- **Custom Dataset Class** for handling image-mask pairs in COCO format
- **Data Augmentation Pipeline** using Albumentations library
- **Color Space Analysis** including CIELAB conversion for defect characterization
- **K-means Clustering** for unsupervised defect pattern detection
- **JSON Annotation Processing** for COCO format datasets
- **Comprehensive Visualization** tools for predictions and analysis

## Project Structure

```
.
├── data/                           # Data directory
│   ├── images/                     # Raw images
│   ├── annotations/                # COCO JSON annotations
│   └── masks/                      # Ground truth masks
├── notebooks/                      # Jupyter notebooks
│   ├── exploration/                # Data exploration notebooks
│   └── training/                   # Model training notebooks
├── src/                            # Source code
│   └── utils/                      # Utility functions
├── models/                         # Trained model checkpoints
├── results/                        # Prediction results and visualizations
├── docs/                           # Documentation
└── README.md                       # This file
```

## Requirements

- Python 3.7+
- PyTorch 1.9+
- segmentation-models-pytorch
- albumentations
- OpenCV
- NumPy
- Pandas
- Matplotlib
- scikit-image

See `requirements.txt` for complete dependencies.

## Installation

```bash
# Clone the repository
git clone https://github.com/nniv-cmyk/U_net_segmentaion-for-microcracking-segmentation.git
cd U_net_segmentaion-for-microcracking-segmentation

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

The main training notebook is located in the notebooks directory. To train the model:

1. Prepare your dataset in COCO format with images and corresponding masks
2. Update the data directories in the training notebook
3. Run the training cells

```python
# Example training configuration
ENCODER = 'resnet50'
ENCODER_WEIGHTS = 'imagenet'
EPOCHS = 10
BATCH_SIZE = 4
```

### Data Preprocessing

The project includes utilities for:
- Converting polygon annotations to binary masks
- Processing COCO JSON format annotations
- Image augmentation and preprocessing
- Color space transformations (RGB to CIELAB)

### Prediction

To generate predictions on test images:

```python
# Load trained model
best_model = torch.load('./models/best_model.pth')

# Run inference on test dataset
# See notebooks for detailed examples
```

## Model Architecture

The project uses U-Net with the following specifications:

- **Encoder**: ResNet50 pretrained on ImageNet
- **Decoder**: U-Net decoder with skip connections
- **Loss Function**: Dice Loss
- **Metrics**: Intersection over Union (IoU)
- **Optimizer**: Adam (lr=0.0001)
- **Input Size**: 256x256 (with augmentation from 4400x1500)

## Data Augmentation

Training augmentations include:
- Random cropping (256x256)
- Horizontal/Vertical flipping
- Random 90-degree rotation
- Resizing and padding for validation

## Results

The model achieves semantic segmentation of microcracking patterns with:
- Real-time prediction capabilities
- Visualization of prediction masks
- Contour-based defect analysis
- Color distribution analysis in LAB space

## Key Notebooks

- `unet-with-pretrained-resnet50-Eggplant.ipynb` - Main training pipeline
- `CIELAB.ipynb` - Color space analysis
- `Kmeans.ipynb` - Clustering-based defect detection
- `Json_file_processing.ipynb` - Annotation processing utilities
- `EEM_plot.ipynb` - Exploratory data analysis

## Utilities

### JSON Processing (`src/utils/`)
- `json_file.py` - Convert COCO annotations to masks
- `json_mskrcnn.py` - Mask R-CNN format conversion
- `jsonmaskssameImage.py` - Handle multiple masks per image
- `overlay_mask.py` - Visualization utilities

## Citation

If you use this code in your research, please cite:

```
@misc{unet-microcracking-segmentation,
  author = {Your Name},
  title = {U-Net Segmentation for Microcracking Detection},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/nniv-cmyk/U_net_segmentaion-for-microcracking-segmentation}
}
```

## Related Research

This project builds on research regarding pericarp structure and fruit shelf life. See `docs/` for related papers.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- U-Net architecture: [Ronneberger et al.](https://arxiv.org/abs/1505.04597)
- Segmentation Models PyTorch library
- PyTorch and Albumentations communities

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or collaboration opportunities, please open an issue on GitHub.
