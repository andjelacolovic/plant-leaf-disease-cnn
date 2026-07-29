# Plant Leaf Disease Classification (CNN)

A convolutional neural network built with **TensorFlow / Keras** that classifies plant-leaf
images as **Healthy** or **Diseased**. Developed for the **Neural Networks (NM)** course at the
University of Belgrade – School of Electrical Engineering (ETF).

## Dataset

[Plant Leaves for Image Classification](https://www.kaggle.com/datasets/csafrit2/plant-leaves-for-image-classification)
(Kaggle) — leaf images across multiple plant classes. In this project the original classes are
grouped into a **binary** problem: *healthy* vs *diseased*.

> The images are **not** included in this repository (large dataset). Download them from the
> Kaggle link above and arrange them as shown below.

```
Plants_2/
├─ train/                (one subfolder per original class)
├─ valid/
├─ test/
└─ images to predict/    (a few images to run predictions on)
```

## What the model does

- Loads the train / validation / test image sets and shows the class distribution.
- Groups the original classes into binary labels (**healthy / diseased**).
- **Preprocessing:** rescaling / normalization, data augmentation (random flip, rotation, zoom),
  and **class weighting** to handle class imbalance.
- **CNN architecture:** three `Conv2D + BatchNormalization + MaxPooling` blocks →
  `GlobalAveragePooling` → `Dense(64) + Dropout` → `Dense(1, sigmoid)`.
- **Training:** Adam optimizer, binary cross-entropy loss, and **EarlyStopping** as protection
  against overfitting.
- **Evaluation & visualization:** accuracy/loss curves over epochs, accuracy, precision, recall
  and F1-score (classification report), a confusion matrix, examples of correctly and
  incorrectly classified images, and predictions on new images.

## Requirements

Python 3.9+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Author

**Anđela Čolović** — Software Engineering student, University of Belgrade (ETF)
