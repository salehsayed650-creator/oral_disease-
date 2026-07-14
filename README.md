# Oral Disease Classification (CNN vs Transfer Learning)

A deep learning project that classifies oral/dental images into **6 disease categories** using a custom-built CNN and two pretrained models (ResNet50 & EfficientNetB0), with a full performance comparison and a live Gradio demo.

## 🦷 Problem

Given an image of a mouth/teeth, classify it into one of the following 6 classes:

- Calculus
- Dental Caries
- Gingivitis
- Mouth Ulcer
- Tooth Discoloration
- Hypodontia

## 📊 Dataset

- Source: [Oral Diseases Dataset](https://www.kaggle.com/datasets/salmansajid05/oral-diseases) (Kaggle)
- ~12,300 original images across 6 classes (imbalanced — ranging from ~1,250 to ~2,800 images per class)
- **Note:** The raw dataset also ships with pre-generated "augmented" copies for some classes. These were excluded from the split to avoid **data leakage** (near-duplicate images ending up in both train and test sets), and augmentation is instead applied on-the-fly during training.

### Data Split

| Split | Ratio | Purpose |
|---|---|---|
| Train | 70% | Model learns from these images |
| Validation | 15% | Monitors overfitting during training |
| Test | 15% | Final, one-time evaluation on unseen data |

Split is **stratified per class** to preserve class balance across all three sets.

## 🧠 Models Compared

| Model | Type | Notes |
|---|---|---|
| Custom CNN | Built from scratch | 3 Conv blocks + Dense head |
| ResNet50 | Transfer Learning | ImageNet weights, frozen base + custom head |
| EfficientNetB0 | Transfer Learning | ImageNet weights, frozen base + custom head |

Each model was trained with:
- On-the-fly data augmentation (flip, rotation, zoom, contrast) — train set only
- Adam optimizer, categorical cross-entropy loss
- Early stopping on validation loss

## 📈 Results

| Model | Test Accuracy | Test Loss | Parameters |
|---|---|---|---|
| Custom CNN | _fill in_ | _fill in_ | _fill in_ |
| ResNet50 | _fill in_ | _fill in_ | _fill in_ |
| EfficientNetB0 | _fill in_ | _fill in_ | _fill in_ |

*(See the notebook for full confusion matrices and per-class classification reports.)*

## 🚀 Live Demo

The best-performing model (ResNet50) is deployed as an interactive **Gradio** app — upload a photo and get a prediction with confidence scores across all 6 classes.

```bash
pip install -r requirements.txt
python app.py
```

## 📁 Project Structure

```
oral-disease-classification/
├── notebook.ipynb        # Full training & comparison notebook (Kaggle)
├── app.py                # Gradio deployment script
├── requirements.txt       # Dependencies
└── README.md
```

## 🛠️ Tech Stack

`Python` · `TensorFlow / Keras` · `Gradio` · `scikit-learn` · `Kaggle Notebooks`

## 📌 How to Reproduce

1. Download the dataset from the [Kaggle link above](https://www.kaggle.com/datasets/salmansajid05/oral-diseases)
2. Run `notebook.ipynb` to reproduce the data split, training, and comparison
3. Trained models are saved as `.keras` files
4. Run `app.py` to launch the Gradio demo locally

## 🔮 Future Improvements

- Fine-tune the pretrained models (unfreeze top layers) for higher accuracy
- Address class imbalance with class weighting or focal loss
- Deploy permanently on Hugging Face Spaces

---

*This project was built as a learning exercise in image classification and transfer learning.*
