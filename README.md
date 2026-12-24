# AI-Based Multi-Disease Chest X-Ray Analysis System

## 1. Project Overview

This project aims to develop an AI-based chest X-ray analysis system using Deep Learning.

The system will analyze chest X-ray images and predict the probability of 14 possible disease findings using multi-label classification.

The project also aims to provide an image visualization interface and Grad-CAM-based explanations.

**Note:** This is an educational and research prototype, not a clinically validated diagnostic system.

## 2. Technologies Used

- Python
- TensorFlow / Keras
- NumPy and Pandas
- OpenCV and Pillow
- Scikit-learn
- Matplotlib
- Flask
- HTML, CSS and JavaScript
- SQLite

## 3. Dataset

Dataset: NIH ChestX-ray14

- 112,120 chest X-ray images
- 30,805 unique patients
- 14 disease findings

The dataset is not included in this GitHub repository because of its size and redistribution considerations.

Team members must obtain authorized access to the dataset and arrange the files using the structure below.

## 4. Project Structure

```text
AI_Medical_Image_Analysis/
│
├── dataset/
│   └── NIH_ChestXray14/
│       ├── metadata/
│       ├── images/
│       └── archives/
│
├── notebooks/
│   ├── 01_dataset_analysis.py
│   ├── 02_visualize_xray_images.py
│   ├── 03_split_label_analysis.py
│   └── 04_cnn_training_analysis.py
│
├── src/
│   ├── preprocessing.py
│   ├── split_dataset.py
│   ├── data_loader.py
│   ├── cnn_model.py
│   └── train_cnn.py
│
├── models/
├── outputs/
├── static/
├── templates/
├── database/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 5. Setup Instructions

### Step 1: Clone the repository

```bash
git clone https://github.com/Shweta1444/AI_Medical_Image_Analysis.git
cd AI_Medical_Image_Analysis
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5: Prepare the dataset

Obtain the NIH ChestX-ray14 dataset through its authorized distribution source.

Place the metadata CSV in:

```text
dataset/NIH_ChestXray14/metadata/
```

Place extracted PNG images in:

```text
dataset/NIH_ChestXray14/images/
```

### Step 6: Run dataset verification

```bash
python verify_dataset.py
```

### Step 7: Run the data analysis

```bash
python notebooks/01_dataset_analysis.py
```

## 6. Current Development Status

- [x] Environment setup
- [x] Dataset download and verification
- [x] Exploratory data analysis
- [x] Image preprocessing test
- [x] Patient-level train/validation/test split
- [x] TensorFlow data loader
- [x] CNN architecture
- [x] CNN baseline training
- [ ] CNN evaluation
- [ ] DenseNet121 transfer learning
- [ ] Model comparison
- [ ] Grad-CAM visualization
- [ ] Flask backend
- [ ] Frontend development
- [ ] Database integration
- [ ] Final testing

## 7. Team Collaboration

All team members should work on separate Git branches.

1. Pull the latest changes from `main`.
2. Create a feature branch.
3. Make changes only to assigned modules.
4. Test your code.
5. Push your branch.
6. Create a Pull Request for review.

Do not directly push unfinished changes to `main`.

## 8. Important Notes

- Do not upload the complete dataset or dataset archives.
- Do not upload `.venv` or large trained model files.
- Do not commit passwords, API keys or other secrets.
- Keep module interfaces consistent.
- Document major changes in Git commits and Pull Requests.

## 9. Project Objective

To develop an educational multi-label chest X-ray analysis prototype using deep learning, with model evaluation and visual explanations.
