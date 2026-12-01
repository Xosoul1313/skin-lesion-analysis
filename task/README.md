# The assignment

This is the task I was given during my AI internship at Sword Inc. The original document is [`skin_lesion_task.docx`](skin_lesion_task.docx); its text is copied below so it can be read on GitHub.

---

## 🩺 Task: Skin Lesion Analysis Pipeline — Classical ML + Computer Vision

**Overview**

Build a pipeline that takes **dermoscopy images** of skin lesions and classifies them as benign or malignant — using classical computer vision feature extraction feeding into classical ML models (no deep learning as the core).

**Objectives**

1. **Data Collection & Preprocessing**
   - Use the public [ISIC 2018 dataset](https://challenge.isic-archive.com/data/) (skin lesion images with labels)
   - Handle class imbalance via oversampling (SMOTE) or class weighting
   - Apply preprocessing: hair removal, color normalization, lesion segmentation using thresholding/morphological ops (OpenCV)
2. **Feature Extraction (CV side)**
   - **Shape features**: lesion asymmetry, border irregularity, area/perimeter ratio
   - **Color features**: mean/std of RGB and HSV channels per region
   - **Texture features**: GLCM (Gray-Level Co-occurrence Matrix), LBP
   - These map directly to the clinical **ABCD rule** (Asymmetry, Border, Color, Diameter)
3. **Classical ML Classification**
   - Train and compare **SVM, Random Forest, and Gradient Boosting**
   - Use scikit-learn pipelines with proper scaling and cross-validation
   - Tune hyperparameters with GridSearch or RandomizedSearch
4. **Evaluation & Analysis**
   - Report accuracy, AUC-ROC, F1-score, confusion matrix
   - Analyze feature importance — which ABCD features matter most?
   - Bonus: compare against a CNN baseline
5. **Deliverable**
   - Clean Jupyter Notebook with documented code
   - Short write-up explaining clinical relevance of the features chosen

---

## Where each part is covered

| Requirement | Where |
|---|---|
| ISIC 2018 data | HAM10000, the ISIC 2018 classification training set ([`data/`](../data/)) |
| Class imbalance | `class_weight='balanced'` for the SVM and the Random Forest |
| Hair removal, color normalization, segmentation | Notebook steps 1–3, explained in the [main README](../README.md#how-it-works) |
| Shape, color and texture features | 29 features per lesion ([`data/README.md`](../data/README.md)) |
| SVM, Random Forest, Gradient Boosting with pipelines, cross-validation and grid search | Notebook, *Multi Model Evaluation Suite* onward |
| Accuracy, AUC-ROC, F1, confusion matrix | [Results](../README.md#results) |
| Feature importance by ABCD feature | [Which features matter](../README.md#which-features-matter) |
| Bonus: CNN baseline | Not done yet ([Next steps](../README.md#next-steps)) |
| Notebook and write-up on clinical relevance | [`skin_lesion_analysis.ipynb`](../skin_lesion_analysis.ipynb) and the [main README](../README.md#which-features-matter) |
