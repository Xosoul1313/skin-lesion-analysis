# Skin Lesion Analysis: Classical Computer Vision + Machine Learning

A pipeline that takes a dermoscopy photo of a skin lesion and predicts whether it is **benign or malignant**, without deep learning. OpenCV and scikit-image turn each photo into 29 numbers that describe the lesion's shape, color and texture, the same things dermatologists look for with the ABCD rule. Classical scikit-learn models then classify those numbers.

The best model, an **SVM, scores ROC AUC 0.863 on 1,877 held-out photos and finds 76% of the malignant lesions** (281 of 368). When the test lesions are kept fully separate from training (no other photo of the same lesion in training), it still scores AUC 0.829 and finds 72% of them.

I built this as an assigned task during my AI internship at Sword Inc (summer 2026), on the public HAM10000 dataset (10,015 photos, the training set of the ISIC 2018 challenge).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Xosoul1313/skin-lesion-analysis/blob/main/skin_lesion_analysis.ipynb)

![Original photo, hair removed, color normalized, and the final lesion mask](images/pipeline.png)
<p align="center"><em>One photo through the pipeline: original, hair removed, color normalized, and the lesion mask the features are measured on. (HAM10000 image ISIC_0025276, a benign keratosis.)</em></p>

## Contents

- [The task](#the-task)
- [Results](#results)
- [Does the score hold up on new lesions?](#does-the-score-hold-up-on-new-lesions)
- [How it works](#how-it-works)
- [Which features matter](#which-features-matter)
- [Limitations](#limitations)
- [Run it](#run-it)
- [Files](#files)
- [What I learned](#what-i-learned)
- [Next steps](#next-steps)
- [References](#references)
- [Credits](#credits)

## The task

The full assignment is in [`task/`](task/) (the [original document](task/skin_lesion_task.docx) and a [readable copy](task/README.md) that also shows where each requirement is covered). In short: build a skin lesion classifier from classical computer vision features and classical ML models, with no deep learning at its core:

- **Data:** the public ISIC 2018 skin lesion images (HAM10000), and a way to deal with class imbalance (oversampling or class weights).
- **Preprocessing:** hair removal, color normalization, and lesion segmentation with thresholding and morphological operations in OpenCV.
- **Features:** shape (asymmetry, border irregularity, area/perimeter), color (mean and spread of the RGB and HSV channels) and texture (GLCM and LBP), tied to the clinical ABCD rule.
- **Models:** compare an SVM, a Random Forest and Gradient Boosting in scikit-learn pipelines, with scaling, cross-validation and hyperparameter search.
- **Evaluation:** accuracy, ROC AUC, F1 and confusion matrices, plus which features matter most.

## Results

Final test on 1,877 photos the models never saw (1,509 benign, 368 malignant). These numbers come from the notebook's own output.

| Model | ROC AUC | Malignant recall | Malignant precision | Malignant F1 | Accuracy | Tuned CV F1 |
|---|---|---|---|---|---|---|
| **SVM** (C = 100, gamma = 0.01) | **0.863** | **0.76** | 0.49 | **0.60** | 0.80 | 0.576 |
| Random Forest (50 trees, max depth 10) | 0.831 | 0.53 | 0.52 | 0.53 | 0.81 | 0.549 |
| Gradient Boosting (150 trees, depth 5, learning rate 0.2) | 0.837 | 0.39 | 0.64 | 0.48 | 0.84 | 0.474 |

*Recall: share of malignant lesions the model flags. Precision: share of its "malignant" calls that are right. Tuned CV F1: malignant-class F1 from 5-fold cross-validation on the training set during the grid search.*

- **Recall is the number to watch.** Missing a cancer costs far more than a false alarm, so the grid searches optimized F1 on the malignant class rather than accuracy. Accuracy is misleading here: a model that calls every lesion benign scores 80.4%.
- **The SVM is the best screener.** It catches 281 of the 368 malignant lesions and misses 87. The price is 294 false alarms among the 1,509 benign lesions (19.5%).
- **Gradient Boosting has the best accuracy but the worst recall.** It misses 61% of the malignant lesions. Unlike the SVM and the Random Forest, it was trained without class weights (scikit-learn's `GradientBoostingClassifier` has no `class_weight` option), so it leans toward the majority class: benign.
- **Tuning mattered most for the Random Forest.** Its cross-validated F1 went from 0.367 with default settings to 0.549 after the grid search. The SVM went from 0.566 to 0.576, and Gradient Boosting from 0.384 to 0.474.

<table>
  <tr>
    <td width="55%"><img src="images/roc_curves.png" alt="ROC curves of the three tuned models"></td>
    <td width="45%"><img src="images/confusion_matrix_svm.png" alt="Confusion matrix of the tuned SVM"></td>
  </tr>
  <tr>
    <td>ROC curves on the test set. The SVM's curve is highest across most of the range.</td>
    <td>The SVM's confusion matrix on the test set.</td>
  </tr>
</table>

<details>
<summary>Random Forest and Gradient Boosting confusion matrices</summary>
<br>
<table>
  <tr>
    <td><img src="images/confusion_matrix_random_forest.png" alt="Random Forest confusion matrix"></td>
    <td><img src="images/confusion_matrix_gradient_boosting.png" alt="Gradient Boosting confusion matrix"></td>
  </tr>
</table>
</details>

## Does the score hold up on new lesions?

HAM10000 has 10,015 photos of only 7,470 lesions: some lesions were photographed more than once. The notebook splits the data by photo, so **734 of the 1,877 test photos (39.1%) show a lesion that also has a different photo in the training set.** A model could score well on those by recognizing the lesion instead of learning what malignant lesions look like.

To measure how much this matters, [`extra_checks/split_check.py`](extra_checks/split_check.py) runs 5-fold cross-validation with the same three tuned models twice: once split by photo (like the notebook) and once split by lesion, so every photo of a lesion stays on one side.

![AUC and malignant recall when splitting by photo vs by lesion](images/split_check.png)

| Model | AUC, split by photo | AUC, split by lesion | Recall, split by photo | Recall, split by lesion |
|---|---|---|---|---|
| SVM | 0.848 ± 0.006 | **0.829 ± 0.015** | 0.755 ± 0.020 | **0.721 ± 0.040** |
| Random Forest | 0.826 ± 0.016 | 0.814 ± 0.016 | 0.563 ± 0.029 | 0.538 ± 0.038 |
| Gradient Boosting | 0.829 ± 0.016 | 0.818 ± 0.019 | 0.384 ± 0.038 | 0.353 ± 0.048 |

The drop is real but small: about 0.01–0.02 AUC and 0.03 recall. The models mostly learned general features of malignant lesions, not individual lesions, and the SVM stays the best model either way. Two more things this shows:

- The notebook's single test split (SVM AUC 0.863) came out above the 5-fold average for the same kind of split (0.848). Around **0.83 is a fair estimate for lesions the model has never seen.**
- The hyperparameters were chosen by the notebook's grid search on its photo-level training set and kept fixed here, so these numbers may still be slightly optimistic.

## How it works

All of this is in [`skin_lesion_analysis.ipynb`](skin_lesion_analysis.ipynb). Extracting the features from all 10,015 photos took about 24 minutes on Colab.

### 1. Hair removal

Hairs cross many lesions and would confuse the segmentation and the color measurements. Following the idea of DullRazor (Lee et al., 1997), a morphological **black-hat filter** (9 × 9) finds thin dark lines, a threshold turns them into a hair mask, and **inpainting** (Telea's method) fills those pixels from the skin around them. The mask also picks up the ruler marks on the left, so those mostly get erased too.

![Original photo, detected hair mask, cleaned photo](images/hair_removal.png)

### 2. Color normalization

The photos come from different cameras and lighting, so the same skin can look pinker or bluer from photo to photo. The **Gray World** method scales each color channel so its average equals the average of all three channels, which removes the overall color cast.

### 3. Lesion segmentation

The goal is a mask of just the lesion. The final method:

1. Convert to grayscale and boost local contrast with **CLAHE** (clip limit 3.0, 8 × 8 tiles), then blur slightly (5 × 5 Gaussian).
2. **Otsu's threshold**, inverted so the darker lesion becomes the foreground.
3. **Morphological closing** (7 × 7 ellipse) to fill small gaps, then **opening** (5 × 5 ellipse) to remove specks.
4. Find the outlines, **drop every region that touches the image border**, and keep the largest remaining one if it covers more than 1,000 pixels.

My first version had no CLAHE, no inversion and no border filter. Dermatoscope photos have dark corners from the round lens, and they threw off the threshold: the mask covered the skin around the lesion instead of the lesion. Inverting the threshold and dropping regions that touch the border fixed it.

![Original, hair removed, color normalized, first mask, final mask](images/segmentation_first_vs_final.png)
<p align="center"><em>4th panel: my first segmentation. 5th panel: the final one.</em></p>

### 4. Features (29 per lesion)

| ABCD rule | Feature | What it measures | Count |
|---|---|---|---|
| **A**symmetry | `asymmetry_vertical`, `asymmetry_horizontal` | How much the mask differs from its own mirror image, flipped top-to-bottom and left-to-right around its center of mass | 2 |
| **B**order | `circularity` | 4π × area / perimeter²: 1 for a circle, lower for ragged borders | 1 |
| | `solidity` | Lesion area / area of its convex hull: lower when the border has notches | 1 |
| **C**olor | `mean_` and `std_` of R, G, B, H, S, V | Average color and **how much the color varies** inside the lesion | 12 |
| Texture (**D**ifferential structures in the dermoscopy version) | `glcm_contrast`, `glcm_correlation`, `glcm_energy`, `glcm_homogeneity` | Gray-level co-occurrence matrix: how neighboring pixel intensities relate | 4 |
| | `lbp_bin_0` … `lbp_bin_8` | Histogram of uniform local binary patterns: small-scale texture such as spots, edges and flat areas | 9 |

The color and LBP features use only the pixels inside the lesion mask; the GLCM features use a box cropped tightly around it. The full column list is in [`data/README.md`](data/README.md), and the extracted features are in [`data/skin_lesion_features.csv`](data/skin_lesion_features.csv).

![Shape, RGB, HSV and LBP texture profile of one lesion](images/feature_profile.png)
<p align="center"><em>The feature profile of the example lesion above.</em></p>

### 5. Models

- **Labels:** melanoma (`mel`), basal cell carcinoma (`bcc`) and actinic keratosis / intraepithelial carcinoma (`akiec`) are malignant (1). The other four diagnoses are benign (0). That gives 7,544 benign and 1,839 malignant photos (19.6%).
- **Split:** 80% training (7,506 photos) and 20% test (1,877), stratified so both keep the same benign/malignant ratio (`random_state=42`).
- **Pipelines:** each model sits in a scikit-learn `Pipeline`. The SVM's pipeline includes a `StandardScaler`, so the scaling is learned only from the training folds in each cross-validation step. Tree models don't need scaling.
- **Class imbalance:** `class_weight='balanced'` for the SVM and the Random Forest, which makes a mistake on a rare malignant lesion cost more.
- **Baseline:** 5-fold stratified cross-validation of all three models with default settings.
- **Tuning:** `GridSearchCV` with 5-fold cross-validation, scored on malignant-class F1.

| Model | Search grid | Combinations | Best |
|---|---|---|---|
| SVM (RBF kernel) | C: 0.1, 1, 10, 100 · gamma: scale, auto, 0.001, 0.01, 0.1 | 20 | C = 100, gamma = 0.01 |
| Random Forest | trees: 50, 100, 200 · max depth: none, 10, 20 · min samples to split: 2, 5, 10 | 27 | 50 trees, depth 10, split 2 |
| Gradient Boosting | learning rate: 0.01, 0.1, 0.2 · trees: 50, 100, 150 · max depth: 3, 4, 5 | 27 | rate 0.2, 150 trees, depth 5 |

- **Evaluation:** classification report, confusion matrix and ROC AUC on the test set, then **permutation importance** for the SVM: shuffle one feature at a time (10 times each) and measure how much the test F1 drops.

## Which features matter

![Top 15 features for the SVM by permutation importance](images/svm_feature_importance.png)

| Rank | Feature | ABCD | Drop in test F1 when shuffled |
|---|---|---|---|
| 1 | `std_G` (green variation) | Color | 0.204 |
| 2 | `std_V` (brightness variation) | Color | 0.158 |
| 3 | `std_S` (saturation variation) | Color | 0.116 |
| 4 | `lbp_bin_0` (texture) | Texture | 0.109 |
| 5 | `mean_G` (average green) | Color | 0.103 |
| 6 | `solidity` (border notches) | Border | 0.097 |

**Color variation is what the model relies on most.** The three most important features all measure how much the color changes across the lesion, not its average color. That matches the C in the ABCD rule: several colors inside one lesion is a classic warning sign for melanoma. Border irregularity (`solidity`) and fine texture (`lbp_bin_0`) also make the top six.

**Asymmetry barely matters to this model.** Neither asymmetry score is in the top 15, even though asymmetry has the largest multiplier in the dermoscopy ABCD score (1.3, against 0.1 to 0.5 for the other criteria; Stolz et al., 1994). A possible reason: my asymmetry scores only compare the outline of the mask, while dermatologists also judge whether colors and structures are spread unevenly across the lesion.

**There is no diameter feature.** The clinical ABCD rule flags lesions wider than 6 mm, but the photos carry no physical scale, so a size in pixels doesn't translate to millimeters.

## Limitations

- **Photos of the same lesion are in both training and test sets.** Measured above: it raises the SVM's AUC by about 0.02.
- **632 photos (6.3%) got no features.** Segmentation produced an empty mask for them (517 benign, 115 malignant), so they were skipped. The border filter drops any region that touches the image edge, so a lesion that fills the frame gets no mask. A real system would need a fallback for those cases.
- **No deep learning baseline.** The task's bonus was to compare against a CNN, which I haven't done yet.
- **Gradient Boosting had no class weights.** Passing balanced `sample_weight` to its `fit` would likely raise its recall.
- **One dataset.** All results are on HAM10000. Performance on photos from other clinics or cameras is unknown.
- **Not a medical tool.** This is a learning project and must not be used to diagnose anyone.

<details>
<summary>Small issues in the notebook (left unchanged)</summary>
<br>

- In *Mapping the 7 Medical Classes*, the dictionary key `'vasv'` should be `'vasc'`, so vascular lesions get no value in that display column. The labels the models use are built separately in the feature extraction step, and they are correct (checked against the metadata in [`data/`](data/)).
- `plot_color_features` uses `mean_H` instead of `std_H` for the hue error bar. This only affects that one chart; the later feature dashboard uses `std_H`.
- `os.environ['PYTHINHASHSEED']` has a typo. It doesn't affect any result: the split and the models use their own `random_state=42`.

</details>

## Run it

**Notebook (Colab).** Click the Colab badge at the top.

1. Download HAM10000 from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/data).
2. In your Google Drive (`MyDrive`), put all 10,015 `.jpg` images in a folder named `Images Skin`, and put `HAM10000_metadata.csv` next to it.
3. Mount Drive in Colab and run the cells in order. The feature extraction writes `skin_lesion_features.csv` to `MyDrive` (about 24 minutes).

To skip the images and the 24-minute extraction, copy [`data/skin_lesion_features.csv`](data/skin_lesion_features.csv) to `MyDrive` and start at *Google Colab Drive CSV File*.

**The extra checks (local, no images needed):**

```bash
pip install -r requirements.txt
python extra_checks/reproduce_test_results.py   # reruns the final test; matches the notebook exactly
python extra_checks/split_check.py              # split by photo vs split by lesion (a few minutes)
```

Use scikit-learn 1.6.1 (pinned in `requirements.txt`). With it, all three models match the notebook's numbers exactly. Newer versions build slightly different Random Forest and Gradient Boosting models from the same seed.

## Files

```
skin-lesion-analysis/
├── skin_lesion_analysis.ipynb         the notebook, with all of its outputs
├── RESOURCES.md                       every website I used, by notebook section
├── task/
│   ├── skin_lesion_task.docx          the original assignment
│   └── README.md                      the assignment as text, and where each part is covered
├── requirements.txt
├── data/
│   ├── README.md                      column descriptions, dataset license and citation
│   ├── skin_lesion_features.csv       29 features for each of 9,383 photos (the notebook's output)
│   └── HAM10000_metadata.csv          HAM10000 metadata (lesion ID, diagnosis, age, sex, location)
├── images/                            figures from the notebook's outputs, plus split_check.png
└── extra_checks/
    ├── reproduce_test_results.py      reruns the final test from the features CSV
    ├── split_check.py                 split by photo vs split by lesion
    └── results/
        ├── reproduced_test_results.json
        └── split_check_results.json
```

The notebook is unchanged from my original. Everything in `extra_checks/` and the `split_check.png` figure were added afterwards for this repo.

## What I learned

- **Look at the mask, not just the numbers.** My first segmentation produced features that looked fine as numbers but described the skin around the lesion. Plotting each step showed the problem right away.
- **Accuracy can hide a useless model.** With 80% benign photos, calling everything benign scores 80%. Malignant recall, F1 and AUC say much more.
- **Check what is in your test set.** Several photos per lesion can leak into both sides of a split. Splitting by lesion is the honest test, and here it showed the results hold up.
- **Pipelines prevent leakage too.** Fitting the scaler inside each cross-validation fold keeps test-fold statistics out of training.
- **Class weights change the trade-off.** The two weighted models flag far more malignant lesions than the unweighted Gradient Boosting model.

## Next steps

1. Train a small CNN (for example a pretrained ResNet or EfficientNet) on the same lesion-grouped split, to see how much classical features leave on the table.
2. Re-tune the hyperparameters inside a lesion-grouped cross-validation.
3. Add a fallback for the 632 photos that got no mask, such as keeping the largest region near the center even when it touches the border.
4. Give Gradient Boosting balanced sample weights, and pick each model's decision threshold for a target recall instead of using 0.5.
5. Add color-based asymmetry: compare the color distribution of the two halves of the lesion, not just the outline.

## References

- Tschandl, P., Rosendahl, C., & Kittler, H. (2018). [The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions](https://doi.org/10.1038/sdata.2018.161). *Scientific Data*, 5, 180161.
- Codella, N., et al. (2019). [Skin Lesion Analysis Toward Melanoma Detection 2018: A Challenge Hosted by the International Skin Imaging Collaboration (ISIC)](https://arxiv.org/abs/1902.03368). arXiv:1902.03368.
- Stolz, W., et al. (1994). ABCD rule of dermatoscopy: a new practical method for early recognition of malignant melanoma. *European Journal of Dermatology*, 4(7), 521–527.
- Nachbar, F., et al. (1994). [The ABCD rule of dermatoscopy: high prospective value in the diagnosis of doubtful melanocytic skin lesions](https://doi.org/10.1016/s0190-9622(94)70061-3). *Journal of the American Academy of Dermatology*, 30(4), 551–559.
- Lee, T., Ng, V., Gallagher, R., Coldman, A., & McLean, D. (1997). DullRazor®: A software approach to hair removal from images. *Computers in Biology and Medicine*, 27(6), 533–543.

The documentation pages and tutorials I used while writing the code are listed in [`RESOURCES.md`](RESOURCES.md).

## Credits

- Dataset: HAM10000 (Tschandl et al., 2018), released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [`data/README.md`](data/README.md).
- I used Claude (Anthropic's AI assistant) to help write this README and the scripts in `extra_checks/`. The notebook, including the pipeline, the models and the results, is my own work.
