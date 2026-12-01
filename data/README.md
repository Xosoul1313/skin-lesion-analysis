# Data

| File | Rows | What it is |
|---|---|---|
| `skin_lesion_features.csv` | 9,383 | The features the notebook extracted from each image (its batch extraction step). This is the input to every model. |
| `HAM10000_metadata.csv` | 10,015 | The HAM10000 metadata: one row per image, with its lesion ID, diagnosis, age, sex and body location. |

The 10,015 images themselves are not in this repo. Download them from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/data) or the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T).

## skin_lesion_features.csv

632 of the 10,015 images are missing because segmentation found no lesion in them (see "Limitations" in the main README).

| Column | Meaning |
|---|---|
| `img_id` | HAM10000 image ID, for example `ISIC_0027419` |
| `target_label` | 1 = malignant (melanoma `mel`, basal cell carcinoma `bcc`, actinic keratosis / intraepithelial carcinoma `akiec`); 0 = benign (all other diagnoses) |
| `circularity` | 4π × area / perimeter². 1.0 is a perfect circle; irregular borders score lower. |
| `solidity` | Lesion area / area of its convex hull. Notches and dents in the border lower it. |
| `asymmetry_vertical`, `asymmetry_horizontal` | The mask is moved so its center of mass sits at the image center, then flipped top-to-bottom (vertical) or left-to-right (horizontal). The score is the number of pixels where the mask and its flipped copy differ, divided by the pixels covered by either one. 0 = perfectly symmetric. |
| `mean_R`, `mean_G`, `mean_B`, `std_R`, `std_G`, `std_B` | Mean and standard deviation of each RGB channel inside the lesion mask (0–255) |
| `mean_H`, `mean_S`, `mean_V`, `std_H`, `std_S`, `std_V` | The same for hue, saturation and value (OpenCV scale: H is 0–179, S and V are 0–255) |
| `glcm_contrast`, `glcm_correlation`, `glcm_energy`, `glcm_homogeneity` | Gray-level co-occurrence matrix texture measures, on a box cropped around the lesion (distance 1, angle 0°) |
| `lbp_bin_0` … `lbp_bin_8` | Histogram of uniform local binary patterns (8 neighbors, radius 1) over the lesion pixels. There are 9 bins; the last one counts codes 8 and 9 together, because NumPy's last histogram bin includes its right edge. |

The features come from the images after hair removal and color normalization. The whole method is described in the main [README](../README.md#how-it-works).

Class counts: 7,544 benign and 1,839 malignant (19.6%).

## HAM10000_metadata.csv

| Column | Meaning |
|---|---|
| `lesion_id` | ID of the lesion. Some lesions were photographed more than once, so 10,015 images show 7,470 lesions. |
| `image_id` | ID of the image (matches `img_id` above) |
| `dx` | Diagnosis: `nv` (melanocytic nevus), `mel` (melanoma), `bkl` (benign keratosis), `bcc` (basal cell carcinoma), `akiec` (actinic keratosis / intraepithelial carcinoma), `vasc` (vascular lesion), `df` (dermatofibroma) |
| `dx_type` | How the diagnosis was confirmed: `histo` (histopathology), `follow_up`, `consensus` (expert consensus) or `confocal` (confocal microscopy) |
| `age`, `sex`, `localization` | Patient age, sex and body location of the lesion |

The `lesion_id` column is what [`extra_checks/split_check.py`](../extra_checks/split_check.py) uses to keep every photo of a lesion on one side of the split.

## License and citation

HAM10000 is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (attribution, non-commercial use only). `HAM10000_metadata.csv` is copied unchanged from the dataset, and `skin_lesion_features.csv` and the example figures in `images/` are derived from its images, so the same terms apply to them.

> Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161. https://doi.org/10.1038/sdata.2018.161
>
> Tschandl, P. (2018). The HAM10000 dataset [Data set]. Harvard Dataverse, V1. https://doi.org/10.7910/DVN/DBW86T
