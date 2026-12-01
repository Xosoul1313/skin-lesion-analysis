# Resources I used

These are the websites I used while building this project. Each one is listed under the notebook section where I used it, with the link exactly as it appears in the notebook.

## Dataset

| Page | Link |
|---|---|
| Skin Cancer MNIST: HAM10000 (Kaggle) | https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000/data |

## Lesion segmentation

| Page | Link |
|---|---|
| Grayscaling of images using OpenCV (GeeksforGeeks) | https://www.geeksforgeeks.org/python/python-grayscaling-of-images-using-opencv/ |
| Otsu's thresholding with OpenCV (LearnOpenCV) | https://learnopencv.com/otsu-thresholding-with-opencv/ |
| Image segmentation using morphological operations in Python (GeeksforGeeks) | https://www.geeksforgeeks.org/python/image-segmentation-using-morphological-operation/ |

## Shape features

| Page | Link |
|---|---|
| OpenCV structural analysis and shape descriptors | https://gregorkovalcik.github.io/opencv_contrib/d3/dc0/group__imgproc__shape.html |
| OpenCV contour features | https://opencv24-python-tutorials.readthedocs.io/en/latest/py_tutorials/py_imgpro ¹ |
| Working with contours (WPILib docs) | https://docs.wpilib.org/en/2023_a/docs/software/vision-processing/wpilibpi/workin ¹ |

¹ This link is cut off in the notebook. The same pages are at [OpenCV: Contour Features](https://docs.opencv.org/3.4/dd/d49/tutorial_py_contour_features.html) and [WPILib: Working with Contours](https://docs.wpilib.org/en/latest/docs/software/vision-processing/wpilibpi/working-with-contours.html).

## Color features

| Page | Link |
|---|---|
| OpenCV color conversions | https://vovkos.github.io/doxyrest-showcase/opencv/sphinx_rtd_theme/page_imgproc_color_conversions.html |
| OpenCV color spaces and conversion (Roboflow blog) | https://blog.roboflow.com/opencv-color-spaces/ |
| `meanStdDev` | https://opencv-laboratory.readthedocs.io/en/latest/nodes/core/meanStdDev.html |
| OpenCV operations on arrays | https://www.opencv.org.cn/opencvdoc/2.3.2/html/modules/core/doc/operations_on_arrays.html?highlight=addweighted |
| Mask operations on matrices | https://vovkos.github.io/doxyrest-showcase/opencv/sphinx_rtd_theme/page_tutorial_mat_mask_operations.html |

## Plotting the features

| Page | Link |
|---|---|
| Flat UI color palette | https://materialui.co/flatuicolors#google_vignette |
| `matplotlib.pyplot.subplots` | https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html |
| `matplotlib.axes.Axes.bar` | https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.bar.html |
| `matplotlib.axes.Axes.errorbar` | https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.errorbar.html |
| `matplotlib.axes.Axes.set_ylim` | https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.set_ylim.html |

## Texture features

| Page | Link |
|---|---|
| `skimage.feature` | https://scikit-image.org/docs/stable/api/skimage.feature.html |
| GLCM texture features (scikit-image example) | https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_glcm.html |
| Local binary pattern for texture classification (scikit-image example) | https://scikit-image.org/docs/stable/auto_examples/features_detection/plot_local_binary_pattern.html |

## Batch feature extraction

| Page | Link |
|---|---|
| `pandas.read_csv` | https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html |
| `os.path` | https://docs.python.org/3/library/os.path.html |
| tqdm | https://tqdm.github.io |

## Loading the features from Google Drive

| Page | Link |
|---|---|
| External data: local files, Drive, Sheets and Cloud Storage (Colab) | https://colab.research.google.com/notebooks/io.ipynb |

## Class balance

| Page | Link |
|---|---|
| `pandas.Series.value_counts` | https://pandas.pydata.org/docs/reference/api/pandas.Series.value_counts.html |
| `pandas.DataFrame.value_counts` | https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.DataFrame.value_counts.html |

## Train/test split and preprocessing

| Page | Link |
|---|---|
| `train_test_split` | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html |
| `StandardScaler` | https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html |
| `Pipeline` | https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html |

## Models

| Page | Link |
|---|---|
| What is gradient boosting? (IBM) | https://www.ibm.com/think/topics/gradient-boosting |
| `SVC` | https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html |
| `RandomForestClassifier` ² | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html |
| `GradientBoostingClassifier` ² | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html |

² Also linked again in the notebook's Random Forest and Gradient Boosting tuning sections.

## Hyperparameter tuning

| Page | Link |
|---|---|
| `GridSearchCV` | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html |

## Evaluation and plots

| Page | Link |
|---|---|
| `classification_report` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html |
| `ConfusionMatrixDisplay` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html |
| Choosing colormaps in Matplotlib | https://matplotlib.org/stable/users/explain/colors/colormaps.html |

## Feature importance and ROC curves

| Page | Link |
|---|---|
| Permutation feature importance (scikit-learn user guide) | https://scikit-learn.org/stable/modules/permutation_importance.html |
| `permutation_importance` | https://scikit-learn.org/stable/modules/generated/sklearn.inspection.permutation_importance.html |
| Multiclass receiver operating characteristic (ROC) (scikit-learn example) | https://scikit-learn.org/stable/auto_examples/model_selection/plot_roc.html |
| `roc_curve` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html |
| `roc_auc_score` | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html |
