# Heart Disease Classification using TensorFlow Ensemble

**Author:** Sai Aryan (USN: 24BTRAO023)
**Repository:** https://github.com/Aryan-17159/heart-disease-ensemble-tensorflow

## Aim
To build a classification model on the Heart Disease UCI dataset using an
ensemble of neural network models created with TensorFlow and Keras, and to
combine their predictions to improve the accuracy of predicting the presence
of heart disease in a patient.

## Dataset
- **Source file:** `heart.csv`
- **Records:** 303 patients
- **Features (13):** age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal
- **Target:** `target` (1 = heart disease present, 0 = absent)

## Files
| File | Description |
|---|---|
| `heart.csv` | Raw dataset |
| `ensemble_classification.py` | Full pipeline: EDA, preprocessing, 3-model ensemble, evaluation |
| `Ex4_24BTRAO023_SaiAryan.ipynb` | Same pipeline as an executed Jupyter notebook |
| `output_*.png` | Generated plots (target distribution, correlation heatmap, per-model training accuracy, accuracy comparison, confusion matrix, ROC curve) |
| `output_evaluation_results.txt` | Saved accuracy/precision/recall/F1/AUC + classification report |

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn tensorflow
python ensemble_classification.py
```

## Model
Three independent feed-forward neural networks (Keras `Sequential`), each
with different hidden-layer sizes and random seeds:
- Model 1: Dense(16) -> Dense(8) -> Dense(1, sigmoid), seed=1
- Model 2: Dense(32) -> Dense(16) -> Dense(1, sigmoid), seed=2
- Model 3: Dense(8) -> Dense(8) -> Dense(1, sigmoid), seed=3

Each is trained independently (Adam optimizer, binary cross-entropy loss),
then their predicted probabilities are averaged (an **averaging ensemble**)
and thresholded at 0.5 for the final class label.

## Results
| Model | Accuracy |
|---|---|
| Model 1 | 80.33% |
| Model 2 | 75.41% |
| Model 3 | 81.97% |
| **Ensemble (Average)** | **81.97%** |

Ensemble metrics: Precision 77.50%, Recall 93.94%, F1-score 84.93%, ROC-AUC 0.8755.

## Conclusion
The averaging ensemble matched the strongest individual model (81.97%
accuracy) while being more robust to any single model's random
initialization. The high recall (93.9%) is especially valuable in a medical
screening context, where missing an actual disease case is costlier than a
false alarm. This demonstrates that combining multiple neural networks
through averaging produces more stable, reliable predictions than depending
on a single model.
