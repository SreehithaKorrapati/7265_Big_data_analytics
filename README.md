# Extreme Weather Event Prediction and Severity Classification

Course project for CS 7265 (Big Data Analytics), Kennesaw State University.

This project classifies the severity of U.S. storm events as **Low, Medium or High** using the NOAA Storm Events Database. It compares two approaches under the same preprocessing: **XGBoost** on tabular event records and a **Bi-LSTM** on time-ordered sequences of storms.

**Result:** XGBoost reached 93.3% accuracy and 0.989 ROC-AUC on the held-out test set. The Bi-LSTM reached 87.2% accuracy and 0.966 ROC-AUC, and took about 11 times longer to train.

## Files

| File | What it is |
|---|---|
| `CS7265_Project_Code.ipynb` | Data pipeline, feature engineering, both models and the evaluation |
| `CS7265_Final_Report.pdf` | Full report with related work, methodology and results |

## Data

The NOAA Storm Events Database from the National Centers for Environmental Information (NCEI), a public record of U.S. weather events since 1950. Each record has the event type, begin and end time, location (state, county, latitude, longitude), injuries, deaths, property and crop damage, and storm-specific details such as magnitude and tornado F-scale.

The pipeline finds the raw annual CSV files, loads only the needed columns to save memory, and joins them into one national table of hundreds of thousands of events.

## Method

**Preprocessing**
- Keep the most frequent event types, to reduce class imbalance from the 50+ types in the raw data.
- Parse timestamps with a primary NOAA date format and several fallback parsers, then sort events by state, county and begin time.
- Convert damage strings such as `10K`, `2.5M` and `1B` to dollar amounts. Records that can't be parsed get zero damage.
- Cast numeric columns, fill missing values with zero or the column median, and label missing categories `Unknown`.

**Features:** time (month, day, hour, day of week, weekend flag, duration in minutes), geography (state, county, begin and end coordinates, movement distance), storm type (event type, magnitude, tornado F-scale, width, length), damage and casualty counts, and magnitude type, time zone and zone type.

**Severity target.** Raw damage and casualty counts are heavily skewed, so the target is built in four steps:
1. Add direct and indirect injuries, and direct and indirect deaths.
2. Log-transform property and crop damage with `log(damage + 1)`.
3. Min-max scale each component to [0, 1].
4. Combine them: `severity = 0.4 × deaths + 0.3 × injuries + 0.2 × property + 0.1 × crop`.

The scores are then split by rank into three classes with about one third of the events each.

**XGBoost.** One-hot encoding for categorical variables and no scaling for numbers. The class-imbalance setting and a randomized search over 50 configurations with 3-fold cross-validation select the model. It is then retrained on the training and validation data together. SHAP values explain the predictions.

**Bi-LSTM.** Events are grouped by state and county, sorted in time, and cut into overlapping sliding windows. The model predicts the severity of the event right after each window. It uses one or two bidirectional LSTM layers, dropout and a softmax output. Training uses Adam, class-weighted cross-entropy loss, and early stopping with patience 5. Features are standardized.

**Evaluation.** A stratified 70% train, 15% validation and 15% test split. The test set is used only once, at the end. Metrics are accuracy, macro and weighted F1, one-vs-rest ROC-AUC, confusion matrices and training time. A random majority-class baseline (about 0.34 accuracy) is the lower bound.

## Results

| Model | Accuracy | Macro F1 | Weighted F1 | ROC-AUC | Training time |
|---|---|---|---|---|---|
| XGBoost | 0.9334 | 0.9326 | 0.9326 | 0.9890 | 63.1 s |
| Bi-LSTM | 0.8721 | 0.8691 | 0.8688 | 0.9659 | 710.5 s |

Per-class F1: XGBoost 0.957 (Low), 0.917 (Medium), 0.923 (High). Bi-LSTM 0.906, 0.850 and 0.849.

**SHAP.** The most influential features for XGBoost are state FIPS code, event type, county zone and magnitude. Coordinates and storm duration also rank high. Geography and storm type matter more than the order of events in time.

**Why XGBoost won.** Most of the severity signal sits in event-level features, so the sequence context added little. The Bi-LSTM mostly confused Medium and High events, probably because averaging over a window dilutes the one high-impact event being predicted.

## Limitations and next steps

- The severity target is built from the injury, death and damage columns, and those same columns also appear among the engineered features. Test accuracy should be read with this in mind. A feature-group ablation without the damage and casualty features is the most useful next experiment.
- Rank-based bins treat a storm with one injury the same as one with ten injuries if both fall in the same bin. Regression, or more bins, would keep more of the signal.
- The Bi-LSTM groups events by county, which may be too coarse. Finer grouping, longer windows or transformer models such as the Temporal Fusion Transformer are worth testing.
- Other ideas from the report: more years of data, joint prediction of event type and severity, and a check of real-time deployment.

## How to run

1. Download the NOAA Storm Events CSV files from the [NCEI Storm Events Database](https://www.ncei.noaa.gov/stormevents/) and put them in one folder. The notebook searches the folder for the raw files.
2. Install the libraries: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `tensorflow`, `shap`, `matplotlib`, `seaborn`.
3. Open `CS7265_Project_Code.ipynb`, set the data folder at the top, and run the cells in order.

Everything ran on a CPU in Python with no GPU.

## Author

Sreehitha Korrapati, M.S. Computer Science, Kennesaw State University.
