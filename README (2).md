# Arabic AI Text Detector

**Detecting AI-generated Arabic news text using Natural Language Processing and Traditional Machine Learning**

An academic NLP project that classifies Arabic text into two categories: human-written or AI-generated. The system compares four classical machine learning algorithms, selects the strongest model on a validation set, and deploys the trained model through an interactive Streamlit interface.

The final selected model, **Linear SVM**, achieved **96.16% accuracy** and **96.16% macro F1-score** on an independent, held-out test set of 1,199 texts from the sampled Arabic news dataset.

> **Scope:** The system is designed primarily for Modern Standard Arabic (MSA) news texts. Its prediction is an estimate of likely authorship, not conclusive proof that a person used AI.

## 1. Project Objectives

- Build a binary Arabic text classifier without deep learning or pretrained language models.
- Explore Arabic text normalization, tokenization, TF-IDF, and writing-style features.
- Compare four traditional machine learning algorithms under the same experimental conditions.
- Prevent document-level data leakage during dataset splitting.
- Improve coverage of different text lengths through training-only data augmentation.
- Provide an offline, user-friendly interface for classifying new Arabic text.

## 2. Dataset

The project uses the [Arabic LLM and Human Dataset (ALHD)](https://zenodo.org/records/22829905), a multi-generator benchmark specifically designed for Arabic human-versus-AI text detection. The full benchmark contains over 400,000 texts spanning news, social media, and reviews. For this project, the news sources ANAD and SANAD were selected to focus on formal Arabic.

The final experiment uses a balanced, multi-generator sample of 12,000 texts extracted from the full ALHD dataset.

| Source of text | Number of samples | Label |
|---|---:|---|
| Human-written | 6,000 | 0 |
| GPT-3.5-Turbo | 2,000 | 1 |
| Gemini 2.5 Flash | 2,000 | 1 |
| Command-R | 2,000 | 1 |
| **Total** | **12,000** | **50% human / 50% AI** |

The two news sources contribute 6,000 texts each. Human and AI examples are balanced within each source, with related originals and generated counterparts identified using the dataset's document metadata.

### Dataset columns

| Column | Purpose |
|---|---|
| `text` | Arabic text to classify |
| `label` | 0 = human-written, 1 = AI-generated |
| `generator` | Human or the generating language model |
| `source` | Original source collection (ANAD or SANAD) |
| `document_id` | Identifier used to group related documents |
| `category`, `subcategory` | Descriptive metadata |
| `token_count` | Text-length metadata |

Only the text is passed to the classifier. Source names, generator names, document IDs, and labels are not used as predictive features.

## 3. System Architecture

```mermaid
flowchart TD
    A[ALHD Arabic News Sample] --> B[Data Loading and EDA]
    B --> C[Data Cleaning and Grouping]
    C --> D[Group-aware Data Splitting]
    D --> E[Training Set]
    D --> F[Validation Set]
    D --> T[Test Set]
    E --> G[Training-only Data Augmentation]
    G --> H[Fit NLP Feature Extractor]
    H --> I[Train Four Classifiers]
    F --> J[Transform Validation Texts]
    H --> J
    J --> L[Select Best Model on Validation]
    I --> L
    L --> K[Evaluate on Held-out Test Set]
    T --> K
    K --> M[Save Selected Fitted Pipeline]
    M --> N[Streamlit Application]
```

The held-out test set is used for final evaluation, not model selection.

## 4. Methodology

### 4.1 Data Loading, EDA and Cleaning

Pandas is used to load and inspect the dataset. Exploratory data analysis examines class balance, source and generator distribution, missing values, duplicated records, and text lengths.

Data cleaning includes:

- Removing missing or empty texts and invalid labels.
- Restricting the experiment to the selected news sources.
- Removing documents with fewer than 15 Arabic words.
- Detecting normalized duplicate texts and conflicting labels.
- Grouping related documents using source and document identifiers.

After cleaning, **11,991 unique usable texts** remain.

### 4.2 Arabic NLP Preprocessing

A reusable preprocessing module prepares Arabic text during training and inference:

- Unicode normalization and standardized whitespace.
- Normalization of selected Arabic letter variants.
- Removal of diacritics and tatweel for normalized text features.
- Arabic tokenization and normalized duplicate detection.

Stop words and stemming are intentionally not applied because frequent words and morphological patterns may carry useful authorship-style signals. Raw text is retained for stylistic analysis, including punctuation and diacritics.

### 4.3 Group-aware Data Splitting

The cleaned dataset is split using `StratifiedGroupKFold`, with related documents assigned to the same partition. This reduces leakage between human-written articles and their generated counterparts.

| Partition | Human | AI | Total |
|---|---:|---:|---:|
| Original training set | 4,793 | 4,800 | 9,593 |
| Validation set | 599 | 600 | 1,199 |
| Test set | 599 | 600 | 1,199 |
| **Total** | **5,991** | **6,000** | **11,991** |

The approximate split is 80% training, 10% validation, and 10% test. Group and normalized-text overlap checks passed in the recorded run.

### 4.4 Data Augmentation

The original articles tend to be long, whereas users may submit shorter passages. To address this difference, the final experiment adds shorter excerpts to the training set.

- Select 1,500 human-written and 1,500 AI-generated training documents.
- Randomly extract a contiguous passage of 35–120 whitespace-separated words from each selected document.
- Preserve the original labels and filter exact normalized duplicates.
- Add the 3,000 excerpts to the existing training set.

**Final training size: 12,593 texts** (6,293 human and 6,300 AI).

Validation and test documents remain unchanged. Augmentation increases the number of training samples, not the number of independent source documents.

### 4.5 Feature Extraction

The project combines lexical, character-level, and stylistic information in a sparse feature matrix:

| Feature type | Details | Dimensions |
|---|---|---:|
| Word TF-IDF | Unigrams and bigrams | 15,000 |
| Character TF-IDF | Character n-grams of length 3–5 | 15,000 |
| Stylometric features | Eight writing-style indicators | 8 |
| **Total** | Shared input representation for all four models | **30,008** |

TF-IDF is fitted exclusively on the final training set and reused to transform validation, test, and user inputs. The stylometric indicators include vocabulary diversity, average word length, letter ratio, punctuation ratio, digit ratio, whitespace ratio, diacritic ratio, and logarithmically scaled text length.

Sparse matrices and bounded vocabularies reduce memory use, allowing the experiment to run locally on a Windows laptop without a GPU, Spark, or a distributed computing platform.

## 5. Machine Learning Models

Four supervised classifiers are trained with the same feature representation and data partitions.

| Model | Approach | Main configuration |
|---|---|---|
| Logistic Regression | Linear probabilistic classifier | C = 1.0, liblinear, 1,000 iterations |
| Multinomial Naive Bayes | Probabilistic classifier for nonnegative text features | Alpha = 0.5 |
| Linear SVM | Maximum-margin linear classifier | C = 1.0, 4,000 iterations |
| Random Forest | Ensemble of decision trees | 80 trees, maximum depth 18 |

Validation macro F1-score determines the winning model. Test accuracy, macro precision, macro recall, macro F1-score, and confusion matrices are then used to report performance.

## 6. Experimental Results

The values below are from the final executed training notebook, after data augmentation.

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| **Linear SVM** | **96.16%** | **96.24%** | **96.17%** | **96.16%** |
| Logistic Regression | 95.58% | 95.70% | 95.58% | 95.58% |
| Random Forest | 90.33% | 90.34% | 90.33% | 90.32% |
| Multinomial Naive Bayes | 85.15% | 85.36% | 85.16% | 85.13% |

### Best Model: Linear SVM

Linear SVM achieved the highest validation macro F1-score of **95.33%**, followed by a test accuracy of **96.16%**. It is particularly suitable for the high-dimensional, sparse text representation used in this project.

The final fitted feature extractor and classifier are packaged together in `models/model.joblib`. The notebook verifies that reloading the saved pipeline produces the same predictions as the in-memory model.

The reported figures are internal held-out results, not universal detection accuracy. They should not be interpreted as the probability that any individual prediction is correct.

## 7. User Interface and Deployment

The Streamlit web interface allows users to paste Arabic text and receive one of two predictions:

- **Human Written** — likely human-written text.
- **AI Generated** — likely AI-generated text.

The application requires at least 15 Arabic words. It loads the saved pipeline, preprocesses the input, extracts the same features used during training, and predicts the class. No retraining, dataset download, or external AI service is required for inference.

The current model can run locally after installing the required packages.

## 8. Project Structure

```text
Arabic-AI-Text-Detector/
├── README.md
├── training.ipynb
├── preprocessing.py
├── predict.py
├── app.py
├── requirements.txt
├── requirements_inference.txt
└── models/
    └── model.joblib
```

| File | Responsibility |
|---|---|
| `training.ipynb` | Complete data analysis, training, evaluation, and model saving pipeline |
| `preprocessing.py` | Reusable Arabic NLP and feature extraction functions |
| `predict.py` | Loads the saved model and classifies new text |
| `app.py` | Streamlit user interface |
| `requirements.txt` | Dependencies for training |
| `requirements_inference.txt` | Dependencies for inference |
| `models/model.joblib` | Final trained pipeline |

The dataset and generated evaluation reports can be kept locally instead of being uploaded to GitHub.

## 9. How to Run the Project

### Run the trained application (no retraining required)

1. Download or clone the repository and open its root folder in VS Code.
2. Make sure the trained artifact is available at `models/model.joblib`.
3. Install the inference dependencies:

```bash
python -m pip install "scikit-learn==1.6.1" numpy scipy joblib streamlit
```

4. Start the application:

```bash
python -m streamlit run app.py
```

5. Open the local URL displayed in the terminal, enter Arabic text, and click the analysis button.

**Compatibility note:** The recorded final training run used scikit-learn **1.6.1**. If installing from the requirements files, ensure their scikit-learn pin matches that version. The model loader deliberately rejects a different scikit-learn version to reduce serialization incompatibility. Only load trusted Joblib files.

### Retrain the models (optional)

To reproduce the recorded experiment, use the same balanced multi-generator sample:

```text
data/ALHD_multigenerator_sample.csv
```

The sample was built from the full ALHD dataset by selecting related human/AI news examples from ANAD and SANAD, balanced across the three generators. A newly sampled dataset may produce different results.

Install the training dependencies, ensuring the scikit-learn version matches the recorded run, open `training.ipynb` with a Python kernel, and execute the cells in order. The model and evaluation reports are regenerated locally.

## 10. Technologies

- **Python** — implementation and experimentation
- **Pandas & NumPy** — dataset analysis and numerical processing
- **Scikit-learn & SciPy** — NLP features, sparse matrices, model training, and evaluation
- **Matplotlib & Seaborn** — data visualizations and evaluation charts
- **Joblib** — persistence of the trained pipeline
- **Streamlit** — interactive user interface
- **Jupyter Notebook / VS Code** — development environment

No pretrained classification model, deep learning framework, or external LLM inference API is used.

## 11. Limitations and Future Work

The final model was trained and evaluated primarily on formal Arabic news. Performance may change for informal Arabic, literary writing, academic abstracts, very short texts, edited AI-generated text, or outputs from unseen language models. Informal external trials of an earlier version revealed misclassifications; the final model's independent external generalization has not been established. The optional academic-corpus evaluation was not executed in the recorded final notebook.

Potential future improvements include:

- Expanding the training corpus with additional Arabic genres and generator families.
- Testing on independent, length-matched human and AI text collections.
- Measuring performance across text lengths and unseen generators.
- Evaluating uncertainty and introducing an abstention option when evidence is insufficient.

This project is intended for academic demonstration and research. Classification results should not be used alone to accuse an author of using AI or make consequential decisions.

## 12. References

- [Arabic LLM and Human Dataset (ALHD) — Dataset](https://zenodo.org/records/22829905)
- [ALHD: A Large-Scale and Multigenre Benchmark Dataset for Arabic LLM-Generated Text Detection — Research paper](https://arxiv.org/abs/2510.03502)
- [Scikit-learn documentation](https://scikit-learn.org/)
- [Streamlit documentation](https://docs.streamlit.io/)

---

**Academic NLP Project | Traditional Machine Learning | Arabic Text Classification**
