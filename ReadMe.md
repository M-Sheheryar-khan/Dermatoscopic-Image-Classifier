# Skin Lesion Classification

A deep learning model that classifies dermatoscopic skin lesion images into 7 diagnostic categories, built with a strong emphasis on rigorous evaluation, class imbalance handling, and model explainability — not just raw accuracy.

**⚠️ Research and educational prototype only. Not validated for clinical or diagnostic use.**

## Live Demo
[Link to live demo, if available — otherwise: "Live demo available on request; run locally via app.py"]

## Project Overview
This project fine-tunes a pretrained EfficientNet-B0 model on the HAM10000 dataset (10,015 real dermatoscopic images) to classify skin lesions into 7 categories. Because a missed melanoma diagnosis carries far more real-world risk than a false alarm on a benign lesion, this project prioritizes **melanoma recall** as the key metric, not just overall accuracy — and is transparent about where the model still falls short.

| Metric | Result |
|---|---|
| Overall Test Accuracy | 85% |
| Melanoma Recall | 65% |
| Macro-average F1-score | 0.75 |

## Key Findings
- Fine-tuned EfficientNet-B0 significantly outperforms a naive majority-class baseline, correctly classifying lesions across all 7 categories despite severe class imbalance (majority class at 67%, rarest class at 1.1%)
- The model's single largest error pattern is misclassifying melanoma as a benign mole (34 of 167 cases, 20%) — the highest-risk error type in this task, and one that mirrors a known real-world diagnostic challenge in dermatology
- Grad-CAM explainability analysis confirmed the model correctly focuses on the lesion itself when making predictions, even when those predictions are wrong — including one case with 99.5% confidence on an incorrect prediction, demonstrating that model confidence should never be treated as a proxy for correctness
- A weighted-loss approach to class imbalance outperformed an oversampling approach (85% vs. 73% accuracy); this negative result is documented transparently as part of the evaluation process

## Tech Stack
- **Python**, **Pandas**, **NumPy** — data handling
- **PyTorch**, **timm** — model architecture and fine-tuning (EfficientNet-B0)
- **scikit-learn** — evaluation metrics (classification report, confusion matrix)
- **pytorch-grad-cam** — model explainability
- **Gradio** — interactive web deployment
- **Matplotlib**, **Seaborn** — visualization

## Repository Contents
- `app.py` — deployed Gradio application
- `requirements.txt` — dependencies
- `skin_lesion_classification.ipynb` — full pipeline: EDA, data splitting, training, evaluation, Grad-CAM
- `Skin_Lesion_Classification_Report.docx` / `.pdf` — full written report with methodology, findings, and limitations

## Model
The fine-tuned model is publicly available on Hugging Face:
[J1nz05/skin-lesion-classifier-efficientnet](https://huggingface.co/J1nz05/skin-lesion-classifier-efficientnet)

## Dataset
[HAM10000 ("Human Against Machine with 10000 training images")](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) — licensed for non-commercial use.

## Limitations
This model is not validated for clinical use and should never replace professional medical evaluation. Melanoma recall (65%) remains the model's most significant limitation despite deliberate mitigation efforts. Full discussion of limitations and responsible use is available in the project report.

## Author
Muhammad Sheheryar Khan — [LinkedIn](your-linkedin-url) | [GitHub](https://github.com/M-Sheheryar-khan)