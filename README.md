# OCR-Based Document Classification Using Qwen3.5-2B

An automated document classification system that combines **PaddleOCR** and **Qwen3.5-2B with LoRA fine-tuning** to classify documents into 12 categories. The application extracts text from uploaded documents, analyses the document image and OCR text, and predicts the appropriate document category.

## Project Overview

Document classification is the process of automatically identifying and organizing documents based on their content and purpose.

This project uses PaddleOCR to extract text from documents and a fine-tuned Qwen3.5-2B vision-language model to classify them. The system considers both the document image and extracted OCR text to make its prediction.

The application provides an interactive Streamlit interface for document upload, classification, report generation and classification history.

## Key Features

- **OCR-Based Text Extraction:** Uses PaddleOCR to extract text from document images.
- **AI-Based Classification:** Uses a fine-tuned Qwen3.5-2B model with LoRA.
- **12 Document Categories:** Supports classification into 12 predefined document classes.
- **Image and PDF Support:** Accepts document images and PDF files.
- **Automated Processing:** Processes uploaded documents through OCR and classification.
- **CSV Report Generation:** Generates downloadable classification reports.
- **Classification History:** Stores classification records using SQLite.
- **Interactive Interface:** Provides a Streamlit-based user interface.

## Document Categories

The system classifies documents into the following 12 categories:

1. Advertisement
2. Budget
3. Email
4. Form
5. Invoice
6. Letter
7. Memo
8. Presentation
9. Questionnaire
10. Resume
11. Scientific Publication
12. Scientific Report

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Vision-Language Model | Qwen3.5-2B |
| Fine-Tuning | LoRA |
| OCR Engine | PaddleOCR |
| Deep Learning Framework | MLX / MLX-VLM |
| Application Interface | Streamlit |
| Database | SQLite |
| Data Processing | NumPy |
| Evaluation | Scikit-learn |
| PDF Processing | PyMuPDF |
| Image Processing | Pillow |

## Dataset

The project uses a subset of the RVL-CDIP document dataset, containing 12 selected document categories.

The dataset used for the OCR-based experiment contains **1,200 document samples**.

| Dataset Split | Number of Samples |
|---|---:|
| Training | 960 |
| Validation | 120 |
| Testing | 120 |
| **Total** | **1,200** |

The dataset is divided into 12 document categories.

OCR text is extracted from the document images and used alongside the document images during the classification workflow.

*Note: The complete dataset is not included in this GitHub repository.*

## Model and Fine-Tuning

The project uses Qwen3.5-2B, a vision-language model, adapted for document classification using Low-Rank Adaptation (LoRA).

The fine-tuning process adapts the model to recognize the visual and textual characteristics of the selected document categories.

During inference, PaddleOCR extracts text from the uploaded document. The classification prompt instructs the model to consider both the document image and extracted OCR text before returning the predicted category.

## Model Evaluation

The OCR-based Qwen3.5-2B model achieved the following results in the recorded evaluation:

| Evaluation Metric | Result |
|---|---:|
| Validation Accuracy | 82.50% |
| Test Accuracy | 85.00% |
| Correct Test Predictions | 102 / 120 |
| Macro F1-Score | 0.8584 |

These results represent the recorded evaluation before the latest classification-prompt improvements in `app/main.py`. The updated prompt has not yet been separately evaluated.

## Project Structure

```text
document-classifier-qwen35-2b-ocr/
│
├── app/
│   └── main.py
│
├── scripts/
│   └── check_training_data.py
│
├── outputs/
│   └── lora-ocr-100/
│       └── 0000900_weights.safetensors
│
├── requirements.txt
├── README.md
└── .gitignore
```

*The repository may contain additional configuration and supporting files. Dataset files, virtual environments and evaluation outputs are not included.*

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Anushreebritto/document-classifier-qwen35-2b-ocr.git
cd document-classifier-qwen35-2b-ocr
```

### 2. Create a Virtual Environment

Python 3.12 is used for the project environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install Dependencies

PaddleOCR 2.7.3 and MLX-VLM 0.7.10 declare conflicting OpenCV requirements. Therefore, install the packages in stages to preserve the tested versions.

First, install NumPy and PaddlePaddle:

```bash
python -m pip install numpy==1.26.4 paddlepaddle==3.3.1
```

Install PaddleOCR and OpenCV:

```bash
python -m pip install paddleocr==2.7.3 opencv-python==4.6.0.66
```

Install MLX-VLM:

```bash
python -m pip install mlx-vlm==0.7.10 --no-deps
```

Install the remaining MLX-VLM dependencies while preserving NumPy and OpenCV:

```bash
python -m pip install -c <(printf "numpy==1.26.4\nopencv-python==4.6.0.66\n") "cryptography>=43.0.0" "datasets>=4.0.0" "fastapi>=0.95.1" "llguidance>=1.7.0" "miniaudio>=1.59" "mlx>=0.32.4" "mlx-audio>=0.5.2" "sentencepiece>=0.2.0" "transformers>=5.14.0"
```

Install the remaining application dependencies:

```bash
python -m pip install streamlit==1.68.0 scikit-learn==1.10.0 PyMuPDF==2.2 Pillow==13.0.0
```

### 4. Run the Application

```bash
streamlit run app/main.py
```

Open the local URL displayed in the terminal to access the application.

## Compatibility

This project uses MLX-VLM for Apple Silicon inference and PaddleOCR for text extraction.

PaddleOCR 2.7.3 and MLX-VLM 0.7.10 declare conflicting OpenCV requirements. The staged installation instructions retain OpenCV 4.6.0.66, which was tested with the application.

**This project is intended for Apple Silicon macOS systems.**

## Future Scope

- Expand the number of supported document categories.
- Improve classification performance through further evaluation.
- Explore additional document understanding capabilities.
- Extend the application for larger document collections.

## Author

Developed as an AI/ML engineering project focused on automated document understanding and classification using OCR and vision-language models.
