
import re
import tempfile
import csv
import io
from pathlib import Path

import fitz
import numpy as np
import streamlit as st
from PIL import Image

from paddleocr import PaddleOCR
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


# ---------------- CONFIGURATION ----------------

MODEL_ID = "mlx-community/Qwen3.5-2B-4bit"

ADAPTER_PATH = "outputs/lora-ocr-100/0000900_weights.safetensors"

LABELS = [
    "advertisement", "budget", "email", "form",
    "invoice", "letter", "memo", "presentation",
    "questionnaire", "resume",
    "scientific_publication", "scientific_report"
]


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="AI Document Classification System",
    page_icon="📄",
    layout="wide"
)


# ---------------- LOAD MODELS ----------------

@st.cache_resource
def load_models():

    model, processor = load(
        MODEL_ID,
        adapter_path=ADAPTER_PATH
    )

    config = load_config(MODEL_ID)

    ocr = PaddleOCR(
        use_angle_cls=True,
        lang="en",
        show_log=False
    )

    return model, processor, config, ocr


# ---------------- DOCUMENT PROCESSING ----------------

def get_pages(uploaded_file):

    pages = []

    if uploaded_file.name.lower().endswith(".pdf"):

        document = fitz.open(
            stream=uploaded_file.getvalue(),
            filetype="pdf"
        )

        try:
            for page_number, page in enumerate(document):

                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    alpha=False
                )

                image = Image.frombytes(
                    "RGB",
                    [pixmap.width, pixmap.height],
                    pixmap.samples
                )

                pages.append((page_number + 1, image))

        finally:
            document.close()

    else:

        image = Image.open(uploaded_file).convert("RGB")
        pages.append((1, image))

    return pages


# ---------------- OCR EXTRACTION ----------------

def extract_text(image, ocr):

    result = ocr.ocr(np.array(image), cls=True)

    extracted_lines = []

    if result and result[0]:

        for item in result[0]:

            text = item[1][0]

            if text.strip():
                extracted_lines.append(text.strip())

    return "\n".join(extracted_lines)


# ---------------- CLASSIFICATION ----------------

def predict_document(image, extracted_text, model, processor, config):

    prompt = (
        "You are a document classification model. "
        "Classify the document into exactly ONE of these 12 categories:\n"
        + ", ".join(LABELS) + "\n\n"

        
"IMPORTANT CLASSIFICATION RULES:\n"
"1. A resume is a professional profile describing a person's "
"education, work experience, skills, qualifications, projects, "
"achievements or career history. It is usually organized into "
"sections such as Education, Experience, Skills and Projects.\n"

"2. A letter is a written message addressed to a specific person, "
"organization or recipient. It usually contains a greeting or "
"salutation, paragraphs communicating information or a request, "
"and a closing or signature. It may be formal or informal.\n"

"3. Do not classify a document as a resume merely because it "
"contains a person's name, address, contact details or signature. "
"These details can also appear in letters.\n"

"4. Classify based on the document's overall purpose and structure, "
"not just individual keywords.\n"

"5. A scientific_report contains scientific experiments, "
"research activities, hypotheses, materials, methodology, "
"procedures, observations, results or conclusions.\n"

"6. A form is primarily designed to collect information "
"through blank fields, checkboxes or responses.\n"

"7. Do not classify a scientific experiment report as a form "
"merely because it contains blank fields or instructions.\n"

"8. Consider both the document image and OCR text.\n"

"9. Return only the category name.\n\n"

    )

    formatted_prompt = apply_chat_template(
        processor,
        config,
        prompt,
        num_images=1
    )

    with tempfile.NamedTemporaryFile(
        suffix=".jpg",
        delete=False
    ) as temp_file:

        temp_path = Path(temp_file.name)
        image.save(temp_path, format="JPEG")

    try:

        response = generate(
            model,
            processor,
            formatted_prompt,
            [str(temp_path)],
            max_tokens=50,
            temperature=0.0
        )

        raw_output = (
            response.text
            if hasattr(response, "text")
            else str(response)
        )

    finally:
        temp_path.unlink(missing_ok=True)

    output = raw_output.strip().lower().replace("`", "")

    if output in LABELS:
        return output, raw_output

    matches = [
        label for label in LABELS
        if re.search(
            r"(?<![a-z0-9_])" + re.escape(label)
            + r"(?![a-z0-9_])",
            output
        )
    ]

    if len(matches) == 1:
        return matches[0], raw_output

    return "Unable to classify", raw_output


# =================================================
# USER INTERFACE
# =================================================

st.markdown(
    """
    <div style="text-align: center;">
        <h1>AI Document Classification System</h1>
        <p>
            Upload one or multiple documents. The system automatically
            extracts text using OCR and classifies each document
            using the trained Qwen3.5-2B model.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------- UPLOAD ----------------

st.subheader("Upload Documents")

uploaded_files = st.file_uploader(
    "Select documents",
    type=["pdf", "png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded_files:

    st.caption(f"{len(uploaded_files)} document(s) selected.")

    with st.expander("View selected files"):

        for file in uploaded_files:
            st.write("📄", file.name)


# ---------------- AUTOMATED PIPELINE ----------------

if st.button(
    "Classify All Documents",
    type="primary",
    use_container_width=True,
    disabled=not uploaded_files
):

    try:

        with st.spinner("Loading AI model and OCR engine..."):

            model, processor, config, ocr = load_models()

        all_pages = []
        errors = []

        with st.spinner("Preparing documents..."):

            for uploaded_file in uploaded_files:

                try:

                    pages = get_pages(uploaded_file)

                    for page_number, image in pages:

                        all_pages.append({
                            "filename": uploaded_file.name,
                            "page": page_number,
                            "image": image
                        })

                except Exception as error:

                    errors.append(
                        f"{uploaded_file.name}: {error}"
                    )

        if not all_pages:

            st.error("No valid documents could be processed.")

        else:

            st.divider()
            st.subheader("Processing Documents")

            progress = st.progress(0)
            status = st.empty()

            results = []

            for index, page_data in enumerate(all_pages):

                filename = page_data["filename"]
                page_number = page_data["page"]
                image = page_data["image"]

                status.write(
                    f"Processing {filename} — Page {page_number} "
                    f"({index + 1}/{len(all_pages)})"
                )

                # OCR extraction

                extracted_text = extract_text(image, ocr)

                # AI classification

                prediction, raw_output = predict_document(
                    image,
                    extracted_text,
                    model,
                    processor,
                    config
                )

                results.append({
                    "filename": filename,
                    "page": page_number,
                    "prediction": prediction,
                    "ocr_text": extracted_text,
                    "raw_output": raw_output,
                    "image": image
                })

                progress.progress(
                    (index + 1) / len(all_pages)
                )

            status.success("Document processing completed.")

            st.divider()
            st.subheader("Classification Results")

            successful = sum(
                r["prediction"] != "Unable to classify"
                for r in results
            )

            col1, col2 = st.columns(2)

            col1.metric("Pages Processed", len(results))
            col2.metric("Successfully Classified", successful)

            # ---------------- RESULTS ----------------

            for index, result in enumerate(results):

                with st.container(border=True):

                    st.markdown(
                        f"**{result['filename']} — Page {result['page']}**"
                    )

                    image_col, result_col = st.columns([1, 1])

                    with image_col:

                        st.image(
                            result["image"],
                            use_container_width=True
                        )

                    with result_col:

                        st.caption("PREDICTED CATEGORY")

                        if result["prediction"] != "Unable to classify":

                            st.success(
                                result["prediction"].replace("_", " ").title()
                            )

                        else:

                            st.warning("Unable to classify")

                        with st.expander("View extracted OCR text"):

                            st.text(result["ocr_text"] or "No readable text detected.")

                        with st.expander("View raw model response"):

                            st.code(result["raw_output"])

            # ---------------- DOWNLOAD REPORT ----------------

            st.divider()
            st.subheader("Download Results")

            buffer = io.StringIO()

            writer = csv.DictWriter(
                buffer,
                fieldnames=[
                    "filename",
                    "page",
                    "predicted_category",
                    "ocr_text",
                    "raw_model_output"
                ]
            )

            writer.writeheader()

            for result in results:

                writer.writerow({
                    "filename": result["filename"],
                    "page": result["page"],
                    "predicted_category": result["prediction"],
                    "ocr_text": result["ocr_text"],
                    "raw_model_output": result["raw_output"]
                })

            st.download_button(
                "Download Classification Report (CSV)",
                data=buffer.getvalue(),
                file_name="classification_results.csv",
                mime="text/csv"
            )

        if errors:

            st.warning("Some documents could not be processed.")

            for error in errors:
                st.error(error)

    except Exception as error:

        st.error(f"Processing failed: {error}")
        st.exception(error)


st.divider()

st.caption(
    "AI Document Classification System | "
    "Qwen3.5-2B + PaddleOCR"
)
