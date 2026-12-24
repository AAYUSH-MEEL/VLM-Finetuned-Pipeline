# IngrediVision
### Domain-Adapted Text Detection and Ingredient Extraction from Food and Pharmaceutical Packaging

A multimodal OCR and Vision-Language Model pipeline that extracts ingredient declarations from real-world product packaging images using classical image preprocessing, PaddleOCR, and a QLoRA fine-tuned InternVL3.5-1B model.

---

## Table of Contents

1. What This Pipeline Does
2. Why This Problem is Challenging
3. Complete Pipeline Flowchart
4. Stage 1 – Image Acquisition
5. Stage 2 – Classical Image Preprocessing
6. Stage 3 – PaddleOCR Text Detection and Recognition
7. Stage 4 – Fine-Tuned InternVL3.5-1B
8. Stage 5 – Multimodal Ingredient Extraction
9. Stage 6 – Output and JSON Export
10. How All Stages Connect
11. Model Architecture and Configuration
12. Cell-by-Cell Notebook Explanation
13. Setup Instructions
14. Project Structure and Dataset
15. References

---

## 1. What This Pipeline Does

Product packaging contains ingredient declarations printed in small fonts, often on curved surfaces with uneven illumination, blur, low contrast, and complex backgrounds.

IngrediVision is designed to convert these packaging images into clean ingredient text using a combination of classical computer vision, OCR, and multimodal language understanding.

### Pipeline Overview

1. Upload one or multiple product packaging images.
2. Apply classical image preprocessing to improve visual quality.
3. Detect text regions and recognize text using PaddleOCR.
4. Load the QLoRA fine-tuned InternVL3.5-1B model.
5. Provide the preprocessed image and OCR-generated text to the VLM.
6. Generate the corrected ingredient declaration.
7. Export the extracted ingredients into a consolidated JSON file.

The central idea is to combine the spatial text-recognition capabilities of OCR with the contextual and visual understanding of a Vision-Language Model.

---

## 2. Why This Problem is Challenging

Ingredient extraction from real-world packaging photographs is more complicated than conventional document OCR.

### Problem 1 – Sensor Noise

Camera sensors introduce unwanted noise that can interfere with character boundaries and make small text difficult to recognize.

### Problem 2 – Uneven Illumination

Reflections, shadows, and varying lighting conditions produce inconsistent brightness across the packaging surface.

### Problem 3 – Blur and Low Contrast

Small ingredient declarations may contain blurred characters and weak foreground-background contrast.

### Problem 4 – Curved Packaging Surfaces

Labels wrapped around bottles and containers introduce geometric distortion. Text near the edges may appear compressed or curved.

### Problem 5 – Complex Packaging Layouts

Ingredient declarations may appear alongside nutritional information, product descriptions, marketing content, and manufacturer details.

### Problem 6 – OCR Recognition Errors

OCR systems may produce:
- Character substitutions.
- Incorrect word spacing.
- Missing words.
- Incorrect punctuation.
- Confusion between visually similar characters.

IngrediVision addresses these challenges through image enhancement, OCR-based text extraction, and context-aware multimodal correction.

---

## 3. Complete Pipeline Flowchart

```text
          INPUT PACKAGING IMAGES
                    |
                    v
           IMAGE ACQUISITION
                    |
                    v
          CLASSICAL PREPROCESSING
                    |
          +---------+---------+
          |         |         |
          v         v         v
       Bilateral   CLAHE   Unsharp
       Denoising           Masking
          |         |         |
          +---------+---------+
                    |
                    v
             PREPROCESSED IMAGE
                    |
                    v
                PADDLEOCR
                    |
          +---------+---------+
          |                   |
          v                   v
     TEXT DETECTION      TEXT RECOGNITION
          |                   |
          +---------+---------+
                    |
                    v
              OCR TEXT OUTPUT
                    |
                    v
        FINE-TUNED INTERNVL3.5-1B
                    |
          +---------+---------+
          |                   |
          v                   v
      IMAGE INPUT         OCR TEXT
       (PRIMARY)         (SECONDARY)
          |                   |
          +---------+---------+
                    |
                    v
          MULTIMODAL REASONING
                    |
                    v
          INGREDIENT EXTRACTION
                    |
                    v
             JSON GENERATION
                    |
                    v
             FINAL OUTPUT
```

---

## 4. Stage 1 – Image Acquisition

The pipeline begins with manual image uploading through the Google Colab file-upload interface.

The implementation uses:

- Google Colab file upload.
- OpenCV image loading.
- NumPy image arrays.

Multiple product images can be uploaded in a single operation.

Each image is stored in the `image_data` dictionary using its filename as the key.

The uploaded images are subsequently passed to the preprocessing stage.

---

## 5. Stage 2 – Classical Image Preprocessing

Classical image preprocessing improves the visual quality of packaging photographs before OCR processing.

IngrediVision applies three operations sequentially using OpenCV.

### Step A – Bilateral Filtering

**Problem addressed:** Image noise while preserving text boundaries.

Bilateral filtering is an edge-preserving denoising technique.

Unlike conventional Gaussian smoothing, it considers both:

- Spatial distance between pixels.
- Intensity difference between pixels.

Pixels with similar intensities contribute more strongly to the filtering operation.

This reduces noise while preserving important boundaries around printed characters.

**Implementation parameters:**

| Parameter | Value |
|---|---:|
| Diameter | 9 |
| Sigma Color | 75 |
| Sigma Space | 75 |

```python
denoised = cv2.bilateralFilter(
    image,
    d=9,
    sigmaColor=75,
    sigmaSpace=75
)
```

### Step B – CLAHE (Contrast Limited Adaptive Histogram Equalization)

**Problem addressed:** Uneven illumination and low local contrast.

CLAHE improves local image contrast by dividing an image into smaller regions and applying adaptive histogram equalization.

The implementation first converts the image from BGR to LAB colour space.

The L channel represents lightness, while the A and B channels represent colour information.

CLAHE is applied only to the L channel, preserving the original colour information.

**Implementation parameters:**

| Parameter | Value |
|---|---:|
| Clip Limit | 3.5 |
| Tile Grid Size | 8 × 8 |
| Colour Space | LAB |

```python
clahe = cv2.createCLAHE(
    clipLimit=3.5,
    tileGridSize=(8, 8)
)

enhanced_l = clahe.apply(l)
```

### Step C – Unsharp Masking

**Problem addressed:** Blurred text and weak character edges.

Unsharp masking improves image sharpness by subtracting a blurred version of the image from the enhanced original.

The implementation uses:

\[
I_{sharp}=1.8I-0.8I_{blur}
\]

Where:

- \(I\) represents the enhanced image.
- \(I_{blur}\) represents its Gaussian-blurred version.
- \(I_{sharp}\) represents the sharpened output.

**Implementation parameters:**

| Parameter | Value |
|---|---:|
| Gaussian Sigma | 1.5 |
| Original Weight | 1.8 |
| Blurred Weight | -0.8 |

```python
blurred = cv2.GaussianBlur(
    enhanced,
    (0, 0),
    sigmaX=1.5
)

sharpened = cv2.addWeighted(
    enhanced,
    1.8,
    blurred,
    -0.8,
    0
)
```

The final preprocessed images are stored in the `preprocessed_images` dictionary.

### Preprocessing Output

The notebook displays original and preprocessed images side by side to visualize the enhancement.

---

## 6. Stage 3 – PaddleOCR Text Detection and Recognition

After preprocessing, the images are passed to PaddleOCR for text localization and recognition.

PaddleOCR provides an integrated OCR framework that identifies text regions and recognizes their corresponding textual content.

### PaddleOCR Initialization

The implementation uses PaddleOCR 3.7.0.

```python
ocr = PaddleOCR(
    lang="en",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    device="cpu"
)
```

### Sub-stage A – Text Detection

Text detection identifies the spatial regions containing text within the image.

The detection component produces polygon coordinates representing detected text regions.

These coordinates are used to visualize text locations on the preprocessed image.

### Sub-stage B – Text Recognition

The recognition component converts detected text regions into readable strings.

The implementation retrieves:

- `rec_texts`: Recognized text.
- `rec_scores`: Recognition confidence scores.
- `rec_polys`: Text-region polygon coordinates.

### OCR Result Storage

The recognized text and confidence scores are stored in a dictionary:

```python
ocr_results[filename] = {
    "texts": extracted_text,
    "scores": confidence_scores
}
```

### Bounding Box Visualization

The detected polygons are drawn over the preprocessed images using OpenCV.

This helps visualize where PaddleOCR identifies text regions.

### Important Note

The notebook uses PaddleOCR's high-level prediction interface. Its internal detection and recognition model configurations are managed by the installed PaddleOCR framework rather than explicitly overridden in the notebook.

---

## 7. Stage 4 – Fine-Tuned InternVL3.5-1B

The central multimodal component of IngrediVision is the fine-tuned InternVL3.5-1B Vision-Language Model.

Instead of relying exclusively on OCR-generated text, the model receives the original visual information from the preprocessed packaging image along with OCR text as supporting information.

### Base Model

`OpenGVLab/InternVL3_5-1B-HF`

### Parameter-Efficient Fine-Tuning

The base model was adapted using Low-Rank Adaptation (LoRA) with QLoRA-based 4-bit model loading during fine-tuning.

The adapter was trained in multiple stages using ingredient-labelled packaging examples.

**Fine-tuning configuration:**

| Parameter | Value |
|---|---|
| Base Model | InternVL3.5-1B |
| Fine-tuning Method | LoRA / QLoRA |
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| Quantization | 4-bit NF4 |
| Double Quantization | Enabled |
| Training Framework | PyTorch, Transformers, PEFT |

### Multi-Stage Adapter Development

The model development involved successive training stages:

1. Initial adapter fine-tuning.
2. Continued fine-tuning using additional ingredient-labelled examples.
3. Further adapter training using the next dataset stage.

The final adapter is loaded on top of the original InternVL3.5-1B base model.

**Important:** The inference notebook does not retrain the adapter. It loads the already fine-tuned adapter for ingredient extraction.

### Adapter Location

```text
CurvedIngredientNet_Final_Model_188_453_352/
└── final_adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── processor/tokenizer configuration files
```

The adapter is stored in Google Drive and loaded during inference.

---

## 8. Stage 5 – Multimodal Ingredient Extraction

This stage combines the visual understanding capabilities of InternVL with supporting OCR text.

### Why Combine OCR and a Vision-Language Model?

OCR systems are effective at detecting and recognizing text, but their outputs may contain character-level errors and may not identify which text belongs to the actual ingredient declaration.

A Vision-Language Model can interpret the visual content of the packaging and use contextual information to distinguish ingredients from unrelated text.

### Input 1 – Preprocessed Image

The preprocessed image is converted from an OpenCV BGR array into an RGB PIL image.

This image is the primary source of information for ingredient extraction.

### Input 2 – OCR Supporting Text

The text recognized by PaddleOCR is combined into a textual sequence.

```python
ocr_text = "\n".join(
    ocr_results[filename]["texts"]
)
```

This text is supplied as secondary supporting information.

### Image and Text Priority

The extraction prompt establishes the following priority:

1. The image is the primary and authoritative source.
2. OCR text is secondary supporting information.

The model is instructed to inspect the image directly, locate the ingredient declaration, and use OCR text to assist recognition.

### Extraction Instructions

The model is instructed to:

- Identify the actual ingredients section.
- Read ingredient names directly from the image.
- Correct OCR spelling errors using visual evidence.
- Preserve the original ingredient order.
- Retain sub-ingredients, quantities, and percentages.
- Avoid inventing unreadable ingredients.
- Exclude nutritional information and unrelated packaging text.

### Multimodal Input Processing

The image and text are combined into a multimodal conversation.

```python
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": pil_image
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
    }
]
```

The processor converts the conversation into model-compatible inputs.

### Output Generation

The model generates the ingredient declaration using deterministic decoding.

```python
output_ids = model.generate(
    **inputs,
    max_new_tokens=512,
    do_sample=False
)
```

Only newly generated tokens are decoded to obtain the final ingredient text.

The extracted result is stored in:

```python
ingredient_results[filename] = response
```

---

## 9. Stage 6 – Output and JSON Export

After processing all uploaded images, IngrediVision generates the ingredient extraction results.

### Ingredient Output

Each image is associated with its corresponding extracted ingredient declaration.

The notebook displays the output grouped by image filename.

### Consolidated JSON Export

All image results are combined into a single JSON structure.

Example output format:

```json
{
    "total_images": 2,
    "results": [
        {
            "image_id": 1,
            "ingredients": "Water, Sugar, Citric Acid"
        },
        {
            "image_id": 2,
            "ingredients": "Milk Solids, Cocoa Powder, Sugar"
        }
    ]
}
```

The JSON file contains:

- Total number of processed images.
- Image identifiers.
- Extracted ingredient text.

### Output File

```text
CurvedIngredientNet_Results.json
```

The notebook automatically downloads the generated JSON file using the Google Colab file-download interface.

---

## 10. How All Stages Connect

Each stage produces information required by the subsequent stage.

| Stage | Output | Consumed By |
|---|---|---|
| Image Acquisition | `image_data` | Preprocessing |
| Image Preprocessing | `preprocessed_images` | PaddleOCR and VLM |
| PaddleOCR | `ocr_results` | VLM |
| Model Loading | Fine-tuned InternVL model | Ingredient Extraction |
| Multimodal Extraction | `ingredient_results` | JSON Export |
| JSON Export | Consolidated JSON | Final User Output |

### Connection Between PaddleOCR and InternVL

For every uploaded image, InternVL receives two inputs:

**1. Visual Input**

The preprocessed packaging image.

**2. Textual Input**

The recognized text generated by PaddleOCR.

The two inputs are combined into one multimodal conversation.

The image remains the primary source, while OCR text provides additional recognition support.

This design combines spatial text recognition with contextual visual understanding.

---

## 11. Model Architecture and Configuration

### A. PaddleOCR

| Parameter | Configuration |
|---|---|
| Framework | PaddleOCR |
| Version | 3.7.0 |
| Language | English |
| Processing Device | CPU |
| Document Orientation Classification | Disabled |
| Document Unwarping | Disabled |
| Textline Orientation | Disabled |
| Interface | `ocr.predict()` |

### B. InternVL3.5-1B

| Parameter | Configuration |
|---|---|
| Model ID | OpenGVLab/InternVL3_5-1B-HF |
| Model Type | Vision-Language Model |
| Adapter | Fine-tuned LoRA |
| Quantization | 4-bit NF4 |
| Compute Data Type | FP16 |
| Device Mapping | Automatic |
| Evaluation Mode | Enabled |
| Maximum New Tokens | 512 |
| Sampling | Disabled |

### C. InternVL Architecture Overview

InternVL is a multimodal architecture that combines visual encoding with language modelling.

Its major components include:

**1. Vision Encoder – InternViT**

InternViT processes the input image and extracts visual representations.

These representations encode information such as text appearance, spatial relationships, and packaging details.

**2. MLP Projector**

The MLP projector maps visual representations into the embedding space used by the language model.

It acts as a bridge between the vision encoder and language model.

**3. Language Model**

The language model processes textual and visual representations together to generate context-aware responses.

**4. Multimodal Fusion**

Visual tokens and text tokens are integrated into a shared sequence.

The language model uses this information to interpret the image and generate the ingredient declaration.

### D. Software Environment

The notebook installs the following dependencies:

| Component | Version |
|---|---|
| PaddlePaddle | 3.2.0 |
| PaddleOCR | 3.7.0 |
| Transformers | 5.22.0 |
| PEFT | 0.21.2 |
| Accelerate | 1.15.0 |
| BitsAndBytes | 0.50.2 |
| PyTorch | 2.11.0+cu130 (training environment) |
| OpenCV | opencv-python-headless |
| NumPy | numpy |

### E. Hardware Environment

The model was developed and used in Google Colab with an NVIDIA T4 GPU environment.

The notebook uses CPU-based PaddleOCR inference and GPU-based VLM inference.

---

## 12. Cell-by-Cell Notebook Explanation

The inference notebook is organized into 13 cells.

| Cell | Main Operation | Description |
|---|---|---|
| 1 | Dependency Installation | Installs image processing, OCR, PyTorch, Transformers, PEFT and quantization libraries. |
| 2 | Google Drive Mount | Mounts Google Drive to access the fine-tuned adapter. |
| 3 | Image Upload | Uploads multiple packaging images and loads them using OpenCV. |
| 4 | Image Preprocessing | Applies Bilateral Filtering, CLAHE and Unsharp Masking. |
| 5 | Preprocessing Visualization | Displays original and enhanced images side by side. |
| 6 | PaddleOCR Initialization | Initializes PaddleOCR 3.7.0 using CPU processing. |
| 7 | OCR Extraction | Detects and recognizes text from all preprocessed images. |
| 8 | Bounding Box Visualization | Draws detected text polygons on the preprocessed images. |
| 9 | OCR Result Display | Displays the recognized text for each image. |
| 10 | Fine-Tuned VLM Loading | Loads the InternVL3.5-1B base model and existing LoRA adapter using 4-bit NF4 quantization. |
| 11 | Ingredient Extraction | Supplies image and OCR text to InternVL and generates ingredient declarations. |
| 12 | Extraction Display | Displays extracted ingredient text for each image. |
| 13 | JSON Export | Combines all image results into one JSON file and downloads it. |

---

## 13. Setup Instructions

### Requirements

- Google account.
- Google Colab access.
- GPU runtime for InternVL inference.
- Google Drive containing the fine-tuned adapter.
- Product packaging images in JPG or PNG format.

### Step 1 – Open the Notebook

Open `IngrediVision.ipynb` in Google Colab.

### Step 2 – Configure Runtime

Navigate to:

Runtime → Change runtime type → Hardware accelerator → T4 GPU → Save.

### Step 3 – Mount Google Drive

Run the Google Drive mounting cell and authorize access.

The notebook expects the fine-tuned adapter at:

```text
/content/drive/MyDrive/OCR_Project/
CurvedIngredientNet_Final_Model_188_453_352/
final_adapter/
```

Update `PROJECT_DIR` or `ADAPTER_PATH` if your adapter is stored elsewhere.

### Step 4 – Execute Dependency Installation

Run the first notebook cell to install the required packages.

### Step 5 – Upload Packaging Images

Run the image-upload cell and select one or more packaging images.

### Step 6 – Execute the Pipeline

Run the remaining cells sequentially.

The pipeline will perform preprocessing, OCR extraction, VLM loading, ingredient extraction, and JSON generation.

### Step 7 – Download Results

The final cell automatically downloads:

`CurvedIngredientNet_Results.json`

The JSON file contains the extracted ingredient declarations for all uploaded images.

---

## 14. Project Structure and Dataset

### Repository Structure

```text
IngrediVision/
│
├── README.md
│
├── IngrediVision.ipynb
│
└── assets/
    └── pipeline_flowchart.png
```

### Dataset Availability

The ingredient-labelled packaging dataset used for model fine-tuning is maintained separately and is not included in this repository.

The inference notebook accepts user-provided packaging images.

### Dataset Characteristics

The training data consists of product packaging images with corresponding ingredient transcription text.

The examples are used to adapt the Vision-Language Model to ingredient extraction from real-world packaging.

### Model Checkpoint Availability

The fine-tuned LoRA adapter is stored separately in Google Drive.

The repository does not include the complete base model weights or fine-tuned adapter weights.

Users must obtain the required adapter and configure its path before executing the VLM inference stage.

### Files Excluded from GitHub

The following should remain outside the public repository:

- Raw training images.
- Annotation JSON files.
- Private datasets.
- Full model checkpoints.
- LoRA adapter weights unless separately hosted.
- Google Drive credentials and authentication tokens.
- Temporary processing files.

---

## 15. References

1. **PaddleOCR:** https://github.com/PaddlePaddle/PaddleOCR
2. **PaddlePaddle:** https://github.com/PaddlePaddle/Paddle
3. **InternVL:** https://github.com/OpenGVLab/InternVL
4. **InternVL3.5-1B Hugging Face:** https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF
5. **Hugging Face Transformers:** https://github.com/huggingface/transformers
6. **PEFT:** https://github.com/huggingface/peft
7. **BitsAndBytes:** https://github.com/bitsandbytes-foundation/bitsandbytes
8. **OpenCV:** https://github.com/opencv/opencv
9. **LoRA Paper:** https://arxiv.org/abs/2106.09685
10. **QLoRA Paper:** https://arxiv.org/abs/2305.14314

---

## About

**IngrediVision** is a multimodal ingredient extraction project that combines classical image processing, OCR-based text localization, and parameter-efficient fine-tuned Vision-Language Models.

**Author:** Aayush Meel

B.Tech – Electronics and Communication Engineering  
Central University of Karnataka

