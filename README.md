 
# IngrediVision
### Domain-Adapted Text Detection and Ingredient Extraction from Food and Pharmaceutical Packaging

IngrediVision is a multimodal OCR and Vision-Language Model (VLM) pipeline designed to extract ingredient declarations from real-world food and pharmaceutical packaging.

The system combines classical image preprocessing, PaddleOCR-based text detection and recognition, and a domain-adapted **InternVL3.5-1B Vision-Language Model**, fine-tuned using Parameter-Efficient Fine-Tuning (PEFT) with LoRA and QLoRA-based 4-bit quantization.

Unlike conventional OCR-only approaches, IngrediVision uses the visual understanding and contextual reasoning capabilities of a fine-tuned VLM, while providing OCR-generated text as supplementary information.

The project covers both the development of a domain-adapted VLM and its integration into an end-to-end ingredient extraction pipeline.

---

## Table of Contents

### Part I — System Overview
1. [Introduction](#1-introduction)
2. [Problem Statement and Challenges](#2-problem-statement-and-challenges)
3. [Overall System Architecture](#3-overall-system-architecture)
4. [Complete Pipeline Architecture](#4-complete-pipeline-architecture)

### Part II — Image Processing and OCR
5. [Image Acquisition](#5-image-acquisition)
6. [Classical Image Preprocessing](#6-classical-image-preprocessing)
7. [PaddleOCR Text Detection and Recognition](#7-paddleocr-text-detection-and-recognition)

### Part III — VLM Architecture and Fine-Tuning
8. [InternVL3.5-1B Architecture](#8-internvl35-1b-architecture)
9. [QLoRA: 4-bit Quantization and LoRA](#9-qlora-4-bit-quantization-and-lora)
10. [LoRA Mathematical Working and Target Modules](#10-lora-mathematical-working-and-target-modules)
11. [Multi-Stage Fine-Tuning Strategy](#11-multi-stage-fine-tuning-strategy)
12. [Dataset Preparation and Cleaning](#12-dataset-preparation-and-cleaning)
13. [Multimodal Training Input and Output](#13-multimodal-training-input-and-output)
14. [Loss Masking and Supervised Fine-Tuning](#14-loss-masking-and-supervised-fine-tuning)
15. [PyTorch Training Workflow](#15-pytorch-training-workflow)
16. [Training Environment and Configuration](#16-training-environment-and-configuration)

### Part IV — Inference and Output
17. [Fine-Tuned Model Loading](#17-fine-tuned-model-loading)
18. [Multimodal Ingredient Extraction](#18-multimodal-ingredient-extraction)
19. [Output Generation and JSON Export](#19-output-generation-and-json-export)
20. [How All Components Work Together](#20-how-all-components-work-together)

### Part V — Implementation and Documentation
21. [Notebook Structure](#21-notebook-structure)
22. [Installation and Execution](#22-installation-and-execution)
23. [Repository Structure](#23-repository-structure)
24. [Dataset and Model Availability](#24-dataset-and-model-availability)
25. [Limitations and Future Improvements](#25-limitations-and-future-improvements)
26. [References](#26-references)

---

# Part I — System Overview

## 1. Introduction

Product packaging contains important information such as ingredients, sub-ingredients, additives, preservatives, nutritional values, and manufacturer details.

However, extracting ingredient declarations from real-world packaging photographs is challenging because the text may be printed in very small fonts, placed on curved surfaces, affected by reflections, or surrounded by complex visual elements.

IngrediVision addresses this problem through a hybrid computer vision and multimodal AI architecture.

The project has two major components:

**A. Domain Adaptation and Model Fine-Tuning**

A pretrained InternVL3.5-1B model is adapted for ingredient extraction using multiple stages of LoRA-based fine-tuning. QLoRA-based 4-bit quantization makes the training process more memory-efficient.

**B. End-to-End Ingredient Extraction**

The fine-tuned VLM is integrated with classical image preprocessing and PaddleOCR. The preprocessed packaging image is supplied as the primary input, while OCR-recognized text provides additional supporting information.

### Main Objectives

- Extract ingredient declarations from food and pharmaceutical packaging.
- Improve text visibility through classical image preprocessing.
- Detect and recognize text using PaddleOCR.
- Adapt a general-purpose VLM to the ingredient extraction domain.
- Combine visual understanding with OCR-generated supporting text.
- Generate clean ingredient transcriptions.
- Export results for multiple images in a consolidated JSON file.

---

## 2. Problem Statement and Challenges

Ingredient extraction from real-world product packaging is more complicated than conventional document OCR.

The system must identify the relevant ingredient declaration, recognize small printed characters, and distinguish ingredient information from unrelated packaging content.

### 2.1 Sensor Noise

Camera sensors can introduce unwanted noise that interferes with character boundaries and makes small text difficult to recognize.

### 2.2 Uneven Illumination

Reflections, shadows, and varying lighting conditions can produce inconsistent brightness across the packaging surface.

### 2.3 Blur and Low Contrast

Ingredient declarations often contain small or blurred characters with weak foreground-background contrast.

### 2.4 Curved Packaging Surfaces

Labels wrapped around bottles, containers, and other curved products introduce geometric distortion. Text near the edges may appear compressed or curved.

### 2.5 Complex Packaging Layouts

Ingredient declarations may appear alongside nutritional information, product descriptions, marketing content, manufacturing details, and other text.

### 2.6 OCR Recognition Errors

Conventional OCR systems can produce:

- Character substitutions.
- Incorrect word spacing.
- Missing words.
- Incorrect punctuation.
- Confusion between visually similar characters.
- Incomplete recognition of text in distorted regions.

### 2.7 Contextual Interpretation

Recognizing individual text regions is not always sufficient. The system must identify which recognized text belongs to the actual ingredient declaration.

IngrediVision addresses these challenges by combining localized text detection and recognition with visual and contextual understanding through a fine-tuned VLM.

---

## 3. Overall System Architecture

The following diagram provides a high-level overview of the complete IngrediVision system.

![IngrediVision Overall System Architecture](assets/INGREDIVISION%20OVERALL%20SYSTEM%20ARCHITECTURE.png)

The architecture consists of five major operations:

1. Packaging image acquisition.
2. Classical image preprocessing.
3. PaddleOCR text detection and recognition.
4. Fine-tuned InternVL3.5-1B multimodal processing.
5. Ingredient transcription and JSON export.

The system follows a hybrid approach:

- Classical computer vision improves image quality.
- PaddleOCR localizes and recognizes text.
- The fine-tuned VLM interprets the visual information and supporting OCR text.
- The final output contains the extracted ingredient declaration.

The preprocessed image is the primary information source. OCR-generated text acts as supplementary information rather than replacing the image.

---

## 4. Complete Pipeline Architecture

This diagram illustrates the complete processing workflow, from image uploading to the final ingredient extraction result.

![IngrediVision Pipeline Architecture](assets/IngrediVision%20Pipeline%20Architecture.png)

The processing sequence is:

```text
Packaging Image
      |
      v
Classical Image Preprocessing
      |
      v
Enhanced Packaging Image
      |
      +-----------------------+
      |                       |
      v                       v
   PaddleOCR             Fine-Tuned VLM
      |                       ^
      v                       |
Recognized OCR Text ----------+
                              |
                              v
                    Ingredient Extraction
                              |
                              v
                    Final Ingredient Text
                              |
                              v
                         JSON Export
```

The architecture combines OCR-based text recognition with multimodal image understanding.

The VLM receives the preprocessed image directly and uses the recognized OCR text as additional supporting information.

---

# Part II — Image Processing and OCR

## 5. Image Acquisition

The pipeline begins with manual image uploading through the Google Colab file-upload interface.

The implementation uses:

- Google Colab file upload.
- OpenCV image loading.
- NumPy image arrays.

Multiple product packaging images can be uploaded in a single operation.

Each uploaded image is stored in the `image_data` dictionary using its filename as the key.

Conceptually:

```python
image_data[filename] = image
```

The uploaded images are subsequently passed to the preprocessing stage.

Supported input formats depend on the image-loading implementation, with JPG and PNG used for the project workflow.

---

## 6. Classical Image Preprocessing

Classical image preprocessing improves the visual quality of packaging photographs before OCR processing.

IngrediVision uses three sequential image-processing operations implemented using OpenCV.

### 6.1 Bilateral Filtering

**Problem addressed:** Image noise while preserving text boundaries.

Bilateral filtering is an edge-preserving denoising technique.

Unlike conventional Gaussian smoothing, it considers both:

- Spatial distance between pixels.
- Intensity difference between pixels.

Pixels with similar intensities contribute more strongly to the filtering operation.

This reduces unwanted noise while preserving important boundaries around printed characters.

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

### 6.2 CLAHE — Contrast Limited Adaptive Histogram Equalization

**Problem addressed:** Uneven illumination and low local contrast.

CLAHE improves local image contrast by dividing an image into smaller regions and applying adaptive histogram equalization.

The implementation converts the image from BGR to LAB colour space.

The LAB colour space contains:

- L: Lightness.
- A: Green-to-red colour component.
- B: Blue-to-yellow colour component.

CLAHE is applied to the L channel, helping improve brightness and contrast without directly modifying the colour channels.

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

### 6.3 Unsharp Masking

**Problem addressed:** Blurred text and weak character edges.

Unsharp masking improves image sharpness by combining the original image with a blurred version.

The implementation uses:

\[
I_{\text{sharp}}=1.8I-0.8I_{\text{blur}}
\]

Where:

- \(I\) represents the enhanced image.
- \(I_{\text{blur}}\) represents its Gaussian-blurred version.
- \(I_{\text{sharp}}\) represents the sharpened output.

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

### 6.4 Preprocessing Output

The final enhanced images are stored in the `preprocessed_images` dictionary.

The notebook displays the original and preprocessed images side by side to visualize the effect of the enhancement operations.

The resulting image is used by both PaddleOCR and the fine-tuned VLM.

**Why classical preprocessing?**

Preprocessing improves the visual signal before recognition. It does not itself understand or extract ingredients. Its purpose is to make the relevant visual information more accessible to subsequent models.

---

## 7. PaddleOCR Text Detection and Recognition

After preprocessing, the images are passed to PaddleOCR for text localization and recognition.

PaddleOCR provides an integrated OCR framework that identifies text regions and converts them into readable text.

### 7.1 PaddleOCR Initialization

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

### 7.2 Text Detection — DBNet++

Text detection identifies spatial regions containing text within an image.

The detection component produces polygon coordinates representing detected text regions.

DBNet++ is a differentiable binarization-based text detection architecture designed to identify text regions, including irregular text shapes.

The detected coordinates are used to visualize text locations on the preprocessed image.

### 7.3 Text Recognition — SVTR / LCNet

Text recognition converts detected text regions into readable character sequences.

The recognition component processes localized text and produces the corresponding textual output.

The project uses PaddleOCR's integrated prediction interface. Its internal detection and recognition model configurations are managed by the installed PaddleOCR framework rather than being independently overridden in the notebook.

### 7.4 OCR Result Extraction

The implementation retrieves:

| Field | Description |
|---|---|
| `rec_texts` | Recognized text strings |
| `rec_scores` | Recognition confidence scores |
| `rec_polys` | Detected text-region polygon coordinates |

The recognized text and confidence scores are stored in a dictionary:

```python
ocr_results[filename] = {
    "texts": extracted_text,
    "scores": confidence_scores
}
```

### 7.5 Bounding Box Visualization

The detected polygons are drawn over the preprocessed images using OpenCV.

This helps visualize the text regions identified by PaddleOCR.

### 7.6 Role of OCR in IngrediVision

PaddleOCR provides spatially localized text recognition.

However, its output may contain recognition errors, incomplete words, or unrelated packaging text.

Therefore, OCR is not treated as the final ingredient extraction system.

Instead, its recognized text is passed to the fine-tuned VLM as supplementary information.

---

# Part III — VLM Architecture and Fine-Tuning

## 8. InternVL3.5-1B Architecture

The central multimodal component of IngrediVision is the InternVL3.5-1B Vision-Language Model.

The pretrained model is:

`OpenGVLab/InternVL3_5-1B-HF`

InternVL combines visual encoding and language modelling to process images and textual instructions together.

![InternVL3.5-1B Vision-Language Model Architecture](assets/InternVL3.5-1B%20VISION-LANGUAGE%20MODEL%20ARCHITECTURE.png)

### 8.1 InternViT — Vision Encoder

InternViT is responsible for processing the input image and extracting visual representations.

It converts the packaging image into visual features that represent information such as:

- Printed characters.
- Text appearance.
- Visual patterns.
- Spatial relationships.
- Packaging layout.

These visual representations are subsequently passed to the MLP projector.

### 8.2 MLP Projector

The MLP projector acts as a bridge between the vision encoder and the language model.

The visual features generated by InternViT must be mapped into a representation space that the language model can process.

The projector performs this transformation.

Conceptually:

```text
Image
  |
  v
InternViT
  |
  v
Visual Features
  |
  v
MLP Projector
  |
  v
Language-Model-Compatible Visual Representations
```

### 8.3 Language Model — Qwen2

The language model processes the multimodal representations and generates the required textual output.

The project uses the Qwen2 tokenizer through the InternVL processor configuration.

The language model interprets the visual information along with the textual instruction.

### 8.4 Multimodal Fusion

The visual representations and text tokens are integrated into a multimodal sequence.

The language model uses both sources of information to understand the packaging image and generate the ingredient transcription.

### 8.5 Processor Components

The project uses:

| Component | Implementation |
|---|---|
| Model | InternVL3.5-1B |
| Processor | `InternVLProcessor` |
| Tokenizer | `Qwen2Tokenizer` |
| Image Processor | `GotOcr2ImageProcessor` |
| Base Model ID | `OpenGVLab/InternVL3_5-1B-HF` |

The processor handles image preparation, tokenization, and the construction of model-compatible multimodal inputs.

---

## 9. QLoRA: 4-bit Quantization and LoRA

The base InternVL3.5-1B model was adapted using Parameter-Efficient Fine-Tuning with LoRA and 4-bit quantized model loading.

The technique is commonly referred to as QLoRA.

The objective is to adapt the pretrained model to ingredient extraction without updating every parameter of the original model.

![QLoRA 4-bit Quantization and Low-Rank Adaptation](assets/QLRA%204-BIT%20QUANTIZATION%20%2B%20LOW-RANK%20ADAPTATION.png)

### 9.1 Why Full Fine-Tuning Was Not Used

Full fine-tuning updates all trainable model parameters.

For a large multimodal model, this requires substantial GPU memory for:

- Model weights.
- Gradients.
- Optimizer states.
- Intermediate activations.

Instead of updating the complete model, IngrediVision uses LoRA adapters to learn task-specific parameter updates.

### 9.2 4-bit Quantization

The pretrained base model is loaded using BitsAndBytes 4-bit quantization.

The configuration includes:

| Parameter | Value |
|---|---|
| Quantization | 4-bit |
| Quantization Type | NF4 |
| Double Quantization | Enabled |
| Compute Data Type | FP16 |
| Library | BitsAndBytes |

NF4 stands for NormalFloat 4-bit.

It is a quantization data type designed for representing normally distributed model weights efficiently.

Double quantization further reduces the memory overhead associated with quantization constants.

The quantized base model weights remain frozen during adapter training.

### 9.3 Low-Rank Adaptation

LoRA introduces trainable low-rank matrices into selected linear layers.

Instead of directly modifying the original pretrained weight matrix, LoRA learns a smaller weight update.

The conceptual relationship is:

\[
W'=W+\Delta W
\]

Where:

- \(W\): Original pretrained weight matrix.
- \(\Delta W\): Learned weight update.
- \(W'\): Adapted weight matrix.

The update is represented using two smaller matrices:

\[
\Delta W=BA
\]

The original matrix remains frozen, while the low-rank matrices are trainable.

### 9.4 LoRA Configuration

| Parameter | Value |
|---|---:|
| LoRA Rank | 16 |
| LoRA Alpha | 32 |
| Scaling Factor | 2 |
| Quantization | 4-bit NF4 |
| Double Quantization | Enabled |
| Compute Precision | FP16 |

The scaling factor is:

\[
\frac{\alpha}{r}=\frac{32}{16}=2
\]

This configuration allows the model to learn domain-specific updates using a relatively small number of trainable parameters.

---

## 10. LoRA Mathematical Working and Target Modules

LoRA was applied to selected attention and feed-forward projection layers inside the language model.

![LoRA Adapter Injection Mathematical Working and Target Modules](assets/LORA%20ADAPTER%20INJECTION%20MATHEMATICAL%20WORKING%20AND%20TARGET%20MODULES.png)

### 10.1 Mathematical Representation

The original pretrained weight matrix is represented as:

\[
W\in\mathbb{R}^{d\times k}
\]

LoRA learns a low-rank update:

\[
\Delta W=BA
\]

Where:

\[
A\in\mathbb{R}^{r\times k}
\]

\[
B\in\mathbb{R}^{d\times r}
\]

The rank \(r\) is much smaller than the original matrix dimensions.

The adapted transformation becomes:

\[
W'=W+\frac{\alpha}{r}BA
\]

For the project:

\[
r=16,\qquad \alpha=32
\]

Therefore:

\[
W'=W+2BA
\]

This reduces the number of trainable parameters compared with updating the complete original matrix.

### 10.2 Target Modules

The LoRA adapters were applied to seven selected projection modules within the language model.

**Attention projection layers:**

| Module | Function |
|---|---|
| `q_proj` | Query projection |
| `k_proj` | Key projection |
| `v_proj` | Value projection |
| `o_proj` | Attention output projection |

**Feed-forward projection layers:**

| Module | Function |
|---|---|
| `gate_proj` | Feed-forward gating projection |
| `up_proj` | Feed-forward expansion projection |
| `down_proj` | Feed-forward projection back to hidden dimensions |

The target-module pattern was:

```python
target_modules = (
    r".*language_model.*\."
    r"(q_proj|k_proj|v_proj|o_proj|"
    r"gate_proj|up_proj|down_proj)"
)
```

This configuration targets the language-model projection layers rather than applying LoRA indiscriminately to every component of the multimodal architecture.

### 10.3 Trainable Parameter Statistics

During the continued fine-tuning setup, the model reported:

| Parameter | Value |
|---|---:|
| Total Model Parameters | 1,070,990,336 |
| Trainable Parameters | 10,092,544 |
| Trainable Percentage | 0.9424% |
| Frozen Parameters | 1,060,897,792 |

Only approximately 0.94% of the total model parameters were trainable.

This demonstrates the parameter efficiency of the LoRA-based adaptation strategy.

---

## 11. Multi-Stage Fine-Tuning Strategy

The model was developed through successive fine-tuning stages rather than training a new model from scratch at every stage.

![Multi-Stage Fine-Tuning of InternVL3.5-1B](assets/MULTI-STAGE%20FINE-TUNING%20OF%20INTERNVL3.5-1B.png)

The development process involved three successive dataset stages.

### Stage 1 — Initial Fine-Tuning

**Training examples: 188**

The pretrained InternVL3.5-1B model was initially adapted to the ingredient extraction task using labelled packaging examples.

The objective was to introduce task-specific behaviour for identifying and transcribing ingredient declarations.

### Stage 2 — Expanded Fine-Tuning

**Training examples: 453**

The model was further adapted using an expanded set of ingredient-labelled packaging examples.

The previously trained adapter was reused as the starting point for additional training.

This allowed the model to continue learning from the larger collection rather than starting a completely separate adapter-training process.

### Stage 3 — Continued Fine-Tuning

**Training examples: 352**

A further dataset was prepared using newly collected packaging images and corresponding JSON annotations.

The dataset was audited, and examples with empty ingredient transcriptions were excluded.

The existing LoRA adapter was loaded as trainable and used as the starting point for the continued-training stage.

### Sequential Training Concept

```text
Pretrained InternVL3.5-1B
          |
          v
Stage 1 — Initial Fine-Tuning
          |
          v
Existing LoRA Adapter
          |
          v
Stage 2 — Expanded Fine-Tuning
          |
          v
Updated LoRA Adapter
          |
          v
Stage 3 — Continued Fine-Tuning
          |
          v
Further Updated LoRA Adapter
```

The later stages reuse the existing adapter parameters.

**Dataset-count clarification:** The values 188, 453, and 352 represent the examples used at their respective training stages. They should not be interpreted as 993 unique images because dataset overlap is possible.

---

## 12. Dataset Preparation and Cleaning

The additional continued-training stage used packaging images and their corresponding JSON annotations.

![Dataset Preparation for Continued Fine-Tuning](assets/DATASET%20PREPARATION%20FOR%20CONTINUED%20FINE-TUNING.png)

### 12.1 Image and JSON Organization

The dataset was organized using matching image and JSON filenames.

For example:

```text
Images_300/
│
├── image_001.jpg
├── image_002.jpg
├── image_003.jpg
└── ...

Annotations/
│
├── image_001.json
├── image_002.json
├── image_003.json
└── ...
```

Each image was matched with its corresponding annotation using the filename.

### 12.2 Dataset Audit

The dataset audit produced the following results:

| Dataset Check | Result |
|---|---:|
| Total Matched Image-JSON Pairs | 398 |
| Missing Pairs | 0 |
| Empty Ingredient Annotations | 46 |
| Valid Training Examples | 352 |

### 12.3 Annotation Cleaning

The training preparation process checked the `ingredients_text` field in each annotation.

Records with non-empty ingredient transcriptions were retained.

Records with empty ingredient transcriptions were excluded from the cleaned dataset.

\[
398-46=352
\]

Therefore, the final cleaned dataset contained 352 valid training examples.

### 12.4 JSONL Training Records

The cleaned examples were stored in JSON Lines format.

Each JSONL record contains the image reference and its corresponding ingredient transcription in the training format.

The relevant dataset files were:

```text
Continued_Finetuning_397/
│
├── training_records.jsonl
├── clean_training_records.jsonl
└── dataset_pairs.csv
```

The cleaned JSONL file was used to construct the continued-training dataset.

---

## 13. Multimodal Training Input and Output

The model was trained using a multimodal supervised instruction-following format.

Each training example contains a packaging image, a textual instruction, and the corresponding ground-truth ingredient transcription.

![Multimodal Training Input and Output Format](assets/MULTIMODAL%20TRAINING%20INPUT%20AND%20OUTPUT%20FORMAT.png)

### 13.1 User Input

The user message contains:

1. The packaging image.
2. The task instruction.

The instruction used was:

```text
Transcribe the ingredients list exactly as printed on this label.
```

### 13.2 Assistant Target

The assistant response contains the corresponding ingredient transcription.

For example:

```text
Milk solids, Maltodextrin, Soybean oil,
Coconut oil, Sunflower oil...
```

This is the ground-truth target used for supervised learning.

### 13.3 Conceptual Conversation Format

```python
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
    },
    {
        "role": "assistant",
        "content": ingredient_text
    }
]
```

### 13.4 Processor Operations

The `InternVLProcessor` prepares the multimodal conversation for the model.

It handles:

- Image preprocessing.
- Visual tensor generation.
- Text tokenization.
- Input ID generation.
- Attention mask generation.
- Construction of model-compatible inputs.

The image processor used by the model is `GotOcr2ImageProcessor`, while the text tokenizer is `Qwen2Tokenizer`.

### 13.5 Supervised Learning

The model learns the relationship between the packaging image, the instruction, and the expected ingredient transcription.

During training, the generated prediction is compared with the ground-truth assistant response through the language-model loss.

---

## 14. Loss Masking and Supervised Fine-Tuning

Loss masking is an important part of the multimodal training implementation.

The objective is to calculate the language-model loss on the assistant's target transcription rather than on the user's input prompt.

![Loss Masking in Multimodal Supervised Fine-Tuning](assets/LOSS%20MASKING%20IN%20MULTIMODAL%20SUPERVISED%20FINE-TUNING.png)

### 14.1 Input Sequence

The complete training sequence contains:

- User instruction tokens.
- Image-related multimodal input.
- Assistant response tokens.

### 14.2 Prompt Masking

The labels corresponding to the user prompt are set to:

```python
-100
```

In PyTorch-based language-model training, the value `-100` is commonly used as the ignore index for cross-entropy loss.

These positions are excluded from the loss calculation.

### 14.3 Assistant Target Supervision

The assistant's ingredient transcription tokens retain their actual token IDs as labels.

These tokens contribute to the supervised language-model loss.

Conceptually:

```text
Input Sequence:
[User Prompt] [Assistant Ingredient Text]

Labels:
[-100 ... -100] [Target Token IDs]
```

### 14.4 Why Loss Masking Is Used

Without prompt masking, the training objective could also include reproducing the input instruction.

By masking the prompt positions, the model is trained to generate the desired assistant response.

The image and user instruction remain part of the model input. Only the corresponding prompt positions are ignored during loss calculation.

---

## 15. PyTorch Training Workflow

The continued fine-tuning process was implemented using a custom PyTorch training loop.

![Continued Fine-Tuning PyTorch Training Workflow](assets/CONTINUED%20FINE-TUNING%20PYTORCH%20TRAINING%20WORKFLOW.png)

The process updates the trainable LoRA adapter parameters while keeping the quantized pretrained base weights frozen.

### 15.1 Model Preparation

The pretrained InternVL model is loaded using 4-bit NF4 quantization.

The model is prepared for k-bit training, and the existing adapter is loaded as trainable.

Conceptually:

```python
base_model = prepare_model_for_kbit_training(
    base_model
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    is_trainable=True
)
```

The `is_trainable=True` setting is important because the objective is to continue updating the existing adapter.

### 15.2 DataLoader

The training dataset is loaded using a PyTorch DataLoader.

Configuration:

| Parameter | Value |
|---|---:|
| Training Examples | 352 |
| Per-Device Batch Size | 1 |
| Total Batches | 352 |
| Shuffle | Enabled |
| Number of Workers | 0 |

Each batch contains:

- `input_ids`
- `attention_mask`
- `pixel_values`
- `labels`

### 15.3 Forward Pass

The image and textual input are passed through the model.

The model generates predictions and calculates the supervised language-model loss using the supplied labels.

### 15.4 Backpropagation

The calculated loss is used to compute gradients.

The gradients update the trainable LoRA parameters rather than the frozen pretrained base weights.

### 15.5 Gradient Accumulation

The training configuration uses four gradient accumulation steps.

```python
GRAD_ACCUMULATION = 4
```

The gradients from four consecutive batches are accumulated before performing an optimizer update.

With a batch size of 1:

\[
\text{Effective Batch Size}
=
1\times4=4
\]

For 352 examples:

\[
\text{Optimizer Steps}
=
\frac{352}{4}=88
\]

### 15.6 Gradient Clipping

Gradient clipping limits the gradient norm to improve training stability.

```python
MAX_GRAD_NORM = 1.0
```

### 15.7 AdamW Optimizer

The optimizer used is AdamW.

It updates the trainable LoRA parameters using the calculated gradients.

```python
optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)
```

### 15.8 Learning Rate Scheduler

A linear learning-rate scheduler is used with four warm-up steps.

The learning rate is adjusted according to the training progress.

### 15.9 Checkpoint Saving

Intermediate adapter checkpoints are saved periodically during training.

The training loop saves an adapter checkpoint every 50 training batches.

The final adapter is saved separately at the end of the training loop.

Saving adapter checkpoints allows the learned LoRA weights to be retained without saving another complete copy of the pretrained base model.

---

## 16. Training Environment and Configuration

The following configuration describes the 352-example continued-training stage.

### 16.1 Training Configuration

| Parameter | Value |
|---|---|
| Training Examples | 352 |
| Epochs | 1 |
| Learning Rate | 1e-5 |
| Optimizer | AdamW |
| Weight Decay | 0.01 |
| Per-Device Batch Size | 1 |
| Gradient Accumulation | 4 |
| Effective Batch Size | 4 |
| Maximum Gradient Norm | 1.0 |
| Learning Rate Scheduler | Linear |
| Warm-up Steps | 4 |
| Total Optimizer Steps | 88 |
| Gradient Checkpointing | Enabled |
| Computation Precision | FP16 |

### 16.2 Trainable Parameter Statistics

| Parameter | Value |
|---|---:|
| Total Model Parameters | 1,070,990,336 |
| Trainable Parameters | 10,092,544 |
| Trainable Percentage | 0.9424% |

### 16.3 Training Hardware

The training environment used Google Colab with an NVIDIA Tesla T4 GPU.

| Component | Version / Configuration |
|---|---|
| GPU | NVIDIA Tesla T4 |
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| Transformers | 5.22.0 |
| PEFT | 0.21.2 |
| Accelerate | 1.15.0 |
| BitsAndBytes | 0.50.2 |
| Quantization | 4-bit NF4 |

**Training status note:** These values document the configured continued-training stage. A training configuration or initialized optimizer does not by itself establish that the complete training run finished successfully. The final training completion and adapter-saving status should be updated when confirmed.

---

# Part IV — Inference and Output

## 17. Fine-Tuned Model Loading

After adapter training, the fine-tuned model is used for ingredient extraction.

The inference notebook does not perform another training operation. It loads the pretrained base model and the selected saved LoRA adapter.

### 17.1 Base Model

```python
BASE_MODEL = "OpenGVLab/InternVL3_5-1B-HF"
```

### 17.2 Quantization Configuration

The model is loaded using BitsAndBytes 4-bit NF4 quantization.

```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
```

### 17.3 Base Model and Adapter Loading

```python
base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL,
    quantization_config=quantization_config,
    device_map="auto",
    dtype=torch.float16
)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

processor = AutoProcessor.from_pretrained(
    BASE_MODEL
)

model.eval()
```

The base model supplies the pretrained multimodal architecture, while the adapter supplies the task-specific learned LoRA updates.

### 17.4 Adapter Directory

The previously saved adapter is stored under:

```text
CurvedIngredientNet_Final_Model_188_453_352/
└── final_adapter/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    └── processor/tokenizer configuration files
```

The subsequent continued-training output has a separate location:

```text
Continued_Finetuning_397/
├── checkpoints/
└── final_adapter/
```

The inference notebook must point to the actual adapter checkpoint that has been saved and selected for inference.

---

## 18. Multimodal Ingredient Extraction

This stage combines the visual understanding capabilities of InternVL with the supporting text generated by PaddleOCR.

### 18.1 Input 1 — Preprocessed Image

The preprocessed OpenCV image is converted from BGR to RGB and represented as a PIL image.

This image is the primary source of information for ingredient extraction.

### 18.2 Input 2 — OCR Supporting Text

The recognized PaddleOCR text is combined into a textual sequence.

```python
ocr_text = "\n".join(
    ocr_results[filename]["texts"]
)
```

This text is supplied as supplementary information.

### 18.3 Information Priority

The extraction process follows two information priorities:

**Primary information:** The preprocessed packaging image.

**Secondary information:** The text recognized by PaddleOCR.

The VLM is instructed to inspect the image directly, identify the ingredient declaration, and use OCR text to support recognition.

### 18.4 Extraction Instructions

The model is instructed to:

- Identify the actual ingredient section.
- Read ingredient names from the image.
- Use visual evidence to resolve OCR spelling errors.
- Preserve the original ingredient order.
- Retain visible sub-ingredients, quantities, and percentages.
- Avoid inventing unreadable ingredients.
- Exclude nutritional information and unrelated packaging text.

### 18.5 Multimodal Conversation

The image and text are combined into a multimodal conversation.

Conceptually:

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

### 18.6 Output Generation

The model generates the ingredient transcription using deterministic decoding.

```python
output_ids = model.generate(
    **inputs,
    max_new_tokens=512,
    do_sample=False
)
```

With sampling disabled, the generation process does not use random sampling.

Only the newly generated tokens are decoded to obtain the final ingredient text.

The extracted result is stored in:

```python
ingredient_results[filename] = response
```

---

## 19. Output Generation and JSON Export

After processing all uploaded images, IngrediVision generates the ingredient extraction results.

Each image is associated with its corresponding extracted ingredient declaration.

### 19.1 Ingredient Output

The notebook displays the extracted ingredient text grouped by image filename.

### 19.2 Consolidated JSON Export

All image results are combined into one JSON structure.

Example:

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

The JSON structure contains:

- Total number of processed images.
- Image identifiers.
- Extracted ingredient text.

### 19.3 Output File

```text
CurvedIngredientNet_Results.json
```

The notebook automatically downloads the generated JSON file using the Google Colab file-download interface.

The exported JSON can be used for subsequent analysis, storage, or integration into another application.

---

## 20. How All Components Work Together

The complete system connects image preprocessing, OCR, multimodal interpretation, and output generation.

| Component | Input | Output | Purpose |
|---|---|---|---|
| Image Acquisition | User packaging images | Image arrays | Image loading |
| Image Preprocessing | Original images | Enhanced images | Improve visual quality |
| PaddleOCR | Enhanced images | Recognized text and polygons | Text localization and recognition |
| Fine-Tuned InternVL | Image and supporting OCR text | Ingredient transcription | Multimodal extraction |
| JSON Export | Extracted ingredient results | JSON file | Consolidated output |

### Why Use a Hybrid OCR–VLM Architecture?

A conventional OCR pipeline focuses on detecting and recognizing individual text regions.

A VLM provides additional visual and contextual understanding.

The two components therefore perform complementary functions:

| PaddleOCR | Fine-Tuned InternVL |
|---|---|
| Detects text regions | Interprets visual content |
| Recognizes localized text | Understands the ingredient declaration |
| Produces OCR text | Generates ingredient transcription |
| Provides spatial localization | Provides contextual visual interpretation |

The architecture uses OCR as a supporting signal while preserving the preprocessed image as the primary source.

This hybrid approach is particularly relevant to packaging images containing small text, curved labels, and complex layouts.

---

# Part V — Implementation and Documentation

## 21. Notebook Structure

The inference notebook is organized into 13 main cells.

| Cell | Main Operation | Description |
|---|---|---|
| 1 | Dependency Installation | Installs image processing, OCR, PyTorch, Transformers, PEFT and quantization libraries. |
| 2 | Google Drive Mount | Mounts Google Drive to access the saved adapter. |
| 3 | Image Upload | Uploads multiple packaging images and loads them using OpenCV. |
| 4 | Image Preprocessing | Applies Bilateral Filtering, CLAHE and Unsharp Masking. |
| 5 | Preprocessing Visualization | Displays original and enhanced images side by side. |
| 6 | PaddleOCR Initialization | Initializes PaddleOCR using CPU processing. |
| 7 | OCR Extraction | Detects and recognizes text from the preprocessed images. |
| 8 | Bounding Box Visualization | Draws detected text polygons on the images. |
| 9 | OCR Result Display | Displays the recognized text for each image. |
| 10 | Fine-Tuned VLM Loading | Loads InternVL3.5-1B and the selected LoRA adapter. |
| 11 | Ingredient Extraction | Supplies the image and OCR text to InternVL. |
| 12 | Extraction Display | Displays the extracted ingredient text. |
| 13 | JSON Export | Combines the results into one JSON file and downloads it. |

The fine-tuning process was developed separately from the inference notebook.

The training workflow includes dataset preparation, model loading, LoRA adapter continuation, supervised training, checkpoint saving, and final adapter saving.

---

## 22. Installation and Execution

### Requirements

- Google account.
- Google Colab access.
- GPU runtime for VLM inference.
- Google Drive containing the fine-tuned adapter.
- Food or pharmaceutical packaging images.
- Access to the pretrained InternVL model repository.

### Step 1 — Open the Notebook

Open `IngrediVision.ipynb` in Google Colab.

### Step 2 — Configure Runtime

Navigate to:

```text
Runtime → Change runtime type
→ Hardware accelerator → T4 GPU → Save
```

### Step 3 — Mount Google Drive

Run the Google Drive mounting cell and authorize access.

### Step 4 — Configure Adapter Path

Set the adapter directory to the location of the saved LoRA adapter.

For example:

```python
ADAPTER_PATH = (
    "/content/drive/MyDrive/OCR_Project/"
    "CurvedIngredientNet_Final_Model_188_453_352/"
    "final_adapter"
)
```

Update the path if you are using a different saved adapter.

### Step 5 — Install Dependencies

Run the dependency installation cell.

### Step 6 — Upload Packaging Images

Run the image-upload cell and select one or more packaging photographs.

### Step 7 — Execute the Pipeline

Run the notebook cells sequentially.

The pipeline performs:

1. Image preprocessing.
2. OCR text detection and recognition.
3. Fine-tuned VLM loading.
4. Multimodal ingredient extraction.
5. Result visualization.
6. JSON generation.

### Step 8 — Download Results

The final cell downloads:

```text
CurvedIngredientNet_Results.json
```

The file contains the extracted ingredient declarations for all processed images.

---

## 23. Repository Structure

The recommended GitHub repository structure is:

```text
VLM-Finetuned-Pipeline/
│
├── README.md
│
├── IngrediVision.ipynb
│
└── assets/
    │
    ├── IngrediVision Pipeline Architecture.png
    ├── INGREDIVISION OVERALL SYSTEM ARCHITECTURE.png
    ├── InternVL3.5-1B VISION-LANGUAGE MODEL ARCHITECTURE.png
    ├── QLRA 4-BIT QUANTIZATION + LOW-RANK ADAPTATION.png
    ├── LORA ADAPTER INJECTION MATHEMATICAL WORKING AND TARGET MODULES.png
    ├── MULTI-STAGE FINE-TUNING OF INTERNVL3.5-1B.png
    ├── DATASET PREPARATION FOR CONTINUED FINE-TUNING.png
    ├── MULTIMODAL TRAINING INPUT AND OUTPUT FORMAT.png
    ├── LOSS MASKING IN MULTIMODAL SUPERVISED FINE-TUNING.png
    └── CONTINUED FINE-TUNING PYTORCH TRAINING WORKFLOW.png
```

The image paths in this README assume these filenames and the `.png` extension.

---

## 24. Dataset and Model Availability

### 24.1 Dataset Availability

The ingredient-labelled packaging dataset used for fine-tuning is maintained separately and is not included in this repository.

The training data consists of product packaging images with their corresponding ingredient transcription annotations.

The continued-training dataset was audited using matching image and JSON filenames.

### 24.2 Model Availability

The pretrained base model is available from Hugging Face:

[OpenGVLab/InternVL3_5-1B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF)

The LoRA adapter is stored separately in Google Drive.

The repository does not include the complete pretrained model weights or the adapter weights unless they are separately published.

Users must obtain the required adapter and configure its path before running the VLM inference stage.

### 24.3 Files Excluded from GitHub

The following files should remain outside the public repository unless explicitly intended for release:

- Raw training images.
- Annotation JSON files.
- Private datasets.
- Full model checkpoints.
- LoRA adapter weights unless separately hosted.
- Google Drive credentials.
- Authentication tokens.
- Temporary processing files.

---

## 25. Limitations and Future Improvements

Although IngrediVision combines OCR and multimodal visual understanding, several areas can be improved.

### 25.1 Curved and Distorted Text

Strongly curved or perspective-distorted labels can still affect both OCR recognition and VLM interpretation.

Potential improvement: perspective correction and geometric text rectification.

### 25.2 Low-Resolution Images

Very small or blurred ingredient declarations may contain insufficient visual information.

Potential improvement: super-resolution and adaptive image enhancement.

### 25.3 OCR Recognition Errors

PaddleOCR may still produce incorrect or incomplete text.

Potential improvement: confidence-aware OCR filtering and improved localized text recognition.

### 25.4 Multimodal Hallucination

A VLM may occasionally infer or generate text that is not clearly present in the image.

Potential improvement: stricter output constraints, evidence-based verification, and region-level consistency checks.

### 25.5 Ingredient Structure

The current extraction workflow focuses on producing ingredient text.

Potential improvement: structured extraction into individual ingredients, sub-ingredients, quantities, percentages, and additive categories.

### 25.6 Evaluation

Future evaluation can include:

- Character Error Rate (CER).
- Word Error Rate (WER).
- Precision.
- Recall.
- F1-score.
- Exact transcription accuracy.

These metrics can be used to compare OCR-only extraction with the hybrid OCR–VLM pipeline.

---

## 26. References

1. **PaddleOCR:** https://github.com/PaddlePaddle/PaddleOCR
2. **PaddlePaddle:** https://github.com/PaddlePaddle/Paddle
3. **InternVL:** https://github.com/OpenGVLab/InternVL
4. **InternVL3.5-1B Hugging Face:** https://huggingface.co/OpenGVLab/InternVL3_5-1B-HF
5. **Hugging Face Transformers:** https://github.com/huggingface/transformers
6. **PEFT:** https://github.com/huggingface/peft
7. **BitsAndBytes:** https://github.com/bitsandbytes-foundation/bitsandbytes
8. **OpenCV:** https://github.com/opencv/opencv
9. **LoRA Paper — Low-Rank Adaptation of Large Language Models:** https://arxiv.org/abs/2106.09685
10. **QLoRA Paper — Efficient Finetuning of Quantized LLMs:** https://arxiv.org/abs/2305.14314

---

## About the Project

**IngrediVision** is a domain-adapted multimodal ingredient extraction system that combines classical image processing, localized OCR, and parameter-efficient fine-tuning of a Vision-Language Model.

The project explores the integration of deterministic text detection and recognition with context-aware multimodal understanding to extract ingredient declarations from challenging real-world packaging images.

**Author:** Aayush Meel

B.Tech — Electronics and Communication Engineering  
Central University of Karnataka

**GitHub Repository:**  
https://github.com/AAYUSH-MEEL/VLM-Finetuned-Pipeline
