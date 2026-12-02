# RE-SHARP — AI-Powered Image Super-Resolution

> Restore • Enhance • Upscale — a deep-learning image super-resolution application built with PyTorch and Streamlit.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-ee4c2c)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-ff4b4b)](https://streamlit.io/)

**RE-SHARP** is a web application that takes a low-resolution or slightly degraded image and generates a larger, visually enhanced reconstruction using pretrained **Real-ESRGAN** models. Users can compare the original image with the AI output, inspect a bicubic baseline, review image details, and download the enhanced result.

> **Important:** RE-SHARP runs pretrained model inference. It does not train Real-ESRGAN from scratch, and its output is an estimated reconstruction—not a recovery of the exact original scene or details.

---

## Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Model Weights](#model-weights)
- [Using the Application](#using-the-application)
- [Evaluation and Metrics](#evaluation-and-metrics)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Documentation](#documentation)
- [Credits and References](#credits-and-references)
- [License](#license)
- [Author](#author)

## Project Overview

### Problem

When a small or compressed image is enlarged, it can look blurry, blocky, or soft. Traditional interpolation methods such as bicubic resizing calculate new pixel values from nearby pixels. They do not use learned image priors to estimate high-frequency details.

### Objective

The objective of RE-SHARP is to provide an easy-to-use application that:

1. Accepts an image from the user or a built-in demo.
2. Validates and preprocesses the image.
3. Applies a pretrained CNN-based super-resolution model at 2× or 4×.
4. Presents the output alongside the original and a bicubic comparison.
5. Provides meaningful image information and reference-based metrics where a valid reference exists.
6. Allows the enhanced image to be downloaded.

## Features

- **Image upload:** JPG, JPEG, JFIF, PNG, and WEBP inputs, with validation and a 25 MB upload limit.
- **Built-in demo images:** Three locally generated demo examples.
- **2× and 4× upscaling:** Choose the available pretrained Real-ESRGAN model from the sidebar.
- **Before/after comparison:** View the original and enhanced images side by side or use the interactive comparison slider.
- **Bicubic vs. AI comparison:** Compare traditional bicubic upscaling with the deep-learning result and zoom into the same image region.
- **Image information:** View dimensions, aspect ratio, format, file size, scale factor, and processing time.
- **Download:** Save the enhanced image; choose automatic output format or PNG.
- **CPU-aware processing:** Large inputs are capped to a scale-specific processing size and processed in tiles to help manage memory.
- **Progress and error feedback:** Model download and inference progress are displayed, with user-facing handling for common failures.
- **Controlled experiment:** Create a low-resolution input from a selected image and compare reconstructions against the known source image.

## How It Works

### Application workflow

```text
                 User
                  |
                  v
             Upload Image
                  |
                  v
       Validation and Preprocessing
    (format, size, EXIF, RGB conversion)
                  |
                  v
         CPU-friendly size handling
            and image tiling
                  |
                  v
       Pretrained Real-ESRGAN CNN
               (RRDBNet)
                  |
                  v
           Enhanced Image
             /        \
            v          v
      Visualization   Download
      - Side by side  - PNG/JPEG
      - Before/after
      - Bicubic vs AI
      - Details/metrics
```

### Model architecture

The project uses the RRDBNet generator architecture associated with Real-ESRGAN. At a high level, the network performs feature extraction, feature refinement through Residual-in-Residual Dense Blocks (RRDBs), upsampling, and image reconstruction.

```text
Input Image
    |
    v
Initial Convolution
    |
    v
23 RRDB Blocks
    |
    v
Body Convolution + Skip Connection
    |
    v
Upsampling and Convolution
    |
    v
Reconstruction Layers
    |
    v
High-Resolution Output
```

The application uses the pretrained `x2plus` and `x4plus` weights. The model is loaded for inference; no training step is performed when the application runs.

### Bicubic interpolation and deep-learning super-resolution

- **Bicubic interpolation** estimates new pixels using a fixed mathematical interpolation method.
- **Deep-learning super-resolution** uses patterns learned during model training to estimate plausible high-resolution details.
- AI output is not guaranteed to look better for every image. It can sometimes over-sharpen or introduce artifacts, so the application provides a direct visual comparison.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Neural-network model inference |
| Real-ESRGAN / RRDBNet | Pretrained image super-resolution model |
| Streamlit | Interactive web interface |
| Pillow | Image loading, conversion, and resizing |
| NumPy | Image and metric calculations |
| pandas | Tabular presentation of image information and metrics |

The project contains a PyTorch implementation of the RRDBNet architecture and loads the corresponding published pretrained weights.

## Project Structure

```text
re_sharp/
├── app.py
├── requirements.txt
├── README.md
├── DEMO_GUIDE.md
├── PRESENTATION_CONTENT.md
├── VIVA_QUESTIONS.md
├── check_setup.py
├── download_weights.py
├── make_demo_images.py
├── .gitignore
├── .streamlit/
│   └── config.toml
├── models/
│   ├── __init__.py
│   ├── rrdbnet.py
│   └── model_manager.py
├── utils/
│   ├── __init__.py
│   ├── image_utils.py
│   ├── super_resolution.py
│   ├── metrics.py
│   └── demo_images.py
├── assets/
│   └── demo_images/
├── weights/
│   └── .gitkeep
└── outputs/
    └── .gitkeep
```

- `app.py` — Streamlit application and user interface.
- `models/` — RRDBNet architecture and model-weight loading.
- `utils/` — image validation, super-resolution processing, demo generation, and metric calculations.
- `assets/demo_images/` — built-in demo inputs and reference images.
- `weights/` — model weights downloaded when required; weight files are excluded from Git.
- `outputs/` — generated enhanced images; output files are excluded from Git.
- `check_setup.py` — checks imports and runs a small model-inference test.
- `download_weights.py` — downloads model weights before running the app.
- `DEMO_GUIDE.md` — setup, demonstration steps, and troubleshooting.
- `PRESENTATION_CONTENT.md` — presentation outline and speaker notes.
- `VIVA_QUESTIONS.md` — project viva questions and answers.

## Getting Started

### Prerequisites

- Python **3.10–3.12** is recommended by the included demo guide.
- pip (Python package installer).
- Internet access for the first model-weight download.
- A CPU is sufficient for inference. A compatible CUDA-enabled PyTorch installation can be used when available.

> The exact installation of PyTorch can vary by operating system and CUDA setup. The commands below install the dependencies declared by this repository; consult the [official PyTorch installation selector](https://pytorch.org/get-started/locally/) if you need a specific GPU/CUDA build.

### 1. Clone the repository

After creating a GitHub repository named `re-sharp` under the GitHub account `Shree0226`, run:

```bash
git clone https://github.com/Shree0226/re-sharp.git
cd re-sharp
```

If you choose a different repository name, replace the URL and folder name accordingly.

### 2. Create and activate a virtual environment

**Windows (Command Prompt):**

```bat
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Download model weights (optional, recommended)

The application can download the selected model weights when they are first needed. To download the 2× model in advance:

```bash
python download_weights.py 2
```

To download both 2× and 4× weights:

```bash
python download_weights.py
```

Each weight file is approximately 67 MB. The downloaded `.pth` files are stored in `weights/` and are intentionally not committed to this repository.

### 5. Run the setup check

```bash
python check_setup.py
```

The script checks the required imports, prepares a demo image, loads the 2× model, and runs a small inference test. A successful run ends with `ALL GOOD`.

### 6. Launch the application

```bash
streamlit run app.py
```

Open the local address printed by Streamlit. By default, it is:

```text
http://localhost:8501
```

## Model Weights

RE-SHARP uses the following published Real-ESRGAN model weights:

| Scale | Weight file | Official release |
|---|---|---|
| 2× | `RealESRGAN_x2plus.pth` | [Download](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth) |
| 4× | `RealESRGAN_x4plus.pth` | [Download](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) |

If automatic downloading is blocked by a firewall or network restriction, download the required file from its official release link and place it in the project's `weights/` directory using the exact filename shown above.

The pretrained weights are not included in this Git repository because of their size. Refer to the upstream Real-ESRGAN project for the applicable model and weight licensing terms.

## Using the Application

1. Start the app with `streamlit run app.py`.
2. Upload a supported image, or select one of the built-in demo images.
3. Select the 2× or 4× upscaling factor in the sidebar.
4. Review the original image and its information.
5. Select **Enhance Image** and wait for processing to finish.
6. Review the output using the side-by-side, before/after slider, and bicubic-vs-AI tabs.
7. Inspect image details and metrics where available.
8. Download the enhanced image using the download button.
9. Select **Process another image** to start again.

### Input and processing notes

- Supported upload formats: JPG, JPEG, JFIF, PNG, and WEBP.
- Maximum upload size: 25 MB.
- For CPU processing, the app caps the longest image side at **800 px for 2×** and **320 px for 4×**. If an image exceeds the selected limit, it is resized before inference and the app displays a warning.
- Processing time depends on image dimensions, selected scale, hardware, and available memory. CPU inference can take longer for larger images.

## Evaluation and Metrics

The application reports **PSNR** (Peak Signal-to-Noise Ratio) and **SSIM** (Structural Similarity Index) only when a valid high-resolution reference image is available.

These are full-reference metrics: they compare an output with a known reference. For an arbitrary uploaded photograph, the true high-resolution original is generally unavailable, so reporting PSNR or SSIM for that image would not be meaningful.

The app supports metric calculation in two controlled cases:

1. Built-in demo images that include corresponding high-resolution references.
2. The controlled experiment tab, which starts with an image treated as ground truth, creates a lower-resolution input, reconstructs it, and compares the results with the original reference.

PSNR and SSIM measure similarity to the reference; they do not fully represent perceived sharpness or visual quality. A visually sharper result may not always achieve a higher score.

## Limitations

- The model estimates plausible high-resolution details; it does not recover the exact original information lost during image degradation.
- Extremely blurry, tiny, or heavily damaged images may not be restored successfully.
- Results depend on image content. The model may introduce artifacts, over-sharpening, or plausible but inaccurate details.
- The project uses pretrained weights; it does not train or fine-tune the model.
- CPU processing can be slow, particularly at 4× or with larger images.
- This is an educational prototype, not a professional, forensic, medical, or legal restoration system.

## Future Improvements

Possible future enhancements include:

- GPU-focused performance improvements and batch processing.
- Face-specific enhancement, denoising, and deblurring options.
- Video super-resolution.
- Fine-tuning for specific domains such as documents, satellite imagery, or medical research datasets.
- Additional perceptual evaluation metrics such as LPIPS.
- In-app comparison of models such as SRCNN, EDSR, or SwinIR.

## Documentation

Additional project material is available in the repository:

- **[Demo and Troubleshooting Guide](DEMO_GUIDE.md)** — environment setup, a suggested demonstration flow, and common fixes.
- **[Presentation Content](PRESENTATION_CONTENT.md)** — six-slide project presentation outline.
- **[Viva Questions and Answers](VIVA_QUESTIONS.md)** — 25 short project questions and answers.

## Screenshots

The following screenshots were captured from the running RE-SHARP Streamlit application.

### Application interface

![RE-SHARP application upload screen](assets/screenshots/application-interface.png)

### Before-and-after comparison

The interactive slider lets users compare the original image with the AI-enhanced result.

![RE-SHARP before and after slider](assets/screenshots/before-after-slider.png)

### Bicubic interpolation vs. AI super-resolution

This comparison places conventional bicubic upscaling beside the Real-ESRGAN output.

![Bicubic upscaling compared with AI super-resolution](assets/screenshots/bicubic-vs-ai.png)

## Credits and References

This project uses the Real-ESRGAN approach and published pretrained weights.

- Wang et al., **“Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data”** (2021).
- [Official Real-ESRGAN GitHub repository](https://github.com/xinntao/Real-ESRGAN)
- [Official Real-ESRGAN releases and pretrained weights](https://github.com/xinntao/Real-ESRGAN/releases)
- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
- [Streamlit documentation](https://docs.streamlit.io/)

Please retain the upstream attribution and comply with the license terms that apply to the Real-ESRGAN implementation and pretrained weights.

## License and Third-Party Notices

### RE-SHARP original work

Copyright (c) 2026 Shreeraksha R. All rights reserved.

The original application code, interface, documentation, and project-specific material in RE-SHARP are authored for this project by Shreeraksha R, except for the third-party components identified below. No separate licence is granted to copy, modify, redistribute, or use the original RE-SHARP material. Public visibility of this repository allows inspection and evaluation; it does not by itself grant reuse rights.

### Real-ESRGAN

RE-SHARP uses the Real-ESRGAN RRDBNet architecture and the official pretrained `RealESRGAN_x2plus.pth` and `RealESRGAN_x4plus.pth` model weights. Real-ESRGAN is developed by Xintao Wang and contributors and its upstream repository is distributed under the **BSD 3-Clause License**.

The upstream copyright notice, licence conditions, and disclaimer are reproduced in [`THIRD_PARTY_LICENSES/REAL-ESRGAN-BSD-3-CLAUSE.txt`](THIRD_PARTY_LICENSES/REAL-ESRGAN-BSD-3-CLAUSE.txt). The pretrained weight files are downloaded from the [official Real-ESRGAN releases](https://github.com/xinntao/Real-ESRGAN/releases) at runtime and are not included in this repository.

### Other dependencies

PyTorch, Streamlit, Pillow, NumPy, pandas, and other third-party packages remain subject to their respective authors' licences. This project does not claim ownership of those packages or grant rights beyond the terms of their respective licences.

## Author

**Shree0226**

- GitHub: [@Shree0226](https://github.com/Shree0226)

---

If you find this project useful, consider giving the repository a ⭐ on GitHub.
