# Medical Image Analysis Platform

Full-stack clinical image classification and diagnostic reporting system developed as a final-year BSc Computer Science project. The platform pairs **PyTorch** convolutional and spatial-attention architectures (`BrainFocusedModel` / `EfficientNet-B0` with `AttentionGate` blocks and `ResNet-18`) and **Grad-CAM** visual explanations with a **Django REST Framework** API and a **Next.js 15 / React 19** web interface.

## Tech Stack

- **Machine Learning & Vision:** PyTorch (`torch`, `torchvision`), custom **`BrainFocusedModel`** (`EfficientNet-B0` backbone with dual multi-scale spatial **`AttentionGate`** blocks and single-channel grayscale adaptation), `ResNet-18` transfer learning, ROI brain-mask preprocessing & hook-based **Grad-CAM** activation mapping, OpenCV (`COLORMAP_JET` overlay), Pillow, scikit-learn
- **Backend API:** Python, Django 5.1, Django REST Framework, `SimpleJWT` authentication, Fernet symmetric field encryption (`cryptography`) for patient medical history
- **Frontend:** Next.js 15, React 19, TypeScript, Tailwind CSS, Radix UI, Ant Design, Recharts, client PDF report generation (`@react-pdf/renderer`, `jsPDF`)
- **Testing:** `pytest`, `pytest-django`, `pytest-cov` (unit, API endpoint, image pipeline, and concurrent request suites)

## Repository Layout

```text
.
├── Backend/
│   ├── .env.example                      # Environment variable template
│   ├── manage.py
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── medical_detector/                 # Django project configuration, CORS, logging, routing
│   └── api/
│       ├── models.py                     # CustomUser, Patient, Analysis, Disease, TrainingClass, TrainingImage
│       ├── ml/                           # AttentionGate + BrainFocusedModel, ROI masking, training & evaluation plots
│       ├── ml_utils.py                   # Dataset loader, augmentations, ResNet-18 training loop, LR scheduling
│       ├── views.py                      # DRF ViewSets, inference endpoints, Grad-CAM hooks, model upload
│       ├── utils.py                      # Image preprocessing, heatmap overlay, optional LLM/email helpers
│       ├── serializers.py                # Request/response validation and user registration serializers
│       ├── utilities/encryption.py       # Fernet field-level encryption for Patient.medical_history
│       └── tests/                        # API, authentication, inference, and concurrency test suites
└── frontend/
    ├── package.json
    └── src/                              # Next.js 15 application views, charts, and PDF export components
```

## Core Architecture

1. **Attention-Gated Vision Architecture (`api/ml/models.py`, `api/ml/preprocessing.py`):**
   - `BrainFocusedModel` adapts `EfficientNet-B0` for single-channel grayscale diagnostic scans (`Conv2d(1, 32, ...)`), attaching two spatial **`AttentionGate`** modules across intermediate feature stages (`features[4]` at 112 channels and `features[6]` at 192 channels) gated by the 1280-channel bottleneck representation, concatenating multi-scale pooled descriptors (`1280 + 112 + 192`) into the classification head (`AdamW`, `BCEWithLogitsLoss`).
   - Preprocessing isolates cranial ROI masks (`create_brain_mask`) and computes masked Grad-CAM maps (`generate_masked_gradcam`) to suppress background artifacts outside the anatomical region.
2. **Inference & Hook-Based Grad-CAM Explainability (`api/views.py`, `api/utils.py`):**
   - Uploaded diagnostic scans are normalized (`224x224`) and evaluated against task-specific PyTorch checkpoints (`EfficientNet-B0` for brain tumor and chest/cancer modalities; `ResNet-18` for binary classification).
   - Forward and backward hooks on the final convolutional block capture activation maps and class-specific gradients during backpropagation, pooling channel weights to produce an OpenCV `COLORMAP_JET` localization overlay returned alongside softmax confidence scores.
3. **Evaluation Benchmarks & Reference Datasets:**
   - Validated against public medical imaging benchmarks including the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) (97.5% validation accuracy) and [Chest CT-Scan Images Dataset](https://www.kaggle.com/datasets/mohamedhanyyy/chest-ctscan-images) (94.3% validation accuracy).
   - Training convergence curves and confusion matrix evaluations are available under `Backend/api/ml/plots/` and `Backend/api/ml/analysis/`.
4. **Data Privacy & Optional Integrations:**
   - Patient `medical_history` text is encrypted at rest using Fernet (`FIELD_ENCRYPTION_KEY` or locally generated key file excluded from version control).
   - Optional narrative staging summaries (`OPENAI_API_KEY`) and email delivery (`SENDGRID_API_KEY`) are loaded strictly from environment variables and fail gracefully when unconfigured.

## Local Setup

### 1. Backend (Django + PyTorch)

```bash
cd Backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
python manage.py migrate
python manage.py runserver
```

### 2. Frontend (Next.js)

```bash
cd frontend
npm install
npm run dev
```

The web client runs at `http://localhost:3000` against the Django API at `http://127.0.0.1:8000`.

### 3. Running Tests

```bash
cd Backend
pytest
```

## Key API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/register/` | Register user account |
| `POST` | `/api/token/` | Obtain JWT access and refresh pair |
| `GET, POST` | `/api/patients/` | List or create patient records |
| `GET, POST` | `/api/analyses/` | Run diagnostic image inference + Grad-CAM overlay |
| `PATCH, POST, DELETE` | `/api/analyses/<uuid>/notes/` | Manage clinical notes on an analysis |
| `GET, POST` | `/api/diseases/` | Register supported diagnostic modalities |
| `POST` | `/api/diseases/<id>/upload-model/` | Upload trained `.pth` model weights |
| `POST` | `/api/analyses/<id>/explanation-and-staging/` | Generate optional report summary (requires `OPENAI_API_KEY`) |

> **Disclaimer:** Academic research prototype developed for undergraduate Computer Science evaluation; not certified for clinical diagnosis.
