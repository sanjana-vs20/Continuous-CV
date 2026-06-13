# VisionLoopAI — Continuous Computer Vision Training Platform MVP

## Overview
A Flask + YOLOv8 web application that enables continuous learning for computer vision models through human-in-the-loop feedback.

## Features Implemented

### 1. **Manual Bounding Box Annotation**
- Interactive canvas on result page (`result.html`)
- Click and drag to draw bounding boxes directly on the image
- Label each box with custom text
- Supports multiple boxes per image
- Stores bbox coordinates as `MANUAL_BOX: label | x1=... y1=... x2=... y2=...`
- JavaScript logic in `static/js/bbox.js`

### 2. **Improved Human Correction Workflow**
- Each detection now includes an `original_labels` hidden input
- Corrected labels stored as structured pair: `CORRECTED: original -> corrected`
- Easy to trace what was changed
- Format: `CORRECTED: car -> truck`

### 3. **Active Learning**
- Confidence threshold: 0.50
- Low-confidence detections show red badge: "⚠ Needs Human Review"
- High-confidence detections show green badge: "✓ High Confidence Detection"

### 4. **Dataset Upload Module**
- New route: `/dataset_upload`
- Upload ZIP files containing images + labels
- Extracts into `training_data/`
- Validates file count (images vs labels)
- Template: `dataset_upload.html`

### 5. **Model Training Page**
- New route: `/train_model`
- Select from uploaded datasets
- Configure epoch count
- Triggers YOLOv8 training using `model.train()`
- Saves trained checkpoints in `models/model_v{N}.pt`
- Template: `train_model.html`

### 6. **Model Version Tracking**
- File: `models/version_history.txt`
- Format: `v{N} | YYYY-MM-DD HH:MM:SS | path/to/model.pt`
- Displayed in a table on train_model.html

### 7. **Dataset Tracking**
- File: `dataset/history.txt`
- Format: `image.jpg | YYYY-MM-DD HH:MM:SS | corrections=N`
- Logs every annotation save with timestamp and correction count

### 8. **Dashboard**
- New route: `/dashboard` (now the home)
- Shows 4 key stats:
  - Total uploaded images
  - Total annotation files
  - Total corrections
  - Total trained models
- 4 action cards linking to all features
- Template: `dashboard.html`

### 9. **Existing Features Preserved**
✅ Upload image  
✅ YOLO detection with confidence scores  
✅ Annotated image display (bounding boxes)  
✅ Human correction form  
✅ Dataset saving into `dataset/images` and `dataset/labels`  
✅ Success page feedback  
✅ Workflow explanation page  

## File Structure

```
VisionLoopAI/
├── app.py                           ← Main Flask app (ALL routes)
├── templates/
│   ├── dashboard.html               ← NEW: Main dashboard
│   ├── result.html                  ← UPDATED: Canvas bbox drawing
│   ├── dataset_upload.html          ← NEW: ZIP dataset upload
│   ├── train_model.html             ← NEW: Training trigger
│   ├── upload.html                  ← Updated navbar
│   ├── success.html                 ← Updated navbar
│   ├── retrain.html                 ← Updated navbar
│   └── index.html                   ← Redirects to /dashboard
├── static/
│   ├── css/
│   │   └── style.css                ← APPENDED: Canvas, tables, alerts
│   ├── js/
│   │   └── bbox.js                  ← NEW: Bounding box canvas drawing
│   └── results/
│       ├── {image}.jpg              ← Annotated YOLO output
│       └── orig_{image}.jpg         ← Original (for canvas drawing)
├── uploads/                         ← User uploads
├── dataset/
│   ├── images/                      ← Saved dataset images
│   ├── labels/                      ← Annotation files
│   └── history.txt                  ← NEW: Dataset log
├── training_data/                   ← NEW: Extracted ZIP datasets
├── models/                          ← NEW: Trained model checkpoints
│   └── version_history.txt          ← NEW: Model version log
└── yolov8n.pt                       ← Base pretrained model
```

## How It Works

### Full Workflow:
1. **User uploads image** → `/upload` (POST)
2. **YOLO runs detection** → Saves annotated + original image
3. **Result page shows**:
   - Annotated image with YOLO boxes
   - Interactive canvas on original image for manual bbox drawing
   - Detection list with active learning badges (Needs Review / High Confidence)
   - Correction inputs (approve or replace label)
4. **User annotates** → Draws missing objects on canvas, corrects existing labels
5. **Form submitted** → `/save_correction` (POST)
   - Saves structured annotations: `APPROVED`, `CORRECTED: old -> new`, `MISSING OBJECT`, `MANUAL_BOX`
   - Logs to `dataset/history.txt`
6. **Dataset grows** → Ready for retraining

### Training Workflow:
1. **Upload dataset ZIP** → `/dataset_upload` (POST)
   - Extracts into `training_data/{name}/`
2. **Start training** → `/train_model` (POST)
   - Selects dataset + epochs
   - Runs YOLOv8 training
   - Saves `models/model_v{N}.pt`
   - Logs to `models/version_history.txt`

## Key Technologies
- **Flask** — Web framework
- **YOLOv8 (Ultralytics)** — Object detection
- **HTML5 Canvas** — Manual bbox drawing
- **Vanilla JavaScript** — No external JS frameworks
- **Plain CSS** — Clean, responsive UI

## Running the Application

```bash
# Install dependencies
pip install flask ultralytics

# Run the app
python app.py

# Open browser
http://127.0.0.1:5000
```

## Internship-Ready MVP Features
✅ No React / complex frontend  
✅ No PostgreSQL / external database  
✅ No Docker containers  
✅ Pure Flask + YOLOv8  
✅ Complete continuous learning loop  
✅ Clean, documented code  
✅ Ready for demo and extension  

---

**Status**: ✅ Complete MVP — All 10 requested features implemented without breaking existing functionality.
