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

