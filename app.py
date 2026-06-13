from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2
import json
import os
import shutil
import glob
import zipfile
from datetime import datetime

app = Flask(__name__)


UPLOAD_FOLDER        = 'uploads'
RESULT_FOLDER        = 'static/results'
DATASET_IMAGE_FOLDER = 'dataset/images'
DATASET_LABEL_FOLDER = 'dataset/labels'
HISTORY_FILE         = 'dataset/history.txt'
TRAINING_DATA_FOLDER = 'training_data'
MODEL_FOLDER         = 'models'
VERSION_FILE         = 'models/version_history.txt'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER



CONFIDENCE_THRESHOLD = 0.50   
PREDICT_THRESHOLD    = 0.25   
NMS_IOU_THRESHOLD    = 0.45  

for folder in [UPLOAD_FOLDER, RESULT_FOLDER, DATASET_IMAGE_FOLDER,
               DATASET_LABEL_FOLDER, TRAINING_DATA_FOLDER, MODEL_FOLDER]:
    os.makedirs(folder, exist_ok=True)


LATEST_MODEL       = os.path.join(MODEL_FOLDER, 'latest.pt')
CUSTOM_TRAIN_MODEL = 'runs/detect/train-3/weights/best.pt'

if not os.path.exists(LATEST_MODEL) and os.path.exists(CUSTOM_TRAIN_MODEL):
    shutil.copyfile(CUSTOM_TRAIN_MODEL, LATEST_MODEL)

_base_model   = YOLO('yolov8n.pt')
_latest_model = YOLO(LATEST_MODEL) if os.path.exists(LATEST_MODEL) else None

def get_detection_model(model_type):
    """Return (YOLO instance, display label, warning message or None)."""
    if model_type == 'custom':
        if _latest_model is not None:
            return _latest_model, 'Custom Trained Model', None
        return _base_model, 'Base YOLOv8 (custom not found — fallback)', \
               'Custom model not found. Falling back to Base YOLOv8.'
    return _base_model, 'Base YOLOv8', None



@app.route('/')
def home():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
def dashboard():
    total_uploads     = len(glob.glob(os.path.join(UPLOAD_FOLDER, '*')))
    total_annotations = len(glob.glob(os.path.join(DATASET_LABEL_FOLDER, '*.txt')))
    total_corrections = 0
    total_reviewed    = 0
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            for line in f:
                if 'CORRECTED:' in line:  total_corrections += 1
                if any(k in line for k in ('APPROVED:', 'CORRECTED:', 'REJECTED:')):
                    total_reviewed += 1
    total_models           = len(glob.glob(os.path.join(MODEL_FOLDER, '*.pt')))
    active_model           = 'latest.pt' if os.path.exists(LATEST_MODEL) else 'yolov8n.pt (base)'
    custom_model_available = os.path.exists(LATEST_MODEL)
    dataset_size           = len(glob.glob(os.path.join(DATASET_IMAGE_FOLDER, '*')))

    latest_version = 'None'
    if os.path.exists(VERSION_FILE):
        with open(VERSION_FILE) as f:
            lines = [l.strip() for l in f if l.strip()]
        if lines:
            latest_version = lines[-1].split(' | ')[0]   

    return render_template('dashboard.html',
                           total_uploads=total_uploads,
                           total_annotations=total_annotations,
                           total_corrections=total_corrections,
                           total_reviewed=total_reviewed,
                           total_models=total_models,
                           dataset_size=dataset_size,
                           active_model=active_model,
                           custom_model_available=custom_model_available,
                           latest_version=latest_version)


@app.route('/upload')
def upload_page():
    custom_model_available = os.path.exists(LATEST_MODEL)
    return render_template('upload.html', custom_model_available=custom_model_available)


@app.route('/upload', methods=['POST'])
def upload_file():
    file = request.files['file']

    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        model_type = request.form.get('model_type', 'base')
        selected_model, active_model_label, model_warning = get_detection_model(model_type)

       
        results = selected_model.predict(
            source=filepath,
            save=False,
            conf=PREDICT_THRESHOLD,
            iou=NMS_IOU_THRESHOLD
        )

        base_name        = os.path.splitext(file.filename)[0]
        result_filename  = base_name + '.jpg'

        annotated        = results[0].plot()
        saved_result_path = os.path.join(RESULT_FOLDER, result_filename)
        cv2.imwrite(saved_result_path, annotated)

        original_bgr = cv2.imread(filepath)

        if original_bgr is None:
            original_bgr = results[0].orig_img

        if original_bgr is None:
            raise Exception("Image decoding failed for uploaded file")
        original_result_path = os.path.join(RESULT_FOLDER, 'orig_' + result_filename)
        cv2.imwrite(original_result_path, original_bgr)

        all_detections = []
        for box in results[0].boxes:
            class_id   = int(box.cls[0])
            class_name = selected_model.names[class_id]
            confidence = float(box.conf[0])
            all_detections.append({
                'label':      class_name,
                'confidence': round(confidence, 2)
            })

        raw_total  = len(all_detections)

        detections = all_detections
        for d in detections:
            c = d['confidence']
            if c >= 0.80:
                d['quality'] = 'high'
                d['status']  = 'High Confidence'
            elif c >= 0.60:
                d['quality'] = 'medium'
                d['status']  = 'Medium Confidence'
            else:
                d['quality'] = 'review'
                d['status']  = 'Needs Human Review'

        low_conf_count = sum(1 for d in detections if d['quality'] == 'review')
        filtered_total = len([d for d in detections if d['confidence'] >= CONFIDENCE_THRESHOLD])
        avg_confidence = round(
            sum(d['confidence'] for d in detections) / raw_total, 2
        ) if raw_total > 0 else 0

        print(f'[VisionLoopAI] Model Used      : {active_model_label}')
        print(f'[VisionLoopAI] Detections Found: {raw_total}')
        print(f'[VisionLoopAI] Low Confidence  : {low_conf_count}')
        print(f'[VisionLoopAI] Result Saved To : {saved_result_path}')

        return render_template(
            'result.html',
            image_file=result_filename,
            detections=detections,
            raw_total=raw_total,
            filtered_total=filtered_total,
            low_conf_count=low_conf_count,
            avg_confidence=avg_confidence,
            active_model_label=active_model_label,
            model_warning=model_warning,
            ts=int(datetime.now().timestamp())
        )

    return 'No file selected'


# =========================
# YOLO FORMAT HELPERS
# =========================

def convert_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x_center = (x1 + x2) / 2.0 / img_w
    y_center = (y1 + y2) / 2.0 / img_h
    w        = abs(x2 - x1) / img_w
    h        = abs(y2 - y1) / img_h
    return x_center, y_center, w, h


def pixels_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """Convert pixel bbox to YOLO normalised format.
    Returns (x_center, y_center, width, height) all in [0, 1].
    Returns None if image dimensions are zero or box is invalid.
    """
    if img_w <= 0 or img_h <= 0:
        return None
    x_center = ((x1 + x2) / 2) / img_w
    y_center = ((y1 + y2) / 2) / img_h
    width    = abs(x2 - x1) / img_w
    height   = abs(y2 - y1) / img_h
    # Skip degenerate boxes
    if width <= 0 or height <= 0:
        return None
    return round(x_center, 6), round(y_center, 6), round(width, 6), round(height, 6)


def save_yolo_labels(boxes, image_path, label_path, class_id=0):
    """Write YOLO-format label file from a list of pixel bboxes.

    boxes      : list of dicts with keys label, x1, y1, x2, y2
    image_path : absolute path to the source image (used to get dimensions)
    label_path : destination .txt file path
    class_id   : integer class index (default 0 for single-class systems)

    Returns the number of annotations written, or 0 on any error.
    """
    if not boxes:
        return 0

    img = cv2.imread(image_path)
    if img is None:
        print(f'[VisionLoopAI] save_yolo_labels: cannot read image {image_path}')
        return 0

    img_h, img_w = img.shape[:2]
    written = 0

    try:
        with open(label_path, 'a') as lf:   
            for box in boxes:
                try:
                    x1 = float(box.get('x1', 0))
                    y1 = float(box.get('y1', 0))
                    x2 = float(box.get('x2', 0))
                    y2 = float(box.get('y2', 0))
                except (TypeError, ValueError):
                    continue

                coords = pixels_to_yolo(x1, y1, x2, y2, img_w, img_h)
                if coords is None:
                    continue

                xc, yc, bw, bh = coords
                lf.write(f'{class_id} {xc} {yc} {bw} {bh}\n')
                written += 1
    except OSError as e:
        print(f'[VisionLoopAI] save_yolo_labels: file write error — {e}')

    print(f'[VisionLoopAI] YOLO labels written: {written} box(es) → {label_path}')
    return written


@app.route('/save_correction', methods=['POST'])
def save_correction():
    image_file       = request.form['image_file']
    approved_labels  = request.form.getlist('approved_labels')
    rejected_labels  = request.form.getlist('rejected_labels')
    original_labels  = request.form.getlist('original_labels')
    corrected_labels = request.form.getlist('corrected_labels')
    missing_object   = request.form.get('missing_object', '')
    manual_boxes_raw = request.form.get('manual_boxes', '[]')

    source_image_path  = os.path.join(app.config['UPLOAD_FOLDER'], image_file)
    dataset_image_path = os.path.join(DATASET_IMAGE_FOLDER, image_file)
    shutil.copyfile(source_image_path, dataset_image_path)

    # ── YOLO LABEL FILE — pure YOLO format only, no text ───────────
    label_path = os.path.join(DATASET_LABEL_FOLDER,
                              os.path.splitext(image_file)[0] + '.txt')
    try:
        boxes = json.loads(manual_boxes_raw)
        img   = cv2.imread(dataset_image_path)
        if img is None:
            img = cv2.imread(source_image_path)
        img_h, img_w = img.shape[:2]

        with open(label_path, 'w') as lf:
            for box in boxes:
                x1 = float(box.get('x1', 0))
                y1 = float(box.get('y1', 0))
                x2 = float(box.get('x2', 0))
                y2 = float(box.get('y2', 0))
                x, y, w, h = convert_to_yolo(x1, y1, x2, y2, img_w, img_h)
                lf.write(f'0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n')

        print(f'[VisionLoopAI] YOLO labels written: {len(boxes)} → {label_path}')
    except Exception as e:
        print('[YOLO SAVE ERROR]', e)

    # ── HISTORY LOG — human-readable, kept in history.txt only ─────
    correction_count = sum(1 for c in corrected_labels if c.strip())
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    with open(HISTORY_FILE, 'a') as hf:
        hf.write(f'{image_file} | {timestamp} | corrections={correction_count}\n')
        for label in approved_labels:
            hf.write(f'  APPROVED: {label}\n')
        for label in rejected_labels:
            hf.write(f'  REJECTED: {label}\n')
        for orig, corr in zip(original_labels, corrected_labels):
            if corr.strip():
                hf.write(f'  CORRECTED: {orig} -> {corr.strip()}\n')
        if missing_object.strip():
            hf.write(f'  MISSING OBJECT: {missing_object.strip()}\n')

    return render_template('success.html', image_file=image_file)


@app.route('/dataset_upload')
def dataset_upload_page():
    return render_template('dataset_upload.html', message=None)

@app.route('/dataset_upload', methods=['POST'])
def dataset_upload():
    zfile = request.files.get('zipfile')

    if not zfile or not zfile.filename.endswith('.zip'):
        return render_template('dataset_upload.html',
                               message='Please upload a valid .zip file.',
                               success=False)

    safe_zip_name = secure_filename(zfile.filename)
    dest_folder   = os.path.join(TRAINING_DATA_FOLDER, os.path.splitext(safe_zip_name)[0])
    os.makedirs(dest_folder, exist_ok=True)

    zip_path = os.path.join(TRAINING_DATA_FOLDER, safe_zip_name)
    zfile.save(zip_path)

    with zipfile.ZipFile(zip_path, 'r') as z:
        dest_real = os.path.realpath(dest_folder)
        for member in z.namelist():
            member_path = os.path.realpath(os.path.join(dest_folder, member))
            if not member_path.startswith(dest_real):
                continue
            z.extract(member, dest_folder)

    os.remove(zip_path)

    extracted = glob.glob(os.path.join(dest_folder, '**', '*'), recursive=True)
    image_count = sum(1 for f in extracted if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    label_count = sum(1 for f in extracted if f.lower().endswith('.txt'))

    return render_template('dataset_upload.html',
                           message=f'Dataset extracted: {image_count} images, {label_count} label files.',
                           success=True,
                           dest=dest_folder)


@app.route('/train_model')
def train_model_page():
    datasets = [d for d in os.listdir(TRAINING_DATA_FOLDER)
                if os.path.isdir(os.path.join(TRAINING_DATA_FOLDER, d))]
    versions = []
    if os.path.exists(VERSION_FILE):
        with open(VERSION_FILE) as f:
            versions = [line.strip() for line in f if line.strip()]
    return render_template('train_model.html', datasets=datasets,
                           versions=versions, message=None)

@app.route('/train_model', methods=['POST'])
def train_model():
    dataset_name = request.form.get('dataset')
    epochs       = int(request.form.get('epochs', 10))
    dataset_path = os.path.join(TRAINING_DATA_FOLDER, dataset_name)

    yaml_candidates = glob.glob(os.path.join(dataset_path, '**', '*.yaml'), recursive=True)
    if yaml_candidates:
        yaml_path = yaml_candidates[0]
    else:
        yaml_path = os.path.join(dataset_path, 'data.yaml')
        with open(yaml_path, 'w') as f:
            f.write(f'path: {os.path.abspath(dataset_path)}\n')
            f.write('train: images\nval: images\nnc: 80\n')
            f.write('names: ' + str(list(_base_model.names.values())) + '\n')

    existing = glob.glob(os.path.join(MODEL_FOLDER, '*.pt'))
    version  = len(existing) + 1

    train_model_obj = YOLO('yolov8n.pt')
    train_model_obj.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=640,
        project=MODEL_FOLDER,
        name=f'model_v{version}',
        exist_ok=True
    )

    best_pt    = os.path.join(MODEL_FOLDER, f'model_v{version}', 'weights', 'best.pt')
    versioned  = os.path.join(MODEL_FOLDER, f'model_v{version}.pt')
    if os.path.exists(best_pt):
        shutil.copyfile(best_pt, versioned)
        
        shutil.copyfile(best_pt, os.path.join(MODEL_FOLDER, 'latest.pt'))

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(VERSION_FILE, 'a') as f:
        f.write(f'v{version} | {timestamp} | {versioned}\n')

    datasets = [d for d in os.listdir(TRAINING_DATA_FOLDER)
                if os.path.isdir(os.path.join(TRAINING_DATA_FOLDER, d))]
    versions_list = []
    if os.path.exists(VERSION_FILE):
        with open(VERSION_FILE) as f:
            versions_list = [line.strip() for line in f if line.strip()]

    return render_template('train_model.html',
                           datasets=datasets,
                           versions=versions_list,
                           message=f'Training complete. Model saved as model_v{version}.pt')


@app.route('/incremental_retrain', methods=['GET', 'POST'])
def incremental_retrain():
    """Retrain directly from human-corrected dataset/images + dataset/labels."""
    image_count = len(glob.glob(os.path.join(DATASET_IMAGE_FOLDER, '*')))
    label_count = len(glob.glob(os.path.join(DATASET_LABEL_FOLDER, '*.txt')))

    if request.method == 'GET':
        return render_template('incremental_retrain.html',
                               image_count=image_count,
                               label_count=label_count,
                               message=None)

    if image_count == 0:
        return render_template('incremental_retrain.html',
                               image_count=image_count,
                               label_count=label_count,
                               message='No annotated images found in dataset/. Upload and correct images first.')

    epochs = int(request.form.get('epochs', 5))

    yaml_path = os.path.join('dataset', 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(f"path: {os.path.abspath('dataset')}\n")
        f.write('train: images\nval: images\nnc: 80\n')
        f.write('names: ' + str(list(_base_model.names.values())) + '\n')

    existing = glob.glob(os.path.join(MODEL_FOLDER, '*.pt'))
    version  = len(existing) + 1

    base_for_retrain = LATEST_MODEL if os.path.exists(LATEST_MODEL) else 'yolov8n.pt'
    print(f'[VisionLoopAI] Incremental retrain starting from: {base_for_retrain}')

    retrain_model_obj = YOLO(base_for_retrain)
    retrain_model_obj.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=640,
        project=MODEL_FOLDER,
        name=f'incremental_v{version}',
        exist_ok=True
    )

    best_pt   = os.path.join(MODEL_FOLDER, f'incremental_v{version}', 'weights', 'best.pt')
    versioned = os.path.join(MODEL_FOLDER, f'model_v{version}.pt')
    if os.path.exists(best_pt):
        shutil.copyfile(best_pt, versioned)

        shutil.copyfile(best_pt, os.path.join(MODEL_FOLDER, 'latest.pt'))

    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(VERSION_FILE, 'a') as f:
        f.write(f'v{version} | {timestamp} | {versioned}\n')

    return render_template('incremental_retrain.html',
                           image_count=image_count,
                           label_count=label_count,
                           message=f'Incremental training complete. Saved as model_v{version}.pt')


@app.route('/history')
def history():
    entries = []
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(' | ')
                entries.append({
                    'image':       parts[0] if len(parts) > 0 else '',
                    'timestamp':   parts[1] if len(parts) > 1 else '',
                    'corrections': parts[2] if len(parts) > 2 else ''
                })
    entries.reverse()   # newest first
    return render_template('history.html', entries=entries)


@app.route('/retrain')
def retrain():
    return render_template('retrain.html')

if __name__ == '__main__':
    app.run(debug=True)
