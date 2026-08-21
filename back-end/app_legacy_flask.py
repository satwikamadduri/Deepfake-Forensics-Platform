from flask import Flask, request, jsonify, render_template
import cv2
import os
import numpy as np
import tensorflow as tf

app = Flask(__name__)

# Load the SavedModel once globally
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "my_model_mini")
model = tf.saved_model.load(MODEL_DIR)
model_fn = model.signatures["serving_default"]

# Load Haar cascade once
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

@app.route('/')
def index():
    return render_template('detect.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    if file:
        uploads_dir = os.path.join(BASE_DIR, 'uploads')
        os.makedirs(uploads_dir, exist_ok=True)
        video_path = os.path.join(uploads_dir, file.filename)
        file.save(video_path)

        try:
            prediction = predict_video(video_path)
            return jsonify({'prediction': prediction})
        finally:
            try:
                if os.path.exists(video_path):
                    os.remove(video_path)  # Clean up uploaded video after processing
            except Exception:
                pass

def crop_faces(frame):
    # Convert frame to grayscale for Haar cascade
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    cropped_faces = []
    for (x, y, w, h) in faces:
        face = frame[y:y+h, x:x+w]
        # Crucial: Convert OpenCV BGR to RGB (matching model training color space)
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        cropped_faces.append(face_rgb)

    return cropped_faces

def extract_frames(video_path, max_frames=30):
    cap = cv2.VideoCapture(video_path)
    frames = []
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            return frames

        # Evenly sample up to max_frames across the entire video duration
        step = max(1, frame_count // max_frames)
        sampled_indices = list(range(0, frame_count, step))[:max_frames]

        for idx in sampled_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            # Crop faces and convert to RGB
            cropped_faces = crop_faces(frame)

            # Resize cropped faces to model's expected 128x128 input
            for face in cropped_faces:
                if face.shape[0] > 0 and face.shape[1] > 0:
                    resized_face = cv2.resize(face, (128, 128))
                    frames.append(resized_face)
    finally:
        cap.release()

    return frames

def predict_video(video_path):
    # Extract evenly sampled face frames
    frames = extract_frames(video_path, max_frames=30)

    if len(frames) == 0:
        return "No faces detected in the video."

    # Convert frames to numpy array and normalize pixel values (0.0 to 1.0)
    frames_array = np.array(frames, dtype=np.float32) / 255.0
    input_tensor = tf.convert_to_tensor(frames_array, dtype=tf.float32)

    # Inference using globally loaded model signature
    predictions = model_fn(input_tensor)["output_0"]

    # Calculate average prediction across frames
    average_prediction = float(tf.reduce_mean(predictions).numpy())

    # Determine if video is fake or real (Class 0: Deepfake, Class 1: Real)
    if average_prediction <= 0.5:
        confidence = (1.0 - average_prediction) * 100.0
        return f"Deepfake (Confidence: {confidence:.2f}%)"
    else:
        confidence = average_prediction * 100.0
        return f"Real (Confidence: {confidence:.2f}%)"

if __name__ == '__main__':
    os.makedirs(os.path.join(BASE_DIR, 'uploads'), exist_ok=True)
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)

