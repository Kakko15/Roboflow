from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
from ultralytics import YOLO
import base64
import requests

app = Flask(__name__)

# Load your winning custom YOLO model
model = YOLO('best.pt')

# Generator function for the live webcam feed
def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Run YOLO inference with a 50% confidence threshold to filter noise
            results = model(frame, conf=0.50)
            annotated_frame = results[0].plot()
            
            # Encode frame to JPEG for the web stream
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()
            
            # Yield the frame to the browser
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    cap.release()

# Route 1: Load the ultra-premium Google Material Landing Page first
@app.route('/')
def landing():
    return render_template('landing.html')

# Route 2: The actual AI workspace (your main interface)
@app.route('/app')
def main_app():
    return render_template('index.html')

# Route 3: Stream the live video feed to the UI
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Route 4: Handle static image uploads OR image URLs via JavaScript
@app.route('/upload', methods=['POST'])
def upload_file():
    img = None
    
    # 1. Check if the user pasted a URL
    image_url = request.form.get('url')
    if image_url:
        try:
            # Fetch the image from the internet
            response = requests.get(image_url, stream=True)
            response.raise_for_status()
            img_array = np.asarray(bytearray(response.read()), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            return jsonify({'error': 'Failed to fetch image from URL. Make sure it is a direct image link.'})
            
    # 2. If no URL, check if the user uploaded a file
    elif 'file' in request.files and request.files['file'].filename != '':
        file = request.files['file']
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
    else:
        return jsonify({'error': 'No file or URL provided'})

    # 3. Process the image if we successfully loaded it
    if img is not None:
        results = model(img, conf=0.50)
        annotated_img = results[0].plot()
        
        # Encode back to base64 so JavaScript can display it instantly without refreshing
        _, buffer = cv2.imencode('.jpg', annotated_img)
        encoded_img = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({'image': 'data:image/jpeg;base64,' + encoded_img})
    else:
        return jsonify({'error': 'Invalid image format.'})

if __name__ == '__main__':
    # Run the Flask server
    app.run(debug=True)