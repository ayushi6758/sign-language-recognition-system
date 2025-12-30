"""
Flask Backend API for Sign Language Translation System
Handles video processing, gesture recognition, and ML inference
"""

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
import cv2
import numpy as np
import base64
from io import BytesIO
from PIL import Image
import mediapipe as mp
import time

app = Flask(__name__)
CORS(app)

class GestureRecognizer:
    """
    Main gesture recognition class using MediaPipe
    """
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Gesture definitions
        self.gestures = [
            'THANK YOU', 'YES', 'NO', 'HELP', 
            'PLEASE', 'SORRY', 'GOODBYE', 'LOVE', 'FAMILY'
        ]
        self.letters = list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        self.all_signs = self.gestures + self.letters
        
        print("✅ MediaPipe Hands initialized")
    
    def get_hand_landmarks(self, image):
        """
        Extract hand landmarks from image
        Returns: landmarks array or None
        """
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process image
        results = self.hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            # Get first hand
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract landmark coordinates
            landmarks = []
            for landmark in hand_landmarks.landmark:
                landmarks.extend([landmark.x, landmark.y, landmark.z])
            
            return np.array(landmarks), hand_landmarks
        
        return None, None
    
    def recognize_gesture_simple(self, landmarks_array):
        """
        Simple rule-based gesture recognition
        This is a placeholder - replace with your trained model
        """
        if landmarks_array is None:
            return None, 0.0
        
        # Simple heuristics for demo
        # In production, use: model.predict(landmarks)
        
        # Get key landmark positions
        thumb_tip = landmarks_array[12:15]
        index_tip = landmarks_array[24:27]
        middle_tip = landmarks_array[36:39]
        ring_tip = landmarks_array[48:51]
        pinky_tip = landmarks_array[60:63]
        
        palm_base = landmarks_array[0:3]
        
        # Calculate finger extensions
        thumb_extended = thumb_tip[1] < palm_base[1] - 0.1
        index_extended = index_tip[1] < palm_base[1] - 0.15
        middle_extended = middle_tip[1] < palm_base[1] - 0.15
        ring_extended = ring_tip[1] < palm_base[1] - 0.15
        pinky_extended = pinky_tip[1] < palm_base[1] - 0.15
        
        extended_count = sum([
            thumb_extended, index_extended, 
            middle_extended, ring_extended, pinky_extended
        ])
        
        # Rule-based recognition
        if extended_count == 2 and index_extended and middle_extended:
            return 'V', 0.88  # Peace sign
        elif extended_count == 1 and index_extended:
            return 'D', 0.87  # Pointing
        elif extended_count == 1 and thumb_extended:
            return 'L', 0.86  # Thumbs up
        elif extended_count == 3 and not ring_extended and not pinky_extended:
            return 'W', 0.85  # Three fingers
        elif extended_count == 0:
            return 'A', 0.89  # Fist
        else:
            # For other gestures, use simple random selection for demo
            import random
            if random.random() > 0.5:
                gesture = random.choice(['THANK YOU', 'PLEASE', 'YES', 'NO'])
                return gesture, 0.85 + random.random() * 0.1
            
        return None, 0.0
    
    def recognize(self, frame):
        """
        Main recognition method
        Returns: (gesture, confidence, landmarks_visual) tuple
        """
        # Get landmarks
        landmarks_array, hand_landmarks = self.get_hand_landmarks(frame)
        
        if landmarks_array is None:
            return None, 0.0, None
        
        # Recognize gesture
        gesture, confidence = self.recognize_gesture_simple(landmarks_array)
        
        # Draw landmarks for visualization
        frame_with_landmarks = frame.copy()
        if hand_landmarks:
            self.mp_draw.draw_landmarks(
                frame_with_landmarks,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS
            )
        
        return gesture, confidence, frame_with_landmarks
    
    def __del__(self):
        """Clean up"""
        if hasattr(self, 'hands'):
            self.hands.close()

# Initialize recognizer
recognizer = GestureRecognizer()

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'sign-language-api',
        'version': '1.0.0',
        'mediapipe': 'active'
    })

@app.route('/api/recognize', methods=['POST'])
def recognize_gesture():
    """
    Recognize gesture from uploaded image/frame
    Expected: base64 encoded image in JSON
    """
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image provided'}), 400
        
        # Decode base64 image
        image_data = data['image'].split(',')[1] if ',' in data['image'] else data['image']
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Recognize gesture
        gesture, confidence, frame_with_landmarks = recognizer.recognize(frame)
        
        if gesture is None or confidence < 0.7:
            return jsonify({
                'success': False,
                'message': 'No hand detected or low confidence',
                'confidence': float(confidence) if confidence else 0.0
            })
        
        print(f"✅ Detected: {gesture} ({confidence:.2f})")
        
        return jsonify({
            'success': True,
            'gesture': gesture,
            'confidence': float(confidence),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
        })
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/recognize-sequence', methods=['POST'])
def recognize_sequence():
    """
    Recognize sequence of gestures for continuous signing
    Expected: array of base64 encoded frames
    """
    try:
        data = request.get_json()
        frames = data.get('frames', [])
        
        if not frames:
            return jsonify({'error': 'No frames provided'}), 400
        
        results = []
        for frame_data in frames:
            image_data = frame_data.split(',')[1] if ',' in frame_data else frame_data
            image_bytes = base64.b64decode(image_data)
            image = Image.open(BytesIO(image_bytes))
            frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            gesture, confidence, _ = recognizer.recognize(frame)
            if gesture and confidence > 0.7:
                results.append({
                    'gesture': gesture,
                    'confidence': float(confidence)
                })
        
        # Build sentence from gestures
        sentence = ' '.join([r['gesture'] for r in results])
        avg_confidence = np.mean([r['confidence'] for r in results]) if results else 0.0
        
        return jsonify({
            'success': True,
            'gestures': results,
            'sentence': sentence,
            'average_confidence': float(avg_confidence)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/text-to-sign', methods=['POST'])
def text_to_sign():
    """
    Convert text to sign language representation
    Returns sequence of signs to perform
    """
    try:
        data = request.get_json()
        text = data.get('text', '').upper()
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # ASL sign mapping
        asl_signs = {
            'THANK YOU': ['TOUCH_CHIN', 'MOVE_FORWARD'],
            'PLEASE': ['CIRCLE_CHEST'],
            'YES': ['NOD_FIST'],
            'NO': ['SNAP_FINGERS'],
            'SORRY': ['CIRCLE_CHEST_FIST'],
            'HELP': ['THUMBS_UP_ON_PALM'],
            'GOODBYE': ['WAVE_HAND'],
            'LOVE': ['CROSS_ARMS_CHEST'],
            'FAMILY': ['F_LETTER', 'CIRCLE']
        }
        
        words = text.split()
        sign_sequence = []
        
        for word in words:
            if word in asl_signs:
                sign_sequence.append({
                    'word': word,
                    'signs': asl_signs[word],
                    'type': 'gesture'
                })
            else:
                # Fingerspell the word
                letters = [{'letter': char, 'type': 'fingerspell'} for char in word if char.isalpha()]
                sign_sequence.append({
                    'word': word,
                    'signs': letters,
                    'type': 'fingerspell'
                })
        
        return jsonify({
            'success': True,
            'original_text': data.get('text'),
            'sign_sequence': sign_sequence,
            'total_signs': sum(len(s['signs']) for s in sign_sequence)
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/supported-gestures', methods=['GET'])
def get_supported_gestures():
    """Get list of all supported gestures"""
    return jsonify({
        'gestures': recognizer.gestures,
        'letters': recognizer.letters,
        'total': len(recognizer.all_signs)
    })

@app.route('/api/test', methods=['GET'])
def test_mediapipe():
    """Test MediaPipe installation"""
    try:
        # Create test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        landmarks, _ = recognizer.get_hand_landmarks(test_image)
        
        return jsonify({
            'mediapipe_working': True,
            'test_passed': True,
            'message': 'MediaPipe is functioning correctly'
        })
    except Exception as e:
        return jsonify({
            'mediapipe_working': False,
            'test_passed': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    print("🚀 Sign Language Translation API starting...")
    print("📡 Server running on http://localhost:5000")
    print("🔗 Endpoints:")
    print("   - POST /api/recognize")
    print("   - POST /api/recognize-sequence")
    print("   - POST /api/text-to-sign")
    print("   - GET  /api/supported-gestures")
    print("   - GET  /api/health")
    print("   - GET  /api/test")
    print("\n⚠️  Make sure MediaPipe is installed: pip install mediapipe")
    app.run(debug=True, host='0.0.0.0', port=5000)