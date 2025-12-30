
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    LSTM, GRU, Dense, Dropout, BatchNormalization,
    Conv1D, MaxPooling1D, Flatten, Input, 
    MultiHeadAttention, LayerNormalization, GlobalAveragePooling1D
)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import mediapipe as mp
import cv2
import os

class ASLDataProcessor:
    
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.scaler = StandardScaler()
    
    def extract_landmarks(self, video_path):
        
        cap = cv2.VideoCapture(video_path)
        landmarks_sequence = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process frame
            results = self.hands.process(frame_rgb)
            
            if results.multi_hand_landmarks:
                frame_landmarks = []
                
                for hand_landmarks in results.multi_hand_landmarks:
                    for landmark in hand_landmarks.landmark:
                        frame_landmarks.extend([
                            landmark.x, 
                            landmark.y, 
                            landmark.z
                        ])
                
                # Pad if only one hand detected
                if len(results.multi_hand_landmarks) == 1:
                    frame_landmarks.extend([0] * 63)
                
                landmarks_sequence.append(frame_landmarks)
        
        cap.release()
        return np.array(landmarks_sequence)
    
    def process_dataset(self, dataset_path, sequence_length=30):
        
       
        X = []
        y = []
        gesture_labels = {}
        label_idx = 0
        
        for gesture_name in os.listdir(dataset_path):
            gesture_path = os.path.join(dataset_path, gesture_name)
            
            if not os.path.isdir(gesture_path):
                continue
            
            gesture_labels[gesture_name] = label_idx
            
            for video_file in os.listdir(gesture_path):
                if not video_file.endswith(('.mp4', '.avi', '.mov')):
                    continue
                
                video_path = os.path.join(gesture_path, video_file)
                landmarks = self.extract_landmarks(video_path)
                
                # Pad or truncate to fixed sequence length
                if len(landmarks) < sequence_length:
                    padding = np.zeros((sequence_length - len(landmarks), landmarks.shape[1]))
                    landmarks = np.vstack([landmarks, padding])
                else:
                    landmarks = landmarks[:sequence_length]
                
                X.append(landmarks)
                y.append(label_idx)
            
            label_idx += 1
            print(f"Processed gesture: {gesture_name} ({len(os.listdir(gesture_path))} videos)")
        
        return np.array(X), np.array(y), gesture_labels

class LSTMSignLanguageModel:
   
    
    def __init__(self, sequence_length=30, num_features=126, num_classes=50):
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.model = None
    
    def build_model(self):
        
        model = Sequential([
            # First LSTM layer
            LSTM(128, return_sequences=True, 
                 input_shape=(self.sequence_length, self.num_features)),
            BatchNormalization(),
            Dropout(0.3),
            
            # Second LSTM layer
            LSTM(128, return_sequences=True),
            BatchNormalization(),
            Dropout(0.3),
            
            # Third LSTM layer
            LSTM(64, return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            
            # Dense layers
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(32, activation='relu'),
            
            # Output layer
            Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        
        callbacks = [
            ModelCheckpoint(
                'models/asl_lstm_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max'
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6
            )
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history

class TransformerSignLanguageModel:
  
    
    def __init__(self, sequence_length=30, num_features=126, num_classes=50):
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.model = None
    
    def transformer_encoder(self, inputs, head_size=256, num_heads=4, ff_dim=512, dropout=0.3):
        
        # Multi-head attention
        attention_output = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=head_size,
            dropout=dropout
        )(inputs, inputs)
        
        attention_output = Dropout(dropout)(attention_output)
        attention_output = LayerNormalization(epsilon=1e-6)(inputs + attention_output)
        
        # Feed-forward network
        ff_output = Dense(ff_dim, activation='relu')(attention_output)
        ff_output = Dropout(dropout)(ff_output)
        ff_output = Dense(inputs.shape[-1])(ff_output)
        ff_output = Dropout(dropout)(ff_output)
        
        return LayerNormalization(epsilon=1e-6)(attention_output + ff_output)
    
    def build_model(self, num_transformer_blocks=3):
      
        inputs = Input(shape=(self.sequence_length, self.num_features))
        
        # Embedding projection
        x = Dense(256)(inputs)
        
        # Stack transformer blocks
        for _ in range(num_transformer_blocks):
            x = self.transformer_encoder(x)
        
        # Global pooling and classification
        x = GlobalAveragePooling1D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(0.3)(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.3)(x)
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model

class CNN_LSTM_Model:
   
    
    def __init__(self, sequence_length=30, num_features=126, num_classes=50):
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.num_classes = num_classes
        self.model = None
    
    def build_model(self):
       
        model = Sequential([
            # CNN layers for spatial features
            Conv1D(64, 3, activation='relu', 
                   input_shape=(self.sequence_length, self.num_features)),
            BatchNormalization(),
            MaxPooling1D(2),
            Dropout(0.3),
            
            Conv1D(128, 3, activation='relu'),
            BatchNormalization(),
            MaxPooling1D(2),
            Dropout(0.3),
            
            # LSTM layers for temporal features
            LSTM(128, return_sequences=True),
            BatchNormalization(),
            Dropout(0.3),
            
            LSTM(64, return_sequences=False),
            BatchNormalization(),
            Dropout(0.3),
            
            # Dense layers
            Dense(64, activation='relu'),
            Dropout(0.3),
            Dense(self.num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model

def main():
    
    print("🚀 Starting Sign Language Model Training Pipeline")
    
    # Configuration
    DATASET_PATH = 'data/asl_dataset'
    SEQUENCE_LENGTH = 30
    NUM_FEATURES = 126  # 21 landmarks * 3 coords * 2 hands
    EPOCHS = 100
    BATCH_SIZE = 32
    
    # Process dataset
    print("\n📊 Processing dataset...")
    processor = ASLDataProcessor()
    X, y, gesture_labels = processor.process_dataset(DATASET_PATH, SEQUENCE_LENGTH)
    
    print(f"Dataset shape: X={X.shape}, y={y.shape}")
    print(f"Number of gestures: {len(gesture_labels)}")
    
    # Normalize features
    print("\n🔧 Normalizing features...")
    X_reshaped = X.reshape(-1, NUM_FEATURES)
    X_normalized = processor.scaler.fit_transform(X_reshaped)
    X = X_normalized.reshape(-1, SEQUENCE_LENGTH, NUM_FEATURES)
    
    # Save scaler
    os.makedirs('models', exist_ok=True)
    joblib.dump(processor.scaler, 'models/scaler.pkl')
    
    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train LSTM model
    print("\n🧠 Training LSTM model...")
    lstm_model = LSTMSignLanguageModel(SEQUENCE_LENGTH, NUM_FEATURES, len(gesture_labels))
    lstm_model.build_model()
    lstm_model.model.summary()
    
    history = lstm_model.train(X_train, y_train, X_val, y_val, EPOCHS, BATCH_SIZE)
    
    # Evaluate
    print("\n📈 Evaluating model...")
    test_loss, test_accuracy = lstm_model.model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    
    # Save final model
    lstm_model.model.save('models/asl_lstm_final.h5')
    
    # Save gesture labels
    with open('models/gesture_labels.json', 'w') as f:
        import json
        json.dump(gesture_labels, f)
    
    print("\n✅ Training complete!")
    print(f"Models saved in 'models/' directory")

if __name__ == '__main__':
    main()