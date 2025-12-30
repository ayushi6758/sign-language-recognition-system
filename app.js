/**
 * Sign Language Translator - Frontend JavaScript
 * Handles camera, gesture recognition, and API communication
 */

// Configuration
const API_BASE_URL = 'http://localhost:5000/api';
const USE_DEMO_MODE = false; // Set to true for demo without backend

// Detection Configuration
const DETECTION_CONFIG = {
    MIN_CONFIDENCE: 0.75,           // 75% confidence threshold
    DETECTION_COOLDOWN: 1500,       // 1.5 seconds between detections
    STABLE_FRAMES_REQUIRED: 3,      // Gesture must be stable for 3 frames
    MAX_DETECTION_AGE: 3000,        // Clear detection after 3 seconds
    GESTURE_HOLD_TIME: 1000         // Hold gesture for 1 second
};

// Global state
let stream = null;
let animationId = null;
let currentMode = 'sign-to-text';
let translatedText = '';
let detectionHistory = [];
let currentGesture = null;
let currentConfidence = 0;
let lastDetectionTime = 0;
let gestureStabilityBuffer = [];
let gestureStartTime = null;
let isProcessing = false;

// ASL Signs mapping
const aslSigns = {
    'A': '✊', 'B': '🖐️', 'C': '👌', 'D': '☝️', 'E': '✊',
    'F': '👌', 'G': '👈', 'H': '✌️', 'I': '🤙', 'J': '🤙',
    'K': '✌️', 'L': '👍', 'M': '✊', 'N': '✊', 'O': '👌',
    'P': '👇', 'Q': '👇', 'R': '✌️', 'S': '✊', 'T': '✊',
    'U': '✌️', 'V': '✌️', 'W': '🤟', 'X': '☝️', 'Y': '🤙', 'Z': '☝️',
     'THANK YOU': '🙏', 'PLEASE': '🤲',
    'YES': '✊', 'NO': '✋', 'SORRY': '✊', 'HELP': '🆘',
    'GOODBYE': '👋', 'LOVE': '❤️', 'FAMILY': '👨‍👩‍👧‍👦'
};

// Initialize app
document.addEventListener('DOMContentLoaded', () => {
    console.log('🚀 Sign Language Translator initialized');
    initializeASLReference();
    checkAPIConnection();
    
    // Clear any stale detections
    setInterval(clearStaleDetection, 1000);
});

// Check API connection
async function checkAPIConnection() {
    if (USE_DEMO_MODE) {
        console.log('📍 Running in demo mode');
        showNotification('Demo mode - Connect backend for real recognition', 'info');
        return;
    }

    try {
        const response = await fetch(`${API_BASE_URL}/health`, {
            timeout: 5000
        });
        const data = await response.json();
        console.log('✅ Connected to backend:', data);
        showNotification('Backend connected successfully', 'success');
    } catch (error) {
        console.warn('⚠️ Backend not available');
        showNotification('Backend unavailable - using demo mode', 'warning');
    }
}

// Switch between modes
function switchMode(mode) {
    currentMode = mode;
    
    // Update UI
    document.getElementById('signToTextBtn').classList.toggle('active', mode === 'sign-to-text');
    document.getElementById('textToSignBtn').classList.toggle('active', mode === 'text-to-sign');
    
    document.getElementById('signToTextMode').style.display = mode === 'sign-to-text' ? 'block' : 'none';
    document.getElementById('textToSignMode').style.display = mode === 'text-to-sign' ? 'block' : 'none';
    
    // Stop camera if switching away from sign-to-text
    if (mode === 'text-to-sign' && stream) {
        stopCamera();
    }
    
    // Reset detection state
    resetDetectionState();
    
    console.log(`Switched to ${mode} mode`);
}

// Reset detection state
function resetDetectionState() {
    currentGesture = null;
    currentConfidence = 0;
    gestureStabilityBuffer = [];
    gestureStartTime = null;
    isProcessing = false;
    lastDetectionTime = 0;
    document.getElementById('currentDetection').style.display = 'none';
}

// Start camera
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { 
                width: { ideal: 640 },
                height: { ideal: 480 },
                frameRate: { ideal: 30 }
            }
        });
        
        const video = document.getElementById('videoElement');
        video.srcObject = stream;
        
        // Wait for video to be ready
        await new Promise((resolve) => {
            video.onloadedmetadata = resolve;
        });
        
        // Update UI
        document.getElementById('noCamera').style.display = 'none';
        video.style.display = 'block';
        document.getElementById('startCameraBtn').style.display = 'none';
        document.getElementById('stopCameraBtn').style.display = 'flex';
        
        console.log('📷 Camera started');
        showNotification('Camera started - Hold gestures steady for detection', 'success');
        
        // Reset state
        resetDetectionState();
        
        // Start processing after a short delay
        setTimeout(() => {
            processVideoFrame();
        }, 500);
        
    } catch (error) {
        console.error('Error accessing camera:', error);
        showNotification('Camera access denied. Please grant permissions.', 'error');
    }
}

// Stop camera
function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    
    if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }
    
    const video = document.getElementById('videoElement');
    video.srcObject = null;
    
    // Update UI
    document.getElementById('noCamera').style.display = 'flex';
    video.style.display = 'none';
    document.getElementById('startCameraBtn').style.display = 'flex';
    document.getElementById('stopCameraBtn').style.display = 'none';
    
    resetDetectionState();
    
    console.log('📷 Camera stopped');
    showNotification('Camera stopped', 'info');
}

// Process video frames
function processVideoFrame() {
    if (!stream) return;
    
    const video = document.getElementById('videoElement');
    const canvas = document.getElementById('canvasElement');
    const ctx = canvas.getContext('2d');
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    const draw = async () => {
        if (!stream) return;
        
        // Draw video frame
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        
        // Only process if not in cooldown
        const now = Date.now();
        if (now - lastDetectionTime >= DETECTION_CONFIG.DETECTION_COOLDOWN) {
            if (!isProcessing) {
                isProcessing = true;
                
                if (USE_DEMO_MODE) {
                    // Demo mode disabled - require backend
                    drawOverlay(ctx, canvas, 'Connect backend for recognition');
                    isProcessing = false;
                } else {
                    await recognizeGestureFromAPI(canvas, ctx);
                    isProcessing = false;
                }
            }
        } else {
            // Show cooldown timer
            const remaining = Math.ceil((DETECTION_CONFIG.DETECTION_COOLDOWN - (now - lastDetectionTime)) / 1000);
            drawOverlay(ctx, canvas, `Ready in ${remaining}s...`);
        }
        
        animationId = requestAnimationFrame(draw);
    };
    
    draw();
}

// Draw overlay on canvas
function drawOverlay(ctx, canvas, message) {
    ctx.strokeStyle = '#00d4ff';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 5]);
    ctx.strokeRect(50, 50, canvas.width - 100, canvas.height - 100);
    ctx.setLineDash([]);
    
    ctx.fillStyle = 'rgba(0, 0, 0, 0.7)';
    ctx.fillRect(50, 50, canvas.width - 100, 40);
    
    ctx.fillStyle = '#00d4ff';
    ctx.font = 'bold 18px Arial';
    ctx.textAlign = 'center';
    ctx.fillText(message, canvas.width / 2, 75);
}

// Recognize gesture from API
async function recognizeGestureFromAPI(canvas, ctx) {
    try {
        // Convert canvas to base64
        const imageData = canvas.toDataURL('image/jpeg', 0.7);
        
        // Call API
        const response = await fetch(`${API_BASE_URL}/recognize`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: imageData }),
            signal: AbortSignal.timeout(5000) // 5 second timeout
        });
        
        if (!response.ok) {
            throw new Error(`API error: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Only process if high confidence
        if (data.success && data.confidence >= DETECTION_CONFIG.MIN_CONFIDENCE) {
            handleGestureDetection(data.gesture, data.confidence, canvas, ctx);
        } else {
            // Clear detection if no confident result
            gestureStabilityBuffer = [];
            drawOverlay(ctx, canvas, 'Show gesture clearly...');
        }
        
    } catch (error) {
        console.error('Recognition error:', error);
        drawOverlay(ctx, canvas, 'Recognition error - check backend');
        
        // Reset stability buffer on error
        gestureStabilityBuffer = [];
    }
}

// Handle gesture detection with stability check
function handleGestureDetection(gesture, confidence, canvas, ctx) {
    // Add to stability buffer
    gestureStabilityBuffer.push({ gesture, confidence, time: Date.now() });
    
    // Keep only recent detections (last 2 seconds)
    const now = Date.now();
    gestureStabilityBuffer = gestureStabilityBuffer.filter(
        d => now - d.time < 2000
    );
    
    // Check if we have stable detections
    if (gestureStabilityBuffer.length >= DETECTION_CONFIG.STABLE_FRAMES_REQUIRED) {
        // Check if all recent detections are the same gesture
        const recentGestures = gestureStabilityBuffer.slice(-DETECTION_CONFIG.STABLE_FRAMES_REQUIRED);
        const allSame = recentGestures.every(d => d.gesture === gesture);
        
        if (allSame) {
            const avgConfidence = recentGestures.reduce((sum, d) => sum + d.confidence, 0) / recentGestures.length;
            
            // Track gesture hold time
            if (!gestureStartTime) {
                gestureStartTime = now;
            }
            
            const holdDuration = now - gestureStartTime;
            const progress = Math.min(holdDuration / DETECTION_CONFIG.GESTURE_HOLD_TIME, 1);
            
            // Draw stable detection
            drawStableDetection(ctx, canvas, gesture, avgConfidence, progress);
            
            // If held long enough, confirm detection
            if (holdDuration >= DETECTION_CONFIG.GESTURE_HOLD_TIME) {
                confirmGestureDetection(gesture, avgConfidence);
                gestureStabilityBuffer = [];
                gestureStartTime = null;
            }
        } else {
            // Reset if gesture changes
            gestureStartTime = null;
            drawOverlay(ctx, canvas, 'Hold gesture steady...');
        }
    } else {
        drawOverlay(ctx, canvas, `Detecting... (${gestureStabilityBuffer.length}/${DETECTION_CONFIG.STABLE_FRAMES_REQUIRED})`);
    }
}

// Draw stable detection with progress
function drawStableDetection(ctx, canvas, gesture, confidence, progress) {
    // Draw detection box
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 3;
    ctx.strokeRect(100, 100, canvas.width - 200, canvas.height - 200);
    
    // Draw gesture text
    ctx.fillStyle = '#10b981';
    ctx.font = 'bold 28px Arial';
    ctx.textAlign = 'center';
    ctx.fillText(`${gesture}`, canvas.width / 2, 150);
    
    // Draw confidence
    ctx.font = 'bold 18px Arial';
    ctx.fillText(`${(confidence * 100).toFixed(0)}% confidence`, canvas.width / 2, 185);
    
    // Draw progress bar
    const barWidth = canvas.width - 240;
    const barHeight = 20;
    const barX = 120;
    const barY = canvas.height - 140;
    
    // Background
    ctx.fillStyle = 'rgba(0, 0, 0, 0.5)';
    ctx.fillRect(barX, barY, barWidth, barHeight);
    
    // Progress
    ctx.fillStyle = '#10b981';
    ctx.fillRect(barX, barY, barWidth * progress, barHeight);
    
    // Border
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = 2;
    ctx.strokeRect(barX, barY, barWidth, barHeight);
    
    // Progress text
    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 14px Arial';
    ctx.fillText('Hold steady to add...', canvas.width / 2, barY + 45);
}

// Confirm gesture detection
function confirmGestureDetection(gesture, confidence) {
    currentGesture = gesture;
    currentConfidence = confidence;
    lastDetectionTime = Date.now();
    
    // Update UI
    document.getElementById('detectedGesture').textContent = gesture;
    document.getElementById('confidenceScore').textContent = `${(confidence * 100).toFixed(0)}% confidence`;
    document.getElementById('currentDetection').style.display = 'block';
    
    // Auto-add to translation
    setTimeout(() => {
        if (currentGesture === gesture) {
            addToTranslation();
        }
    }, 500);
    
    console.log(`✅ Detected: ${gesture} (${(confidence * 100).toFixed(0)}%)`);
    showNotification(`Detected: ${gesture}`, 'success');
}

// Clear stale detection
function clearStaleDetection() {
    if (currentGesture) {
        const now = Date.now();
        if (now - lastDetectionTime > DETECTION_CONFIG.MAX_DETECTION_AGE) {
            document.getElementById('currentDetection').style.display = 'none';
            currentGesture = null;
            currentConfidence = 0;
        }
    }
}

// Add gesture to translation
function addToTranslation() {
    if (!currentGesture) return;
    
    translatedText = translatedText ? `${translatedText} ${currentGesture}` : currentGesture;
    
    // Update translation output
    const output = document.getElementById('translationOutput');
    output.innerHTML = `<p>${translatedText}</p>`;
    
    // Add to history
    detectionHistory.push({
        gesture: currentGesture,
        confidence: currentConfidence,
        timestamp: new Date().toLocaleTimeString()
    });
    
    updateHistoryUI();
    
    // Enable action buttons
    document.getElementById('speakBtn').disabled = false;
    document.getElementById('downloadBtn').disabled = false;
    
    // Clear current detection
    currentGesture = null;
    currentConfidence = 0;
    document.getElementById('currentDetection').style.display = 'none';
    
    console.log('📝 Added to translation');
}

// Update history UI
function updateHistoryUI() {
    const historyContainer = document.getElementById('historyContainer');
    const historyList = document.getElementById('historyList');
    
    if (detectionHistory.length === 0) {
        historyContainer.style.display = 'none';
        return;
    }
    
    historyContainer.style.display = 'block';
    
    historyList.innerHTML = detectionHistory
        .slice(-5)
        .reverse()
        .map(item => `
            <div class="history-item">
                <strong>${item.gesture}</strong> (${(item.confidence * 100).toFixed(0)}%)
                <span class="time">${item.timestamp}</span>
            </div>
        `)
        .join('');
}

// Convert text to sign language
async function convertTextToSign() {
    const input = document.getElementById('textInput').value.trim();
    
    if (!input) {
        showNotification('Please enter text to convert', 'warning');
        return;
    }
    
    if (USE_DEMO_MODE || true) {
        const words = input.toUpperCase().split(' ');
        let animation = '';
        
        words.forEach(word => {
            if (aslSigns[word]) {
                animation += `<span class="sign-word">${aslSigns[word]}</span> `;
            } else {
                // Fingerspell
                word.split('').forEach(letter => {
                    if (aslSigns[letter]) {
                        animation += aslSigns[letter];
                    }
                });
                animation += ' ';
            }
        });
        
        document.getElementById('signSequence').innerHTML = animation;
        document.getElementById('signAnimation').style.display = 'block';
        
        showNotification('Text converted to sign language', 'success');
        
    } else {
        try {
            const response = await fetch(`${API_BASE_URL}/text-to-sign`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: input })
            });
            
            const data = await response.json();
            
            if (data.success) {
                let animation = '';
                data.sign_sequence.forEach(item => {
                    if (item.type === 'gesture') {
                        animation += `<span class="sign-word">${item.signs.join(' ')}</span> `;
                    } else {
                        item.signs.forEach(sign => {
                            animation += sign.letter;
                        });
                        animation += ' ';
                    }
                });
                
                document.getElementById('signSequence').innerHTML = animation;
                document.getElementById('signAnimation').style.display = 'block';
                showNotification('Text converted to sign language', 'success');
            }
        } catch (error) {
            console.error('Text-to-sign error:', error);
            showNotification('Error converting text. Check backend connection.', 'error');
        }
    }
}

// Text-to-Speech
function speakText() {
    if (!translatedText) return;
    
    if ('speechSynthesis' in window) {
        window.speechSynthesis.cancel(); // Cancel any ongoing speech
        
        const utterance = new SpeechSynthesisUtterance(translatedText);
        utterance.rate = 0.9;
        utterance.pitch = 1;
        utterance.volume = 1;
        
        window.speechSynthesis.speak(utterance);
        console.log('🔊 Speaking:', translatedText);
        showNotification('Speaking translation...', 'info');
    } else {
        showNotification('Text-to-speech not supported', 'error');
    }
}

// Download transcript
function downloadTranscript() {
    const content = `Sign Language Translation Session
Generated: ${new Date().toLocaleString()}

Translated Text:
${translatedText}

Detection History:
${detectionHistory.map(h => `${h.timestamp} - ${h.gesture} (${(h.confidence * 100).toFixed(0)}% confidence)`).join('\n')}
`;
    
    const blob = new Blob([content], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sign-translation-${Date.now()}.txt`;
    a.click();
    URL.revokeObjectURL(url);
    
    console.log('📥 Downloaded transcript');
    showNotification('Transcript downloaded', 'success');
}

// Clear translation
function clearTranslation() {
    translatedText = '';
    detectionHistory = [];
    
    resetDetectionState();
    
    document.getElementById('translationOutput').innerHTML = '<p class="placeholder-text">Start signing to see translation here...</p>';
    document.getElementById('historyContainer').style.display = 'none';
    document.getElementById('speakBtn').disabled = true;
    document.getElementById('downloadBtn').disabled = true;
    
    // Clear text-to-sign
    document.getElementById('textInput').value = '';
    document.getElementById('signAnimation').style.display = 'none';
    
    console.log('🧹 Cleared translation');
    showNotification('Translation cleared', 'info');
}

// Initialize ASL reference
function initializeASLReference() {
    const signGrid = document.getElementById('signGrid');
    const commonSigns = Object.entries(aslSigns).slice(0, 12);
    
    signGrid.innerHTML = commonSigns.map(([sign, emoji]) => `
        <div class="sign-card">
            <div class="sign-emoji">${emoji}</div>
            <div class="sign-label">${sign}</div>
        </div>
    `).join('');
}

// Show notification
function showNotification(message, type = 'info') {
    // Create notification element if it doesn't exist
    let notification = document.getElementById('notification');
    
    if (!notification) {
        notification = document.createElement('div');
        notification.id = 'notification';
        notification.style.cssText = `
            position: fixed;
            top: 20px;
            right: 20px;
            padding: 15px 20px;
            border-radius: 12px;
            font-weight: 600;
            z-index: 10000;
            opacity: 0;
            transform: translateX(100px);
            transition: all 0.3s ease;
            max-width: 300px;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5);
        `;
        document.body.appendChild(notification);
    }
    
    // Set color based on type
    const colors = {
        success: 'linear-gradient(135deg, #10b981, #059669)',
        error: 'linear-gradient(135deg, #ef4444, #dc2626)',
        warning: 'linear-gradient(135deg, #f59e0b, #d97706)',
        info: 'linear-gradient(135deg, #00d4ff, #a855f7)'
    };
    
    notification.style.background = colors[type] || colors.info;
    notification.style.color = 'white';
    notification.textContent = message;
    
    // Show notification
    setTimeout(() => {
        notification.style.opacity = '1';
        notification.style.transform = 'translateX(0)';
    }, 10);
    
    // Hide after 3 seconds
    setTimeout(() => {
        notification.style.opacity = '0';
        notification.style.transform = 'translateX(100px)';
    }, 3000);
}

// Cleanup on page unload
window.addEventListener('beforeunload', () => {
    if (stream) {
        stopCamera();
    }
    if (window.speechSynthesis) {
        window.speechSynthesis.cancel();
    }
});