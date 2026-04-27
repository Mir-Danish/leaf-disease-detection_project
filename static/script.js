const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const analyzeBtn = document.getElementById('analyze-btn');
const previewContainer = document.getElementById('preview-container');
const imagePreview = document.getElementById('image-preview');
const removeBtn = document.getElementById('remove-img');
const resultsSection = document.getElementById('results-section');
const loader = analyzeBtn.querySelector('.loader');
const btnText = analyzeBtn.querySelector('span');

// Camera Elements
const uploadTab = document.getElementById('upload-tab');
const cameraTab = document.getElementById('camera-tab');
const uploadView = document.getElementById('upload-view');
const cameraView = document.getElementById('camera-view');
const video = document.getElementById('video');
const captureBtn = document.getElementById('capture-btn');
const canvas = document.getElementById('canvas');

let stream = null;
let currentBlob = null;

// ─────────────────────────────────────────────────────────────
//  Event Listeners
// ─────────────────────────────────────────────────────────────

// Tabs
uploadTab.addEventListener('click', () => switchTab('upload'));
cameraTab.addEventListener('click', () => switchTab('camera'));

// Upload
uploadView.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (cameraView.classList.contains('hidden')) {
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith('image/')) {
            handleFile(file);
        }
    }
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleFile(file);
});

// Camera
captureBtn.addEventListener('click', captureImage);

// General
removeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    resetUpload();
});

analyzeBtn.addEventListener('click', analyzeImage);

// Logout button
const logoutBtn = document.getElementById('logout-btn');
if (logoutBtn) {
    logoutBtn.addEventListener('click', async () => {
        await fetch('/api/logout', { method: 'POST' });
        window.location.href = '/';
    });
}

// ─────────────────────────────────────────────────────────────
//  Handlers
// ─────────────────────────────────────────────────────────────

function handleFile(file) {
    currentBlob = file;
    const reader = new FileReader();
    reader.onload = (e) => {
        showPreview(e.target.result);
    };
    reader.readAsDataURL(file);
}

function showPreview(src) {
    imagePreview.src = src;
    uploadView.classList.add('hidden');
    cameraView.classList.add('hidden');
    previewContainer.classList.remove('hidden');
    analyzeBtn.disabled = false;
    resultsSection.classList.add('hidden');
    stopCamera();
}

function resetUpload() {
    fileInput.value = '';
    imagePreview.src = '';
    currentBlob = null;
    previewContainer.classList.add('hidden');
    analyzeBtn.disabled = true;
    resultsSection.classList.add('hidden');
    
    // Return to the active tab
    if (uploadTab.classList.contains('active')) {
        uploadView.classList.remove('hidden');
    } else {
        cameraView.classList.remove('hidden');
        startCamera();
    }
}

// ─────────────────────────────────────────────────────────────
//  Camera Logic
// ─────────────────────────────────────────────────────────────

async function switchTab(tab) {
    resetUpload();
    
    if (tab === 'upload') {
        uploadTab.classList.add('active');
        cameraTab.classList.remove('active');
        uploadView.classList.remove('hidden');
        cameraView.classList.add('hidden');
        stopCamera();
    } else {
        cameraTab.classList.add('active');
        uploadTab.classList.remove('active');
        cameraView.classList.remove('hidden');
        uploadView.classList.add('hidden');
        await startCamera();
    }
}

async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { facingMode: 'environment', width: { ideal: 1280 } } 
        });
        video.srcObject = stream;
    } catch (err) {
        console.error("Camera access error:", err);
        alert("Unable to access camera. Please check permissions.");
        switchTab('upload');
    }
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
}

function captureImage() {
    if (!stream) return;
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    canvas.toBlob((blob) => {
        currentBlob = blob;
        const url = URL.createObjectURL(blob);
        showPreview(url);
    }, 'image/jpeg', 0.9);
}

// ─────────────────────────────────────────────────────────────
//  API Communication
// ─────────────────────────────────────────────────────────────

async function analyzeImage() {
    if (!currentBlob) return;

    // UI Feedback
    setLoading(true);
    resultsSection.classList.add('hidden');

    const formData = new FormData();
    formData.append('file', currentBlob, "image.jpg");

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        
        if (data.error) {
            alert(data.error);
        } else {
            displayResults(data);
            // Reload history if logged in
            loadHistory();
        }
    } catch (err) {
        console.error(err);
        alert('Failed to connect to server.');
    } finally {
        setLoading(false);
    }
}

function setLoading(isLoading) {
    analyzeBtn.disabled = isLoading;
    loader.classList.toggle('hidden', !isLoading);
    btnText.textContent = isLoading ? 'Analyzing...' : 'Analyze Image';
}

function displayResults(data) {
    resultsSection.classList.remove('hidden');
    
    // Main Prediction
    document.getElementById('predicted-class').textContent = data.class;
    const confPct = (data.confidence * 100).toFixed(1);
    document.getElementById('conf-text').textContent = `${confPct}% Confidence`;
    document.getElementById('conf-bar-fill').style.width = `${confPct}%`;
    
    // YOLO Badge
    const yoloBadge = document.getElementById('yolo-badge');
    yoloBadge.classList.toggle('hidden', !data.yolo_detected);

    // Top 3 List
    const list = document.getElementById('top-3-list');
    list.innerHTML = '';
    data.top_3.forEach(item => {
        const li = document.createElement('li');
        li.innerHTML = `
            <span>${item.name}</span>
            <strong>${(item.confidence * 100).toFixed(1)}%</strong>
        `;
        list.appendChild(li);
    });

    // Care Guide
    const careGuide = document.getElementById('care-guide');
    if (data.description && data.prevention) {
        careGuide.classList.remove('hidden');
        document.getElementById('disease-description').textContent = data.description;
        
        const tipsList = document.getElementById('prevention-list');
        tipsList.innerHTML = '';
        data.prevention.forEach(tip => {
            const li = document.createElement('li');
            li.textContent = tip;
            tipsList.appendChild(li);
        });
    } else {
        careGuide.classList.add('hidden');
    }

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth' });
}

// ─────────────────────────────────────────────────────────────
//  Prediction History (for logged-in users)
// ─────────────────────────────────────────────────────────────

async function loadHistory() {
    const historyList = document.getElementById('history-list');
    if (!historyList) return; // Not logged in — section doesn't exist

    try {
        const res = await fetch('/api/history');
        if (!res.ok) return;
        const data = await res.json();

        if (data.history.length === 0) {
            historyList.innerHTML = '<p class="text-dim">No predictions yet. Upload an image to get started!</p>';
            return;
        }

        historyList.innerHTML = '';
        data.history.forEach(item => {
            const date = new Date(item.created_at);
            const dateStr = date.toLocaleDateString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
            
            const div = document.createElement('div');
            div.className = 'history-item';
            div.innerHTML = `
                <div class="history-item-info">
                    <span class="history-item-class">${item.predicted_class}</span>
                    <span class="history-item-date">${dateStr}</span>
                </div>
                <span class="history-item-conf">${(item.confidence * 100).toFixed(1)}%</span>
            `;
            historyList.appendChild(div);
        });
    } catch (err) {
        console.error('Failed to load history:', err);
    }
}

// Load history on page load
document.addEventListener('DOMContentLoaded', loadHistory);
