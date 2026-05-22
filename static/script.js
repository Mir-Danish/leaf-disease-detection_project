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
            // Reload history and refresh charts if logged in
            loadHistory();
            if (document.getElementById('tab-analytics')) {
                loadAnalyticsCharts();
            }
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
document.addEventListener('DOMContentLoaded', () => {
    loadHistory();
});

// ─────────────────────────────────────────────────────────────
//  Interactive Charts & Reference Database Logic
// ─────────────────────────────────────────────────────────────

const CHART_COLORS = {
    primary: '#2ecc71',
    primaryGlow: 'rgba(46, 204, 113, 0.4)',
    accent1: '#3b82f6', // blue
    accent2: '#8b5cf6', // violet
    accent3: '#ec4899', // pink
    accent4: '#f59e0b', // yellow
    accent5: '#f97316', // orange
    danger: '#ef4444',
    text: '#f1f5f9',
    textDim: '#94a3b8',
    gridLines: 'rgba(255, 255, 255, 0.08)',
    sliceColors: ['#2ecc71', '#3b82f6', '#8b5cf6', '#f59e0b', '#ec4899', '#f97316', '#14b8a6', '#a855f7']
};

// Set Chart.js Defaults if Chart is defined
if (typeof Chart !== 'undefined') {
    Chart.defaults.color = CHART_COLORS.textDim;
    Chart.defaults.font.family = "'Inter', sans-serif";
}

let activeCharts = {};

// Dashboard Tab Controls
const tabHistory = document.getElementById('tab-history');
const tabAnalytics = document.getElementById('tab-analytics');

const viewHistory = document.getElementById('view-history');
const viewAnalytics = document.getElementById('view-analytics');

if (tabHistory && tabAnalytics) {
    tabHistory.addEventListener('click', () => switchDashboardTab('history'));
    tabAnalytics.addEventListener('click', () => switchDashboardTab('analytics'));
}

function switchDashboardTab(tab) {
    tabHistory.classList.toggle('active', tab === 'history');
    tabAnalytics.classList.toggle('active', tab === 'analytics');

    viewHistory.classList.toggle('hidden', tab !== 'history');
    viewAnalytics.classList.toggle('hidden', tab !== 'analytics');

    if (tab === 'analytics') {
        loadAnalyticsCharts();
    }
}

// User Analytics Charts
async function loadAnalyticsCharts() {
    try {
        const res = await fetch('/api/history/stats');
        if (!res.ok) return;
        const stats = await res.json();

        // Populate Stats Cards
        document.getElementById('stat-total-scans').textContent = stats.total_scans;
        
        const healthyRatio = stats.total_scans > 0 
            ? Math.round((stats.health_counts.Healthy / stats.total_scans) * 100) 
            : 0;
        document.getElementById('stat-healthy-pct').textContent = `${healthyRatio}%`;

        let mostCommon = '-';
        let maxCount = 0;
        for (const [disease, count] of Object.entries(stats.disease_counts)) {
            if (count > maxCount) {
                maxCount = count;
                mostCommon = disease;
            }
        }
        document.getElementById('stat-most-common').textContent = mostCommon !== '-' ? mostCommon.split(' - ').pop() : '-';

        // Render Charts
        renderPlantsChart(stats.plant_counts);
        renderSeverityChart(stats.severity_counts);
        renderDiseasesChart(stats.disease_counts);

    } catch (err) {
        console.error("Failed to load analytics stats:", err);
    }
}

function renderPlantsChart(plantCounts) {
    const ctx = document.getElementById('chart-plants');
    if (!ctx) return;
    if (activeCharts['plants']) activeCharts['plants'].destroy();

    const labels = Object.keys(plantCounts);
    const data = Object.values(plantCounts);

    if (labels.length === 0) {
        labels.push("No Data");
        data.push(1);
    }

    activeCharts['plants'] = new Chart(ctx.getContext('2d'), {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: CHART_COLORS.sliceColors,
                borderWidth: 1,
                borderColor: 'rgba(15, 23, 42, 0.8)'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                    labels: { color: CHART_COLORS.text, boxWidth: 10, font: { size: 10 } }
                }
            }
        }
    });
}

function renderSeverityChart(severityCounts) {
    const ctx = document.getElementById('chart-severity');
    if (!ctx) return;
    if (activeCharts['severity']) activeCharts['severity'].destroy();

    const labels = ['Healthy', 'Moderate', 'High', 'Critical', 'Unknown'];
    const data = [
        severityCounts.none || 0,
        severityCounts.moderate || 0,
        severityCounts.high || 0,
        severityCounts.critical || 0,
        severityCounts.unknown || 0
    ];

    const colors = [
        '#2ecc71', // healthy (none)
        '#f59e0b', // moderate
        '#f97316', // high
        '#ef4444', // critical
        '#94a3b8'  // unknown
    ];

    // If all are zero (no stats yet), show a simple placeholder
    const allZero = data.every(val => val === 0);
    const finalData = allZero ? [1, 0, 0, 0, 0] : data;
    const finalLabels = allZero ? ['No Scans Yet', 'Moderate', 'High', 'Critical', 'Unknown'] : labels;
    const finalColors = allZero ? ['rgba(255, 255, 255, 0.05)', '#f59e0b', '#f97316', '#ef4444', '#94a3b8'] : colors;

    activeCharts['severity'] = new Chart(ctx.getContext('2d'), {
        type: 'pie',
        data: {
            labels: finalLabels,
            datasets: [{
                data: finalData,
                backgroundColor: finalColors,
                borderWidth: 1,
                borderColor: 'rgba(15, 23, 42, 0.8)'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'right',
                    labels: { color: CHART_COLORS.text, boxWidth: 10, font: { size: 10 } }
                }
            }
        }
    });
}

function renderDiseasesChart(diseaseCounts) {
    const ctx = document.getElementById('chart-diseases');
    if (!ctx) return;
    if (activeCharts['diseases']) activeCharts['diseases'].destroy();

    const sorted = Object.entries(diseaseCounts)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 5);

    const labels = sorted.map(x => x[0]);
    const data = sorted.map(x => x[1]);

    if (labels.length === 0) {
        labels.push("No diseases scanned yet");
        data.push(0);
    }

    activeCharts['diseases'] = new Chart(ctx.getContext('2d'), {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Scan Count',
                data: data,
                backgroundColor: 'rgba(46, 204, 113, 0.7)',
                borderColor: CHART_COLORS.primary,
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y',
            scales: {
                x: {
                    grid: { color: CHART_COLORS.gridLines },
                    ticks: { color: CHART_COLORS.textDim, precision: 0 }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: CHART_COLORS.text, font: { size: 10 } }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}


