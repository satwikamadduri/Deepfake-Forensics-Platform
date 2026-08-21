/* ==========================================================================
   Veritas Forensics - Client Controller
   Clean Chart.js rendering, synchronized frame scrubbers, and Grad-CAM inspection
   ========================================================================== */

let currentAnalysis = null;
let timelineChart = null;
let showHeatmap = true;

document.addEventListener('DOMContentLoaded', () => {
    initDropZone();
    checkHealth();
});

// Check API Engine Status
async function checkHealth() {
    try {
        const res = await fetch('/api/v1/health');
        if (res.ok) {
            const data = await res.json();
            const badge = document.getElementById('engineStatusText');
            badge.innerText = `${data.inference_engine.toUpperCase()} Engine • Active`;
        }
    } catch (e) {
        console.warn("API health notice:", e);
    }
}

// Drag & Drop Setup
function initDropZone() {
    const dropZone = document.getElementById('dropZone');
    const videoInput = document.getElementById('videoInput');

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.add('dragover');
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropZone.classList.remove('dragover');
        }, false);
    });

    dropZone.addEventListener('drop', (e) => {
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    videoInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
}

// Upload & Process Video Evidence
async function handleFileUpload(file) {
    const idleState = document.getElementById('uploadIdleState');
    const processingState = document.getElementById('uploadProcessingState');
    const resultsContainer = document.getElementById('resultsContainer');
    const processingText = document.getElementById('processingStatusText');

    idleState.style.display = 'none';
    processingState.style.display = 'flex';
    resultsContainer.style.display = 'none';
    processingText.innerText = `Ingesting and verifying '${file.name}'...`;

    // Local Video Preview
    const videoPlayer = document.getElementById('videoPlayer');
    const videoContainer = document.getElementById('videoContainer');
    videoPlayer.src = URL.createObjectURL(file);
    videoContainer.style.display = 'flex';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/v1/detect', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || "Forensic analysis failed.");
        }

        const data = await response.json();
        currentAnalysis = data;
        renderResults(data);

    } catch (error) {
        alert(`Forensic Verification Error: ${error.message}`);
        console.error(error);
    } finally {
        idleState.style.display = 'flex';
        processingState.style.display = 'none';
    }
}

// Render Analysis Results
function renderResults(data) {
    const resultsContainer = document.getElementById('resultsContainer');
    resultsContainer.style.display = 'flex';

    // 1. Verdict & Status Pill
    const verdictCard = document.getElementById('verdictCard');
    const verdictHeadline = document.getElementById('verdictHeadline');
    const verdictPillText = document.getElementById('verdictPillText');
    const verdictSummary = document.getElementById('verdictSummaryText');
    const isFake = data.summary.overall_verdict.includes('Deepfake');

    if (isFake) {
        verdictCard.className = 'verdict-card verdict-deepfake';
        verdictHeadline.innerText = 'Deepfake Manipulation Detected';
        verdictPillText.innerText = 'SYNTHETIC ARTIFACTS CONFIRMED';
        verdictSummary.innerText = `Temporal face analysis detected manipulated boundaries across ${data.summary.fake_frames_count} of ${data.summary.total_sampled_frames} sampled frames.`;
    } else {
        verdictCard.className = 'verdict-card verdict-authentic';
        verdictHeadline.innerText = 'Authentic Video Stream';
        verdictPillText.innerText = 'VERIFIED AUTHENTIC';
        verdictSummary.innerText = 'No significant synthetic blending artifacts or facial boundary manipulation detected across analyzed frames.';
    }

    // KPIs
    document.getElementById('kpiConfidence').innerText = `${data.summary.overall_confidence_pct}%`;
    document.getElementById('kpiRisk').innerText = data.summary.risk_level;
    document.getElementById('kpiRatio').innerText = `${data.summary.fake_frames_count} / ${data.summary.total_sampled_frames} frames`;

    // PDF Report Link
    const pdfBtn = document.getElementById('downloadPdfBtn');
    pdfBtn.href = `/api/v1/report/${data.report_id}`;

    // 2. Timeline Chart
    renderTimelineChart(data.timeline);

    // 3. Populate Frame Inspector
    populateFrameSelector(data.timeline);

    // 4. Metadata Table
    const meta = data.video_metadata;
    document.getElementById('metaFilename').innerText = meta.filename;
    document.getElementById('metaFileSize').innerText = `${meta.file_size_mb} MB`;
    document.getElementById('metaHash').innerText = meta.sha256_hash;
    document.getElementById('metaDurationFps').innerText = `${meta.duration_sec}s @ ${meta.fps} FPS`;
    document.getElementById('metaResolution').innerText = meta.resolution;

    // Smooth scroll to results
    verdictCard.scrollIntoView({ behavior: 'smooth' });
}

// Render Refined Chart.js Timeline
function renderTimelineChart(timeline) {
    const ctx = document.getElementById('timelineChart').getContext('2d');

    const labels = timeline.map(f => `${f.timestamp_sec}s`);
    const scores = timeline.map(f => (f.prediction_score * 100).toFixed(1));
    const pointColors = timeline.map(f => f.verdict === 'Deepfake' ? '#E11D48' : '#10B981');

    if (timelineChart) {
        timelineChart.destroy();
    }

    timelineChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'Authenticity Probability (%)',
                data: scores,
                borderColor: '#2563EB',
                backgroundColor: 'rgba(37, 99, 235, 0.08)',
                borderWidth: 1.75,
                fill: true,
                pointBackgroundColor: pointColors,
                pointBorderColor: '#111827',
                pointRadius: 4,
                pointHoverRadius: 6,
                tension: 0.2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: {
                    min: 0,
                    max: 100,
                    ticks: {
                        color: '#6B7280',
                        font: { family: 'Inter', size: 10 },
                        callback: val => `${val}%`
                    },
                    grid: { color: 'rgba(255, 255, 255, 0.04)' }
                },
                x: {
                    ticks: {
                        color: '#6B7280',
                        font: { family: 'Inter', size: 10 }
                    },
                    grid: { display: false }
                }
            },
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: '#111827',
                    titleColor: '#F9FAFB',
                    bodyColor: '#9CA3AF',
                    borderColor: 'rgba(255, 255, 255, 0.1)',
                    borderWidth: 1,
                    padding: 10,
                    cornerRadius: 6,
                    displayColors: false,
                    callbacks: {
                        label: (ctx) => {
                            const val = ctx.parsed.y;
                            return val <= 50 ? `Synthetic Risk: ${(100 - val).toFixed(1)}%` : `Authentic: ${val}%`;
                        }
                    }
                }
            },
            onClick: (event, elements) => {
                if (elements.length > 0) {
                    const idx = elements[0].index;
                    document.getElementById('frameDropdown').selectedIndex = idx;
                    displayFrameEvidence(timeline[idx]);
                }
            }
        }
    });
}

// Populate Frame Selector Dropdown
function populateFrameSelector(timeline) {
    const select = document.getElementById('frameDropdown');
    select.innerHTML = '';

    timeline.forEach((frame, i) => {
        const opt = document.createElement('option');
        opt.value = i;
        const tag = frame.verdict === 'Deepfake' ? '[FLAGGED]' : (frame.face_detected ? '[VERIFIED]' : '[NO FACE]');
        opt.innerText = `${tag} Frame #${frame.frame_index} (${frame.timestamp_sec}s) — ${frame.verdict} (${frame.confidence_pct}%)`;
        select.appendChild(opt);
    });

    select.addEventListener('change', (e) => {
        const frame = timeline[e.target.value];
        displayFrameEvidence(frame);
    });

    // Display first analyzed face frame by default
    const firstFace = timeline.find(f => f.face_detected) || timeline[0];
    displayFrameEvidence(firstFace);

    // Heatmap Overlay Toggle
    document.getElementById('toggleHeatmapBtn').onclick = () => {
        showHeatmap = !showHeatmap;
        const gradImg = document.getElementById('gradCamImg');
        gradImg.style.opacity = showHeatmap ? '1' : '0.15';
    };
}

// Display Evidence in Inspector
function displayFrameEvidence(frame) {
    const rawImg = document.getElementById('rawFaceImg');
    const gradImg = document.getElementById('gradCamImg');

    if (frame.face_crop_base64) {
        rawImg.src = frame.face_crop_base64;
        gradImg.src = frame.gradcam_base64 || frame.face_crop_base64;
    } else {
        rawImg.src = '';
        gradImg.src = '';
    }

    document.getElementById('telemetryTimestamp').innerText = `${frame.timestamp_sec}s`;
    document.getElementById('telemetryVerdict').innerText = frame.verdict;
    document.getElementById('telemetryConfidence').innerText = `${frame.confidence_pct}%`;
}
