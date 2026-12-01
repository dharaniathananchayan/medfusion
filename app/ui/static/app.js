/* =========================================================
   MedFusion AI — Unified Assistant Interface & Workflow JS
   Light Mode Only • Multimodal Chatbot, Evidence Cards & Triage
   ========================================================= */

const state = {
  sampleCases: [],
  selectedSampleId: null,
  uploadedImageFile: null,
  uploadedImageName: null,
  origImageB64: null,
  claheImageB64: null,
  imageMeta: null,
  imageAlreadyAnalyzed: false,
  activeClinicalContext: null,
};

/* ================= HELPERS ================= */
function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function renderMarkdown(md) {
  if (!md) return '';
  const lines = escapeHtml(md).split('\n');
  let html = '';
  let inUl = false;
  let inOl = false;

  const closeLists = () => {
    if (inUl) { html += '</ul>'; inUl = false; }
    if (inOl) { html += '</ol>'; inOl = false; }
  };

  const fmt = (s) =>
    s.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
     .replace(/\*(.+?)\*/g, '<em>$1</em>')
     .replace(/`(.+?)`/g, '<code>$1</code>');

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      closeLists();
      continue;
    }
    if (line.startsWith('### ')) {
      closeLists();
      html += `<h3>${fmt(line.slice(4))}</h3>`;
    } else if (line.startsWith('- ') || line.startsWith('• ')) {
      if (inOl) { html += '</ol>'; inOl = false; }
      if (!inUl) { html += '<ul>'; inUl = true; }
      html += `<li>${fmt(line.slice(2))}</li>`;
    } else if (/^\d+\.\s+/.test(line)) {
      if (inUl) { html += '</ul>'; inUl = false; }
      if (!inOl) { html += '<ol>'; inOl = true; }
      html += `<li>${fmt(line.replace(/^\d+\.\s+/, ''))}</li>`;
    } else {
      closeLists();
      html += `<p>${fmt(line)}</p>`;
    }
  }
  closeLists();
  return html;
}

function highlightPhiTokens(text) {
  return escapeHtml(text || '').replace(/\[([A-Z_]+)\]/g, '<span class="phi-tag">[$1]</span>');
}

let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2600);
}

function hideWelcome() {
  const w = document.getElementById('welcomeCard');
  if (w) w.style.display = 'none';
}

/* ================= SYSTEM HEALTH ================= */
async function loadHealth() {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error('offline');
    document.getElementById('healthDot').classList.add('online');
    document.getElementById('healthText').textContent = 'Assistant Ready';
  } catch {
    document.getElementById('healthText').textContent = 'Server Offline';
  }
}

/* ================= SAMPLE CASES ================= */
async function loadSampleCases() {
  try {
    const res = await fetch('/api/sample-cases');
    const data = await res.json();
    state.sampleCases = data.cases || [];
    renderSamplePills();
  } catch {
    showToast('Could not load preset cases.');
  }
}

function renderSamplePills() {
  const shortLabels = {
    pneumonia: 'Pneumonia',
    cardiomegaly: 'Heart Failure',
    normal: 'Normal'
  };
  const wrap = document.getElementById('sampleCasePills');
  wrap.innerHTML = state.sampleCases.map(c => `
    <button type="button" class="sample-pill-btn ${state.selectedSampleId === c.id ? 'active' : ''}" data-case-id="${escapeHtml(c.id)}">
      <span class="sample-pill-name">${escapeHtml(shortLabels[c.id] || c.title)}</span>
      <span class="acuity-dot-tag ${escapeHtml(c.expected_acuity)}">${escapeHtml(c.expected_acuity)}</span>
    </button>
  `).join('');

  wrap.querySelectorAll('.sample-pill-btn').forEach(btn => {
    btn.addEventListener('click', () => loadPresetCase(btn.dataset.caseId, true));
  });
}

function loadPresetCase(caseId, autoAnalyze = false) {
  const c = state.sampleCases.find(item => item.id === caseId);
  if (!c) return;

  state.selectedSampleId = c.id;
  state.uploadedImageFile = null;
  state.uploadedImageName = `${c.title} (Preset Radiograph)`;
  state.origImageB64 = c.original_image_b64;
  state.claheImageB64 = c.clahe_image_b64;
  state.imageMeta = c.metadata;
  state.imageAlreadyAnalyzed = false;

  document.getElementById('clinicalNotesInput').value = c.report_text;
  renderSamplePills();
  updateImagePreviewUI();
  updateComposerAttachments();

  if (autoAnalyze) {
    runMultimodalTurn(c.default_query);
  }
}

/* ================= IMAGE & FILE HANDLING ================= */
function updateImagePreviewUI() {
  const card = document.getElementById('imageRefCard');
  const label = document.getElementById('uploadedImageLabel');
  const claheOn = document.getElementById('claheToggle').checked;

  if (state.origImageB64 || state.claheImageB64) {
    card.style.display = 'block';
    document.getElementById('attachedImagePreview').src = claheOn ? (state.claheImageB64 || state.origImageB64) : (state.origImageB64 || state.claheImageB64);
    document.getElementById('imageModalityMeta').textContent = `${state.imageMeta?.modality || 'IMAGE'} • ${state.imageMeta?.body_part || 'RADIOLOGY'}`;
    document.getElementById('imageDimMeta').textContent = `${state.imageMeta?.rows || 256} × ${state.imageMeta?.columns || 256}`;
    document.getElementById('imageClaheMeta').textContent = claheOn ? 'CLAHE ON' : 'CLAHE OFF';
    label.textContent = state.uploadedImageName || 'Medical image attached';
  } else {
    card.style.display = 'none';
    label.textContent = 'Upload X-Ray / DICOM (.dcm, .png, .jpg)';
  }
}

function updateComposerAttachments() {
  const bar = document.getElementById('composerAttachments');
  const chips = [];
  if (state.uploadedImageName) {
    chips.push(`<span class="attach-chip">Image: ${escapeHtml(state.uploadedImageName)}</span>`);
  }
  const hasNotes = document.getElementById('clinicalNotesInput').value.trim().length > 0;
  if (hasNotes) {
    chips.push('<span class="attach-chip">Clinical EHR Note Attached</span>');
  }
  if (chips.length) {
    bar.style.display = 'flex';
    bar.innerHTML = chips.join('');
  } else {
    bar.style.display = 'none';
    bar.innerHTML = '';
  }
}

async function handleImageUpload(file) {
  if (!file) return;
  state.uploadedImageFile = file;
  state.selectedSampleId = null;
  state.uploadedImageName = file.name;
  state.imageAlreadyAnalyzed = false;
  renderSamplePills();

  const fd = new FormData();
  fd.append('file', file);
  fd.append('enhance_clahe', document.getElementById('claheToggle').checked ? 'true' : 'false');

  try {
    const res = await fetch('/api/upload/image', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.origImageB64 = data.original_image_b64;
    state.claheImageB64 = data.processed_image_b64;
    state.imageMeta = data.metadata;
    updateImagePreviewUI();
    updateComposerAttachments();
    showToast(`Attached ${file.name}`);
  } catch (err) {
    showToast(`Could not load image: ${err.message}`);
  }
}

/* ================= DYNAMIC TRIAGE SIDEBAR ================= */
function updateSidebarTriage(triage, entities) {
  if (!triage) return;
  const card = document.getElementById('triageCard');
  card.className = `card triage-card ${triage.triage_level}`;

  const badge = document.getElementById('sidebarTriageBadge');
  badge.className = `triage-badge ${triage.triage_level}`;
  badge.textContent = triage.triage_level;

  document.getElementById('sidebarTriageUrgency').textContent = triage.urgency;

  // Vitals mini strip
  const vitals = entities?.vital_signs || {};
  const vitalSpecs = [
    { key: 'spo2', label: 'SpO₂', unit: '%', alert: v => parseFloat(v) < 94 },
    { key: 'heart_rate', label: 'HR', unit: 'bpm', alert: v => parseFloat(v) > 105 },
    { key: 'blood_pressure', label: 'BP', unit: '', alert: v => parseFloat(String(v).split('/')[0]) >= 150 },
    { key: 'temperature', label: 'Temp', unit: '°C', alert: v => parseFloat(v) >= 38.0 },
    { key: 'respiratory_rate', label: 'RR', unit: '/m', alert: v => parseFloat(v) >= 22 },
  ];
  document.getElementById('sidebarVitalsGrid').innerHTML = vitalSpecs
    .filter(s => vitals[s.key] !== undefined)
    .map(s => `<span class="vital-pill ${s.alert(vitals[s.key]) ? 'alert' : ''}">${s.label}: ${escapeHtml(vitals[s.key])}${s.unit}</span>`)
    .join('');

  document.getElementById('sidebarTriageReasons').innerHTML = (triage.justification || [])
    .map(r => `<li>${escapeHtml(r)}</li>`).join('');
}

/* ================= CHAT STREAM RENDERING ================= */
function appendUserMessage(text, attachLabel = null) {
  hideWelcome();
  const stream = document.getElementById('chatStream');
  const row = document.createElement('div');
  row.className = 'msg-row user';
  row.innerHTML = `
    <div class="msg-avatar">DR</div>
    <div class="user-bubble">
      <div>${escapeHtml(text)}</div>
      ${attachLabel ? `<div class="user-attach-tag">${escapeHtml(attachLabel)}</div>` : ''}
    </div>
  `;
  stream.appendChild(row);
  stream.scrollTop = stream.scrollHeight;
}

function appendLoadingCard(label) {
  hideWelcome();
  const stream = document.getElementById('chatStream');
  const row = document.createElement('div');
  row.className = 'msg-row assistant';
  row.innerHTML = `
    <div class="msg-avatar">AI</div>
    <div class="assistant-card">
      <p style="color:var(--text-muted);font-size:13px;">${escapeHtml(label)}</p>
    </div>
  `;
  stream.appendChild(row);
  stream.scrollTop = stream.scrollHeight;
  return row;
}

function populateEvidenceCard(row, payload) {
  const card = row.querySelector('.assistant-card');
  const triage = payload.triage;
  const textAnalysis = payload.text_analysis;
  const imgAnalysis = payload.image_analysis;
  const preds = (imgAnalysis?.predictions || []).slice(0, 4);
  const entities = textAnalysis?.entities || {};
  const followUps = payload.follow_up_questions || [];
  const synthesisText = payload.synthesis_report || payload.response || '';
  const refImg = payload.processed_image_b64 || payload.original_image_b64 || null;

  // 1. Dynamic Triage Strip
  const triageHtml = triage ? `
    <div class="inline-triage-strip ${escapeHtml(triage.triage_level)}">
      <div class="inline-triage-left">
        <span class="triage-badge ${escapeHtml(triage.triage_level)}">${escapeHtml(triage.triage_level)}</span>
        <span class="inline-triage-text">${escapeHtml(triage.urgency)}</span>
      </div>
      <span style="font-size:11.5px;color:var(--text-secondary);">${escapeHtml((triage.justification || [])[0] || '')}</span>
    </div>
  ` : '';

  // 2. Referenced Analyzed Image + BiomedCLIP Scores
  const imageEvidenceHtml = (refImg && preds.length) ? `
    <div class="evidence-grid">
      <div class="evidence-img-box">
        <img src="${refImg}" alt="Analyzed clinical radiograph reference" />
        <div class="evidence-caption">${escapeHtml(imgAnalysis.metadata?.modality || 'Radiograph')} • ${escapeHtml(imgAnalysis.metadata?.rows || 256)}×${escapeHtml(imgAnalysis.metadata?.columns || 256)}</div>
      </div>
      <div>
        <div class="evidence-subhead">Analyzed Image Evidence (BiomedCLIP Zero-Shot)</div>
        <div class="prob-list">
          ${preds.map((p, i) => `
            <div class="prob-row ${i === 0 ? 'top' : ''}">
              <div class="prob-row-head">
                <span class="prob-name">${escapeHtml(p.condition)}</span>
                <span class="prob-val">${Number(p.probability).toFixed(1)}%</span>
              </div>
              <div class="prob-bar-bg">
                <div class="prob-bar-fill" style="width:${Math.min(100, Math.max(3, p.probability))}%"></div>
              </div>
            </div>
          `).join('')}
        </div>
      </div>
    </div>
  ` : '';

  // 3. Clinical Synthesis Body
  const synthesisHtml = `<div class="synthesis-body">${renderMarkdown(synthesisText)}</div>`;

  // 4. Contextual Textual Clinical Evidence (Expandable)
  const allPills = [
    ...(entities.acuity_indicators || []).map(v => `<span class="entity-pill alert">${escapeHtml(v)}</span>`),
    ...(entities.symptoms || []).map(v => `<span class="entity-pill symptom">${escapeHtml(v)}</span>`),
    ...(entities.radiological_findings || []).map(v => `<span class="entity-pill finding">${escapeHtml(v)}</span>`),
    ...(entities.anatomical_sites || []).map(v => `<span class="entity-pill">${escapeHtml(v)}</span>`),
    ...(entities.medications || []).map(v => `<span class="entity-pill">${escapeHtml(v)}</span>`),
  ];

  const hasTextEvidence = allPills.length > 0 || (textAnalysis?.sanitized_text && textAnalysis.sanitized_text.length > 15);
  const contextEvidenceHtml = hasTextEvidence ? `
    <details class="context-details">
      <summary>
        <span>Contextual Textual Clinical Data &amp; Extracted Entities (${allPills.length} concepts • ${(textAnalysis?.redactions || []).length} PHI redacted)</span>
        <span style="color:var(--primary);font-size:11.5px;">View Evidence ▾</span>
      </summary>
      <div class="context-details-body">
        ${allPills.length ? `<div class="entity-cloud">${allPills.join('')}</div>` : ''}
        ${textAnalysis?.sanitized_text ? `<div class="sanitized-excerpt">${highlightPhiTokens(textAnalysis.sanitized_text)}</div>` : ''}
      </div>
    </details>
  ` : '';

  // 5. Adaptive Follow-Up Questions
  const followUpHtml = followUps.length ? `
    <div class="followup-box">
      <div class="followup-heading">Adaptive Follow-Up Questions</div>
      <div class="followup-row">
        ${followUps.map(q => `<button type="button" class="followup-chip adaptive-q-btn" data-q="${escapeHtml(q)}">${escapeHtml(q)}</button>`).join('')}
      </div>
    </div>
  ` : '';

  card.innerHTML = triageHtml + imageEvidenceHtml + synthesisHtml + contextEvidenceHtml + followUpHtml;

  card.querySelectorAll('.adaptive-q-btn').forEach(btn => {
    btn.addEventListener('click', () => handleClinicianSubmit(btn.dataset.q, true));
  });

  const stream = document.getElementById('chatStream');
  stream.scrollTop = stream.scrollHeight;
}

/* ================= MULTIMODAL & FOLLOW-UP EXECUTION ================= */
async function runMultimodalTurn(userQuestion) {
  const reportText = document.getElementById('clinicalNotesInput').value.trim();
  const hasImage = Boolean(state.uploadedImageFile || state.selectedSampleId);
  const query = (userQuestion || '').trim() || 'Interpret this medical image and correlate with the clinical data for triage.';

  if (!reportText && !hasImage) {
    showToast('Please upload a medical file, select a preset case, or enter clinical notes.');
    return;
  }

  const attachDesc = [
    state.uploadedImageName ? `Image: ${state.uploadedImageName}` : null,
    reportText ? 'Clinical EHR Note' : null
  ].filter(Boolean).join(' • ');

  appendUserMessage(query, attachDesc || null);
  const loadingRow = appendLoadingCard('Analyzing multimodal clinical evidence (BiomedCLIP + HIPAA De-ID + HF LLM)...');

  const btn = document.getElementById('runMultimodalBtn');
  btn.disabled = true;

  try {
    const fd = new FormData();
    fd.append('report_text', reportText || query);
    fd.append('user_query', query);
    fd.append('enhance_clahe', document.getElementById('claheToggle').checked ? 'true' : 'false');
    if (state.uploadedImageFile) {
      fd.append('image_file', state.uploadedImageFile);
    } else if (state.selectedSampleId) {
      fd.append('sample_case_id', state.selectedSampleId);
    }

    const res = await fetch('/api/analyze/multimodal', { method: 'POST', body: fd });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const data = await res.json();

    if (data.original_image_b64) state.origImageB64 = data.original_image_b64;
    if (data.processed_image_b64) state.claheImageB64 = data.processed_image_b64;
    state.imageAlreadyAnalyzed = true;
    updateImagePreviewUI();

    state.activeClinicalContext = `Clinical Report:\n${data.text_analysis.sanitized_text}\nTop Image Finding: ${data.image_analysis.top_condition} (${data.image_analysis.top_probability}%)\nCurrent Triage: ${data.triage.triage_level}`;

    updateSidebarTriage(data.triage, data.text_analysis.entities);
    populateEvidenceCard(loadingRow, data);
  } catch (err) {
    loadingRow.querySelector('.assistant-card').innerHTML = `<p style="color:var(--emergent);">Analysis error: ${escapeHtml(err.message)}</p>`;
  } finally {
    btn.disabled = false;
  }
}

async function handleClinicianSubmit(questionText, isFollowUp = false) {
  const query = (questionText || '').trim();
  if (!query) return;

  const hasImage = Boolean(state.uploadedImageFile || state.selectedSampleId);
  const notes = document.getElementById('clinicalNotesInput').value.trim();

  // If an image is attached and hasn't been analyzed yet (and this isn't a pure text follow-up), run full multimodal analysis
  if (hasImage && !state.imageAlreadyAnalyzed && !isFollowUp) {
    return runMultimodalTurn(query);
  }

  appendUserMessage(query);
  const loadingRow = appendLoadingCard('Synthesizing evidence-based clinical response & updating triage guidance...');

  try {
    const contextParts = [];
    if (state.activeClinicalContext) contextParts.push(state.activeClinicalContext);
    else if (notes) contextParts.push(notes);

    const res = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query,
        context: contextParts.join('\n\n') || null
      })
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    updateSidebarTriage(data.triage, data.text_analysis?.entities);
    populateEvidenceCard(loadingRow, data);
  } catch (err) {
    loadingRow.querySelector('.assistant-card').innerHTML = `<p style="color:var(--emergent);">Query failed: ${escapeHtml(err.message)}</p>`;
  }
}

function resetSession() {
  state.selectedSampleId = null;
  state.uploadedImageFile = null;
  state.uploadedImageName = null;
  state.origImageB64 = null;
  state.claheImageB64 = null;
  state.imageMeta = null;
  state.imageAlreadyAnalyzed = false;
  state.activeClinicalContext = null;

  document.getElementById('clinicalNotesInput').value = '';
  document.getElementById('imageFileInput').value = '';
  document.getElementById('reportFileInput').value = '';
  renderSamplePills();
  updateImagePreviewUI();
  updateComposerAttachments();

  // Reset sidebar triage card
  const tCard = document.getElementById('triageCard');
  tCard.className = 'card triage-card';
  const badge = document.getElementById('sidebarTriageBadge');
  badge.className = 'triage-badge neutral';
  badge.textContent = 'PENDING';
  document.getElementById('sidebarTriageUrgency').textContent = 'Upload clinical files or pose a question to compute real-time triage priority.';
  document.getElementById('sidebarVitalsGrid').innerHTML = '';
  document.getElementById('sidebarTriageReasons').innerHTML = '';

  // Remove messages and restore welcome card
  const stream = document.getElementById('chatStream');
  stream.querySelectorAll('.msg-row').forEach(el => el.remove());
  const w = document.getElementById('welcomeCard');
  if (w) w.style.display = 'block';
  showToast('Started new clinical session');
}

/* ================= BOOTSTRAP ================= */
document.addEventListener('DOMContentLoaded', () => {
  loadHealth();
  loadSampleCases();

  // Image upload dropzone + composer clip icon
  const dropzone = document.getElementById('imageDropzone');
  const imgInput = document.getElementById('imageFileInput');
  dropzone.addEventListener('click', () => imgInput.click());
  document.getElementById('composerAttachImgBtn').addEventListener('click', () => imgInput.click());
  imgInput.addEventListener('change', () => handleImageUpload(imgInput.files[0]));

  dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
  dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone.addEventListener('drop', e => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    handleImageUpload(e.dataTransfer.files[0]);
  });

  // Remove image
  document.getElementById('removeImageBtn').addEventListener('click', () => {
    state.uploadedImageFile = null;
    state.selectedSampleId = null;
    state.uploadedImageName = null;
    state.origImageB64 = null;
    state.claheImageB64 = null;
    state.imageMeta = null;
    state.imageAlreadyAnalyzed = false;
    imgInput.value = '';
    renderSamplePills();
    updateImagePreviewUI();
    updateComposerAttachments();
  });

  // CLAHE toggle
  document.getElementById('claheToggle').addEventListener('change', () => {
    state.imageAlreadyAnalyzed = false;
    updateImagePreviewUI();
  });

  // Text report upload
  document.getElementById('reportFileInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    document.getElementById('clinicalNotesInput').value = await file.text();
    state.imageAlreadyAnalyzed = false;
    updateComposerAttachments();
    showToast(`Loaded clinical note: ${file.name}`);
  });

  document.getElementById('clinicalNotesInput').addEventListener('input', updateComposerAttachments);

  // Analyze button
  document.getElementById('runMultimodalBtn').addEventListener('click', () => {
    const customQ = document.getElementById('chatInput').value.trim();
    document.getElementById('chatInput').value = '';
    runMultimodalTurn(customQ);
  });

  // Chat composer submit
  document.getElementById('chatForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const input = document.getElementById('chatInput');
    const q = input.value;
    input.value = '';
    handleClinicianSubmit(q, false);
  });

  // Starter chips
  document.querySelectorAll('.starter-trigger').forEach(btn => {
    btn.addEventListener('click', () => loadPresetCase(btn.dataset.case, true));
  });
  document.querySelectorAll('.starter-prompt').forEach(btn => {
    btn.addEventListener('click', () => handleClinicianSubmit(btn.dataset.prompt, true));
  });

  // New Session
  document.getElementById('newSessionBtn').addEventListener('click', resetSession);
});
