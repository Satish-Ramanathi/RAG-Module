// State Management
const state = {
    provider: 'gemini',
    apiKey: 'DEFAULT_PLACEHOLDER_KEY',
    searchType: 'vector',
    chunkSize: 500,
    chunkOverlap: 100,
    topK: 3,
    model: 'gemini-3.5-flash',
    documents: []
};

// UI Elements
const elements = {
    providerSelect: document.getElementById('providerSelect'),
    apiKeyGroup: document.getElementById('apiKeyGroup'),
    apiKeyInput: document.getElementById('apiKeyInput'),
    modelSelectGroup: document.getElementById('modelSelectGroup'),
    modelSelect: document.getElementById('modelSelect'),
    searchTypeSelect: document.getElementById('searchTypeSelect'),
    searchHelperText: document.getElementById('searchHelperText'),
    
    chunkSizeSlider: document.getElementById('chunkSizeSlider'),
    chunkSizeVal: document.getElementById('chunkSizeVal'),
    chunkOverlapSlider: document.getElementById('chunkOverlapSlider'),
    chunkOverlapVal: document.getElementById('chunkOverlapVal'),
    topKSlider: document.getElementById('topKSlider'),
    topKVal: document.getElementById('topKVal'),
    
    dropzone: document.getElementById('dropzone'),
    browseBtn: document.getElementById('browseBtn'),
    fileInput: document.getElementById('fileInput'),
    fileList: document.getElementById('fileList'),
    fileCount: document.getElementById('fileCount'),
    
    chatMessages: document.getElementById('chatMessages'),
    chatForm: document.getElementById('chatForm'),
    chatInput: document.getElementById('chatInput'),
    chatSubtext: document.getElementById('chatSubtext'),
    clearChatBtn: document.getElementById('clearChatBtn'),
    
    metricLatency: document.getElementById('metricLatency'),
    metricChunks: document.getElementById('metricChunks'),
    metricMethod: document.getElementById('metricMethod'),
    inspectorSources: document.getElementById('inspectorSources'),
    
    statusIndicator: document.getElementById('statusIndicator'),
    statusText: document.getElementById('statusText'),
    toastContainer: document.getElementById('toastContainer')
};

// Models Available
const PROVIDER_MODELS = {
    gemini: [
        { value: 'gemini-3.5-flash', label: 'Gemini 3.5 Flash (Fast, Recommended)' },
        { value: 'gemini-3.6-flash', label: 'Gemini 3.6 Flash (Cutting-edge)' },
        { value: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash Lite (Lightweight)' }
    ],
    openai: [
        { value: 'gpt-4o-mini', label: 'GPT-4o Mini (Cost-Effective, Recommended)' },
        { value: 'gpt-4o', label: 'GPT-4o (High Intelligence)' }
    ],
    offline: [
        { value: 'offline', label: 'Local Mock Generator' }
    ]
};

// ----------------------------------------------------
// Core Initialization
// ----------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
    initEventListeners();
    loadSavedSettings();
    updateUIFromSettings();
    fetchDocuments();
    checkBackendHealth();
});

function initEventListeners() {
    // Sliders
    elements.chunkSizeSlider.addEventListener('input', (e) => {
        state.chunkSize = parseInt(e.target.value);
        elements.chunkSizeVal.textContent = `${state.chunkSize} ch`;
    });
    
    elements.chunkOverlapSlider.addEventListener('input', (e) => {
        state.chunkOverlap = parseInt(e.target.value);
        elements.chunkOverlapVal.textContent = `${state.chunkOverlap} ch`;
    });
    
    elements.topKSlider.addEventListener('input', (e) => {
        state.topK = parseInt(e.target.value);
        elements.topKVal.textContent = state.topK;
    });

    // Provider Changes
    elements.providerSelect.addEventListener('change', (e) => {
        state.provider = e.target.value;
        saveSetting('provider', state.provider);
        updateUIFromSettings();
    });

    elements.apiKeyInput.addEventListener('input', (e) => {
        state.apiKey = e.target.value;
        saveSetting('apiKey', state.apiKey);
    });

    elements.modelSelect.addEventListener('change', (e) => {
        state.model = e.target.value;
        saveSetting('model', state.model);
    });

    elements.searchTypeSelect.addEventListener('change', (e) => {
        state.searchType = e.target.value;
        saveSetting('searchType', state.searchType);
        updateUIFromSettings();
    });

    // Drag and Drop
    elements.dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.dropzone.classList.add('dragover');
    });

    elements.dropzone.addEventListener('dragleave', (e) => {
        if (!elements.dropzone.contains(e.relatedTarget)) {
            elements.dropzone.classList.remove('dragover');
        }
    });

    elements.dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.dropzone.classList.remove('dragover');
        const files = Array.from(e.dataTransfer.files);
        if (files.length > 0) {
            handleMultiFileUpload(files);
        }
    });

    elements.browseBtn.addEventListener('click', () => {
        elements.fileInput.click();
    });

    elements.fileInput.addEventListener('change', (e) => {
        const files = Array.from(e.target.files);
        if (files.length > 0) {
            handleMultiFileUpload(files);
        }
    });

    // Chat submit
    elements.chatForm.addEventListener('submit', (e) => {
        e.preventDefault();
        handleChatSubmit();
    });

    // Auto-expand textarea
    elements.chatInput.addEventListener('input', function() {
        this.style.height = 'auto';
        this.style.height = (this.scrollHeight - 10) + 'px';
    });

    // Clear Chat
    elements.clearChatBtn.addEventListener('click', () => {
        elements.chatMessages.innerHTML = `
            <div class="message system">
                <div class="message-avatar">🤖</div>
                <div class="message-content">
                    <p>Chat cleared. Ready for your questions based on indexed documents!</p>
                </div>
            </div>
        `;
        showToast('Chat history cleared', 'info');
    });
}

// ----------------------------------------------------
// Health Check & Sync Settings
// ----------------------------------------------------

async function checkBackendHealth() {
    try {
        const response = await fetch('/api/documents');
        if (response.ok) {
            elements.statusIndicator.className = 'status-indicator online';
            elements.statusText.textContent = 'System Ready';
        } else {
            throw new Error();
        }
    } catch (e) {
        elements.statusIndicator.className = 'status-indicator error';
        elements.statusText.textContent = 'Server Offline';
        showToast('Cannot connect to Python backend server. Make sure app.py is running on port 5000.', 'error');
    }
}

function loadSavedSettings() {
    const storedKey = localStorage.getItem('rag_apiKey');
    // If no key is stored or it's empty, default to the user's provided API key
    if (!storedKey) {
        state.apiKey = 'DEFAULT_PLACEHOLDER_KEY';
        state.provider = 'gemini';
        state.searchType = 'vector';
        state.model = 'gemini-3.5-flash';
        
        localStorage.setItem('rag_apiKey', state.apiKey);
        localStorage.setItem('rag_provider', state.provider);
        localStorage.setItem('rag_searchType', state.searchType);
        localStorage.setItem('rag_model', state.model);
    } else {
        state.apiKey = storedKey;
        state.provider = localStorage.getItem('rag_provider') || 'gemini';
        state.searchType = localStorage.getItem('rag_searchType') || 'vector';
        state.model = localStorage.getItem('rag_model') || 'gemini-3.5-flash';
    }
}

function saveSetting(key, val) {
    localStorage.setItem(`rag_${key}`, val);
}

function updateUIFromSettings() {
    elements.providerSelect.value = state.provider;
    elements.apiKeyInput.value = state.apiKey;
    elements.searchTypeSelect.value = state.searchType;

    // Show/Hide API Key Inputs based on Provider
    if (state.provider === 'offline') {
        elements.apiKeyGroup.style.display = 'none';
        elements.modelSelectGroup.style.display = 'none';
        elements.searchHelperText.textContent = 'Uses lexical keyword parsing. Works completely offline.';
    } else {
        elements.apiKeyGroup.style.display = 'block';
        elements.modelSelectGroup.style.display = 'block';
        elements.searchHelperText.textContent = state.searchType === 'vector' 
            ? 'Uses dense semantic vectors. Requires active LLM API Key.'
            : 'Uses lexical parsing, but answers generated by online LLM.';

        // Populate models list
        elements.modelSelect.innerHTML = '';
        const models = PROVIDER_MODELS[state.provider] || [];
        models.forEach(modelOpt => {
            const opt = document.createElement('option');
            opt.value = modelOpt.value;
            opt.textContent = modelOpt.label;
            elements.modelSelect.appendChild(opt);
        });

        // Set active model
        const savedModel = localStorage.getItem('rag_model');
        if (savedModel && models.some(m => m.value === savedModel)) {
            state.model = savedModel;
            elements.modelSelect.value = savedModel;
        } else {
            state.model = models[0]?.value || '';
            elements.modelSelect.value = state.model;
            saveSetting('model', state.model);
        }
    }

    // Update Subtext on Chat Panel
    const providerName = state.provider === 'offline' ? 'Offline' : (state.provider === 'gemini' ? 'Gemini' : 'OpenAI');
    const searchName = state.searchType === 'keyword' ? 'Keyword' : 'Vector';
    elements.chatSubtext.textContent = `${providerName} Mode • Retrieval: ${searchName}`;
}

// ----------------------------------------------------
// File Upload & List Functions
// ----------------------------------------------------

async function fetchDocuments() {
    try {
        const res = await fetch('/api/documents');
        const data = await res.json();
        if (data.success) {
            state.documents = data.documents;
            renderDocumentList();
        }
    } catch (e) {
        console.error("Failed to load documents", e);
    }
}

function renderDocumentList() {
    elements.fileCount.textContent = state.documents.length;
    elements.fileList.innerHTML = '';

    if (state.documents.length === 0) {
        elements.fileList.innerHTML = '<li class="empty-state" style="padding: 10px; font-size:11px;">No documents indexed yet.</li>';
        return;
    }

    state.documents.forEach(doc => {
        const li = document.createElement('li');
        li.className = 'file-item';
        li.innerHTML = `
            <div class="file-info">
                <span class="file-name" title="${doc.filename}">${doc.filename}</span>
                <span class="file-chunks">${doc.chunks} chunk(s)</span>
            </div>
            <button class="delete-btn" data-id="${doc.id}" title="Remove Document">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="3 6 5 6 21 6"></polyline>
                    <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                    <line x1="10" y1="11" x2="10" y2="17"></line>
                    <line x1="14" y1="11" x2="14" y2="17"></line>
                </svg>
            </button>
        `;

        li.querySelector('.delete-btn').addEventListener('click', () => {
            deleteDocument(doc.id);
        });

        elements.fileList.appendChild(li);
    });
}

async function handleMultiFileUpload(files) {
    const allowedExtensions = ['.txt', '.md', '.csv', '.json', '.pdf'];
    const validFiles = files.filter(f => {
        const ext = f.name.substring(f.name.lastIndexOf('.')).toLowerCase();
        if (!allowedExtensions.includes(ext)) {
            showToast(`Skipped unsupported file: ${f.name}`, 'error');
            return false;
        }
        return true;
    });

    if (validFiles.length === 0) return;

    // Show progress area
    const progressArea = document.getElementById('uploadProgressArea');
    const progressList = document.getElementById('uploadProgressList');
    const progressLabel = document.getElementById('uploadProgressLabel');
    const progressCount = document.getElementById('uploadProgressCount');

    progressArea.style.display = 'block';
    progressList.innerHTML = '';
    elements.browseBtn.disabled = true;
    elements.dropzone.classList.add('uploading');

    // Create a row for each file
    const fileRows = {};
    validFiles.forEach((file, i) => {
        const row = document.createElement('div');
        row.className = 'upload-file-row';
        row.innerHTML = `
            <div class="upload-file-info">
                <span class="upload-file-name" title="${file.name}">${file.name}</span>
                <span class="upload-file-status pending" id="status-${i}">Queued</span>
            </div>
            <div class="upload-bar-wrap">
                <div class="upload-bar" id="bar-${i}" style="width:0%"></div>
            </div>
        `;
        progressList.appendChild(row);
        fileRows[i] = row;
    });

    let completed = 0;
    progressCount.textContent = `0/${validFiles.length}`;
    progressLabel.textContent = 'Uploading files...';

    // Process files one-by-one (sequential to avoid rate limits)
    for (let i = 0; i < validFiles.length; i++) {
        const file = validFiles[i];
        const statusEl = document.getElementById(`status-${i}`);
        const barEl = document.getElementById(`bar-${i}`);

        // Mark as uploading
        statusEl.textContent = 'Indexing...';
        statusEl.className = 'upload-file-status indexing';
        barEl.style.width = '30%';

        const formData = new FormData();
        formData.append('file', file);
        formData.append('chunk_size', state.chunkSize);
        formData.append('chunk_overlap', state.chunkOverlap);
        formData.append('provider', state.provider);
        formData.append('api_key', state.apiKey);

        try {
            barEl.style.width = '60%';
            const response = await fetch('/api/upload', { method: 'POST', body: formData });
            const data = await response.json();
            barEl.style.width = '100%';

            if (data.success) {
                const mode = data.document.embedding_mode;
                if (mode === 'vector') {
                    statusEl.textContent = `✓ ${data.document.chunks} chunks (vector)`;
                    statusEl.className = 'upload-file-status done';
                } else {
                    // Indexed but no embeddings — show a warning state
                    statusEl.textContent = `⚠ ${data.document.chunks} chunks (keyword only)`;
                    statusEl.className = 'upload-file-status warn';
                }
                fileRows[i].classList.add(mode === 'vector' ? 'success' : 'warn');
                if (data.warning) {
                    showToast(`${file.name}: ${data.warning}`, 'warning');
                }
            } else {
                statusEl.textContent = '✗ ' + (data.error || 'Failed');
                statusEl.className = 'upload-file-status failed';
                fileRows[i].classList.add('error');
            }
        } catch (e) {
            barEl.style.width = '100%';
            barEl.style.background = 'var(--error)';
            statusEl.textContent = '✗ Network Error';
            statusEl.className = 'upload-file-status failed';
        }


        completed++;
        progressCount.textContent = `${completed}/${validFiles.length}`;
    }

    progressLabel.textContent = `Done! ${completed} file(s) indexed.`;
    elements.browseBtn.disabled = false;
    elements.dropzone.classList.remove('uploading');
    elements.fileInput.value = '';
    fetchDocuments();

    // Hide progress area after 5 seconds
    setTimeout(() => {
        progressArea.style.display = 'none';
        progressList.innerHTML = '';
    }, 5000);
}

async function handleFileUpload(file) {
    await handleMultiFileUpload([file]);
}


async function deleteDocument(docId) {
    if (!confirm('Are you sure you want to remove this document from the database index?')) {
        return;
    }

    try {
        const response = await fetch(`/api/documents/${docId}`, {
            method: 'DELETE'
        });
        const data = await response.json();
        if (data.success) {
            showToast('Document removed successfully', 'success');
            fetchDocuments();
        } else {
            showToast(`Deletion failed: ${data.error}`, 'error');
        }
    } catch (e) {
        showToast('Error deleting document.', 'error');
    }
}

// ----------------------------------------------------
// Chat & RAG Query Execution
// ----------------------------------------------------

async function handleChatSubmit() {
    const queryText = elements.chatInput.value.trim();
    if (!queryText) return;

    // Reset input size
    elements.chatInput.value = '';
    elements.chatInput.style.height = 'auto';

    // Append User Message to Window
    appendMessage(queryText, 'user');
    scrollToBottom(elements.chatMessages);

    // Append Typing Indicator
    const typingBubble = appendTypingIndicator();
    scrollToBottom(elements.chatMessages);

    const startTime = performance.now();

    try {
        // Send request to RAG backend
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: queryText,
                provider: state.provider,
                api_key: state.apiKey,
                search_type: state.searchType,
                top_k: state.topK,
                temperature: 0.7,
                model: state.model
            })
        });

        const data = await response.json();
        typingBubble.remove();

        const latency = Math.round(performance.now() - startTime);

        if (data.success) {
            // Append LLM Response
            appendMessage(data.answer, 'assistant', data.citations);
            
            // Update RAG Inspector Panel
            updateInspector(latency, data.citations);
            
        } else {
            appendMessage(`⚠️ **Error processing query:** ${data.error}`, 'system');
        }
        scrollToBottom(elements.chatMessages);

    } catch (err) {
        typingBubble.remove();
        appendMessage('⚠️ **Network connection error.** Make sure the python backend server is running.', 'system');
        console.error(err);
        scrollToBottom(elements.chatMessages);
    }
}

// Helper: Custom Markdown & text renderer
function renderContentText(text) {
    if (!text) return '';
    
    let html = text
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;");

    // Replace code blocks: ```code```
    html = html.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');

    // Replace bold text: **text**
    html = html.replace(/\*\*([\s\S]*?)\*\*/g, '<strong>$1</strong>');

    // Replace bullet lists: * item
    html = html.replace(/^\*\s+(.*?)$/gm, '<li>$1</li>');
    // Wrap lists in ul
    html = html.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');

    // Replace double linebreaks with paragraphs
    html = html.replace(/\n\n/g, '</p><p>');
    // Replace single linebreaks with breaks
    html = html.replace(/\n/g, '<br>');

    // Cleanup empty paragraph tags
    html = `<p>${html}</p>`.replace(/<p><\/p>/g, '');
    
    return html;
}

function appendMessage(text, role, citations = []) {
    const msg = document.createElement('div');
    msg.className = `message ${role}`;
    
    const avatar = role === 'user' ? '👤' : (role === 'system' ? '⚠️' : '🤖');
    
    let citationsHtml = '';
    if (citations && citations.length > 0) {
        // Collect unique source document names
        const uniqueDocs = [...new Set(citations.map(c => c.filename))];
        citationsHtml = `
            <div class="message-citations">
                ${uniqueDocs.map(fname => `<span class="citation-tag" onclick="scrollToSource('${fname}')">📄 ${fname}</span>`).join('')}
            </div>
        `;
    }

    msg.innerHTML = `
        <div class="message-avatar">${avatar}</div>
        <div class="message-content">
            ${renderContentText(text)}
            ${citationsHtml}
        </div>
    `;
    
    elements.chatMessages.appendChild(msg);
}

function appendTypingIndicator() {
    const msg = document.createElement('div');
    msg.className = 'message assistant';
    msg.innerHTML = `
        <div class="message-avatar">🤖</div>
        <div class="message-content">
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        </div>
    `;
    elements.chatMessages.appendChild(msg);
    return msg;
}

// ----------------------------------------------------
// RAG Inspector Visualization
// ----------------------------------------------------

function updateInspector(latency, citations) {
    // 1. Update Metrics
    elements.metricLatency.textContent = `${latency} ms`;
    elements.metricChunks.textContent = citations.length;
    elements.metricMethod.textContent = state.searchType === 'keyword' ? 'Keyword' : 'Vector';

    // 2. Populates Sources List
    elements.inspectorSources.innerHTML = '';
    
    if (citations.length === 0) {
        elements.inspectorSources.innerHTML = `
            <div class="empty-state">
                <p>No matches found. Upload files or adjust parameters to retrieve content.</p>
            </div>
        `;
        return;
    }

    citations.forEach((cit, idx) => {
        const isLow = cit.score < 0.25;
        const scoreClass = isLow ? 'low-similarity' : '';
        const scorePrefix = state.searchType === 'keyword' ? 'TF-IDF: ' : 'Cosine: ';
        
        const card = document.createElement('div');
        card.className = 'source-chunk-card';
        card.id = `source-card-${cit.filename.replace(/[^a-zA-Z0-9]/g, '_')}`;
        card.innerHTML = `
            <div class="source-chunk-header">
                <span class="source-doc-name" title="${cit.filename}">📄 ${cit.filename}</span>
                <span class="source-score ${scoreClass}">${scorePrefix}${cit.score}</span>
            </div>
            <div class="source-chunk-text">
                <strong>Chunk #${cit.chunk_index}</strong> — ${cit.text}
            </div>
        `;
        elements.inspectorSources.appendChild(card);
    });
}

// Global click event to scroll to source card
window.scrollToSource = (filename) => {
    const safeId = `source-card-${filename.replace(/[^a-zA-Z0-9]/g, '_')}`;
    const card = document.getElementById(safeId);
    if (card) {
        card.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        // Pulse background for feedback
        card.style.borderColor = 'var(--primary)';
        card.style.boxShadow = '0 0 10px var(--primary-glow)';
        setTimeout(() => {
            card.style.borderColor = 'var(--border-color)';
            card.style.boxShadow = 'none';
        }, 1500);
    }
};

// ----------------------------------------------------
// UI Notification Helpers
// ----------------------------------------------------

function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span>${message}</span>
        <button class="toast-close">&times;</button>
    `;
    
    toast.querySelector('.toast-close').addEventListener('click', () => {
        toast.remove();
    });
    
    elements.toastContainer.appendChild(toast);
    
    // Auto-remove after 4 seconds
    setTimeout(() => {
        if (toast.parentElement) {
            toast.style.animation = 'toastSlideIn 0.3s ease-in reverse forwards';
            setTimeout(() => toast.remove(), 300);
        }
    }, 4000);
}

function scrollToBottom(container) {
    container.scrollTop = container.scrollHeight;
}
