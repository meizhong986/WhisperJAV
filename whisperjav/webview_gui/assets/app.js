/**
 * WhisperJAV Web GUI - JavaScript Controller
 *
 * Phase 4: Full API Integration with Error Handling
 *
 * Features:
 * - Real PyWebView API integration (no mocks)
 * - Log streaming (100ms polling)
 * - Process status monitoring (500ms polling)
 * - Comprehensive error handling
 * - User-friendly feedback
 * - Tab switching with keyboard navigation
 * - File list management with multi-select
 * - Form validation and state management
 *
 * Last updated: 2025-01-08 (Multi-platform drag-drop support)
 */

// ============================================================
// Interface language (1.10.0, item 6, #448; owner W283): English or Simplified Chinese.
// The catalogue (i18n_zh.js, window.WJ_I18N_ZH) is keyed by the English text. apply()
// translates what the window shows -- text, tooltips, placeholders, menu group labels --
// and a MutationObserver runs it on everything app.js and the Python schemas add later,
// so the English sources stay as they are. A key may hold {name} parts (a computed value,
// carried over unchanged). The console, the file list and program messages stay English
// (R01: program outputs stay as is). The English of each translated node is kept, so
// switching back restores it exactly.
// ============================================================
const I18n = {
    lang: 'en',
    // Never translated: the console and the file list (program output, paths), commands,
    // typed text, the release notes and commit messages fetched from GitHub.
    SKIP: '[data-i18n-skip], .file-path, code, textarea, script, style',
    ATTRS: ['title', 'placeholder', 'aria-label', 'label'],
    missing: new Set(),     // English texts met while Chinese is on that have no entry
    _exact: null,           // normalized English -> Chinese
    _reverse: null,         // Chinese -> English, for copies of translated nodes
    _templates: [],         // {re, names, zh} for keys with {name} parts
    _keep: null,            // texts reviewed and left as they are (names, units)
    _contexts: [],          // {selector, map}: where one English word means two things
                            // ("Balanced" the pipeline, kept; "Balanced" the sensitivity)
    _textRec: new WeakMap(),  // Text node -> {en, zh} as written
    _attrRec: new WeakMap(),  // Element -> {attr: {en, zh}}
    _observer: null,

    norm(s) {
        return String(s).replace(/[\s ]+/g, ' ').trim();
    },

    _load() {
        if (this._exact) return;
        const cat = window.WJ_I18N_ZH || { texts: {}, keep: [] };
        this._exact = new Map();
        this._reverse = new Map();
        this._templates = [];
        this._keep = new Set((cat.keep || []).map(k => this.norm(k)));
        for (const [en, zh] of Object.entries(cat.texts || {})) {
            const key = this.norm(en);
            if (/\{[A-Za-z_]\w*\}/.test(key)) {
                const names = [];
                const pattern = key.split(/(\{[A-Za-z_]\w*\})/).map(part => {
                    const m = part.match(/^\{([A-Za-z_]\w*)\}$/);
                    if (m) {
                        names.push(m[1]);
                        return '([\\s\\S]*?)';
                    }
                    return part.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
                }).join('');
                this._templates.push({ re: new RegExp('^' + pattern + '$'), names, zh });
            } else {
                this._exact.set(key, zh);
                this._reverse.set(this.norm(zh), key);
            }
        }
        // The most specific template first: the one with the most fixed text.
        const fixed = t => t.re.source.replace(/\(\[\\s\\S\]\*\?\)/g, '').length;
        this._templates.sort((a, b) => fixed(b) - fixed(a));
        this._contexts = Object.entries(cat.contexts || {}).map(([selector, texts]) => {
            const map = new Map();
            for (const [en, zh] of Object.entries(texts)) {
                map.set(this.norm(en), zh);
                this._reverse.set(this.norm(zh), this.norm(en));
            }
            return { selector, map };
        });
    },

    // The Chinese for a text shown in a node: a context entry first (the node sits inside
    // its selector), then the catalogue.
    _lookupAt(node, text) {
        this._load();
        const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
        if (el) {
            for (const ctx of this._contexts) {
                if (!el.closest(ctx.selector)) continue;
                const hit = ctx.map.get(this.norm(text));
                if (hit !== undefined) return hit;
            }
        }
        return this.lookup(text);
    },

    // The Chinese for an English text, or null. A computed part that is itself a
    // catalogue text (e.g. "Pass 1", or a whole sentence) is translated too; it is
    // shorter than the text, so this ends. A part named raw_... is data -- a preset
    // name, a file, a message from the program -- and is never translated.
    lookup(text) {
        this._load();
        const key = this.norm(text);
        if (!key) return null;
        const hit = this._exact.get(key);
        if (hit !== undefined) return hit;
        for (const tpl of this._templates) {
            const m = key.match(tpl.re);
            if (!m) continue;
            let out = tpl.zh;
            tpl.names.forEach((name, i) => {
                const part = m[i + 1];
                const sub = (!name.startsWith('raw_') && part.trim() && this.norm(part) !== key)
                    ? this.lookup(part) : null;
                out = out.split('{' + name + '}').join(sub !== null ? sub : part);
            });
            return out;
        }
        return null;
    },

    _miss(text) {
        const key = this.norm(text);
        if (/[A-Za-z]{2,}/.test(key) && !this._keep.has(key)) this.missing.add(key);
    },

    // The English of what an element shows, whatever the language: for code that reads a
    // shown text back (a menu entry's name for a console line, " (N/A)" added to an entry).
    englishText(el) {
        if (!el) return '';
        this._load();
        let out = '';
        el.childNodes.forEach(n => {
            if (n.nodeType === Node.TEXT_NODE) {
                const rec = this._textRec.get(n);
                if (rec && n.nodeValue === rec.zh) {
                    out += rec.en;
                } else {
                    const en = this._reverse.get(this.norm(n.nodeValue));
                    out += en !== undefined ? this._wrap(n.nodeValue, en) : n.nodeValue;
                }
            } else if (n.nodeType === Node.ELEMENT_NODE) {
                out += this.englishText(n);
            }
        });
        return out;
    },

    // The English HTML of an element's content, for code that keeps a copy to put back
    // later (the external segmenter list): a copy is never left in the other language.
    englishHTML(el) {
        const copy = el.cloneNode(true);
        this.restore(copy);
        return copy.innerHTML;
    },

    // For texts that never enter the window: alert(), confirm(), prompt().
    t(text) {
        if (this.lang !== 'zh-CN' || typeof text !== 'string') return text;
        const zh = this.lookup(text);
        if (zh === null) {
            this._miss(text);
            return text;
        }
        return zh;
    },

    // Keep a text node's leading and trailing white space around the new text.
    _wrap(raw, core) {
        const m = raw.match(/^(\s*)[\s\S]*?(\s*)$/);
        return m[1] + core + m[2];
    },

    _skipped(node) {
        const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
        return !el || !!el.closest(this.SKIP);
    },

    _applyText(node) {
        const raw = node.nodeValue;
        if (!raw || !raw.trim()) return;
        const rec = this._textRec.get(node);
        if (rec && raw === rec.zh) return;
        const zh = this._lookupAt(node, raw);
        if (zh === null) {
            this._miss(raw);
            return;
        }
        const out = this._wrap(raw, zh);
        this._textRec.set(node, { en: raw, zh: out });
        if (out !== raw) node.nodeValue = out;
    },

    _applyAttr(el, attr) {
        if (attr === 'label' && el.tagName !== 'OPTGROUP') return;
        const raw = el.getAttribute(attr);
        if (!raw || !raw.trim()) return;
        const recs = this._attrRec.get(el) || {};
        if (recs[attr] && raw === recs[attr].zh) return;
        const zh = this._lookupAt(el, raw);
        if (zh === null) {
            this._miss(raw);
            return;
        }
        recs[attr] = { en: raw, zh };
        this._attrRec.set(el, recs);
        if (zh !== raw) el.setAttribute(attr, zh);
    },

    _walk(root, onText, onElement) {
        if (!root) return;
        if (root.nodeType === Node.TEXT_NODE) {
            if (!this._skipped(root)) onText(root);
            return;
        }
        if (root.nodeType !== Node.ELEMENT_NODE || this._skipped(root)) return;
        onElement(root);
        const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
            acceptNode: (n) => (n.nodeType === Node.ELEMENT_NODE && n.matches(this.SKIP))
                ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT
        });
        for (let n = walker.nextNode(); n; n = walker.nextNode()) {
            if (n.nodeType === Node.TEXT_NODE) onText(n);
            else onElement(n);
        }
    },

    apply(root) {
        if (this.lang !== 'zh-CN') return;
        this._walk(root, n => this._applyText(n),
            el => this.ATTRS.forEach(a => { if (el.hasAttribute(a)) this._applyAttr(el, a); }));
    },

    // Back to English: the kept English where the node still shows what was written,
    // else the catalogue read backwards (a node copied from a translated one).
    restore(root) {
        this._load();
        this._walk(root, n => {
            const rec = this._textRec.get(n);
            if (rec && n.nodeValue === rec.zh) {
                n.nodeValue = rec.en;
            } else if (n.nodeValue && n.nodeValue.trim()) {
                const en = this._reverse.get(this.norm(n.nodeValue));
                if (en !== undefined) n.nodeValue = this._wrap(n.nodeValue, en);
            }
            this._textRec.delete(n);
        }, el => {
            const recs = this._attrRec.get(el) || {};
            this.ATTRS.forEach(a => {
                const v = el.getAttribute(a);
                if (v === null) return;
                if (recs[a] && v === recs[a].zh) {
                    el.setAttribute(a, recs[a].en);
                } else {
                    const en = this._reverse.get(this.norm(v));
                    if (en !== undefined) el.setAttribute(a, en);
                }
            });
            this._attrRec.delete(el);
        });
    },

    _startObserver() {
        if (this._observer || typeof MutationObserver === 'undefined') return;
        this._observer = new MutationObserver(records => {
            if (this.lang !== 'zh-CN') return;
            for (const r of records) {
                if (r.type === 'childList') {
                    r.addedNodes.forEach(n => this.apply(n));
                } else if (r.type === 'characterData') {
                    this.apply(r.target);
                } else if (r.type === 'attributes' && !this._skipped(r.target)) {
                    this._applyAttr(r.target, r.attributeName);
                }
            }
        });
        this._observer.observe(document.body, {
            childList: true, subtree: true, characterData: true,
            attributes: true, attributeFilter: this.ATTRS
        });
    },

    _updateButton() {
        const btn = document.getElementById('langBtn');
        // The button names the language it switches to, in that language.
        if (btn) btn.textContent = this.lang === 'zh-CN' ? 'English' : '中文';
    },

    setLanguage(lang, save = true) {
        this._startObserver();
        this.lang = lang === 'zh-CN' ? 'zh-CN' : 'en';
        document.documentElement.lang = this.lang;
        if (this.lang === 'zh-CN') this.apply(document.body);
        else this.restore(document.body);
        this._updateButton();
        if (save && window.pywebview && pywebview.api && pywebview.api.set_ui_language) {
            pywebview.api.set_ui_language(this.lang).catch(e => console.warn('Could not save the language:', e));
        }
    },

    init() {
        this._startObserver();
        this._updateButton();
        const btn = document.getElementById('langBtn');
        if (btn) btn.addEventListener('click', () => this.setLanguage(this.lang === 'zh-CN' ? 'en' : 'zh-CN'));
    },

    // Called first when the Python side is ready: the saved choice, or at the first start
    // the computer's display language (owner W283 3).
    async loadSaved() {
        try {
            const res = await pywebview.api.get_ui_language();
            if (res && res.success) this.setLanguage(res.language, false);
        } catch (e) {
            console.warn('Could not read the saved language:', e);
        }
    }
};

// ============================================================
// State Management
// ============================================================
const AppState = {
    // File list
    selectedFiles: [],
    selectedIndices: new Set(),

    // UI state
    activeTab: 'tab1',
    isRunning: false,
    // True from the click on Start until the start call returns (1.10.2, owner W647 1). The call can take
    // many seconds; while it is true the Start button is greyed and a second click starts nothing.
    isStarting: false,

    // Process monitoring
    logPollInterval: null,
    statusPollInterval: null,

    // Default output directory
    outputDir: '',

    // Initialization
    async init() {
        await this.loadDefaultOutputDir();
    },

    async loadDefaultOutputDir() {
        try {
            // Call API to get default output directory (used when "source" mode is unchecked)
            const defaultDir = await pywebview.api.get_default_output_dir();
            this._fallbackOutputDir = defaultDir;

            // Default: source mode (save next to video)
            const sourceCheckbox = document.getElementById('outputToSource');
            if (sourceCheckbox && sourceCheckbox.checked) {
                this.outputDir = 'source';
                document.getElementById('outputDir').value = 'source';
                document.getElementById('outputDir').disabled = true;
                document.getElementById('browseOutputBtn').disabled = true;
            } else {
                this.outputDir = defaultDir;
                document.getElementById('outputDir').value = defaultDir;
            }
        } catch (error) {
            console.error('Failed to load default output directory:', error);
            this._fallbackOutputDir = 'C:\\Users\\Documents\\WhisperJAV\\output';
            this.outputDir = 'source';
            document.getElementById('outputDir').value = 'source';
            ConsoleManager.log('Using source output mode (default)', 'warning');
        }
    }
};

// ============================================================
// Tab Management
// ============================================================
const TabManager = {
    init() {
        const tabButtons = document.querySelectorAll('.tab-button');
        tabButtons.forEach(button => {
            button.addEventListener('click', () => this.switchTab(button.dataset.tab));
        });

        // Keyboard navigation
        document.querySelector('.tab-bar').addEventListener('keydown', (e) => {
            this.handleKeyboard(e);
        });
    },

    switchTab(tabId) {
        // Update buttons
        document.querySelectorAll('.tab-button').forEach(btn => {
            const isActive = btn.dataset.tab === tabId;
            btn.classList.toggle('active', isActive);
            btn.setAttribute('aria-selected', isActive);
        });

        // Update panels
        document.querySelectorAll('.tab-panel').forEach(panel => {
            panel.classList.toggle('active', panel.id === `${tabId}-panel`);
        });

        // Update state
        AppState.activeTab = tabId;

        // Hide main Run Controls when SRT Translate tab is active (it has its own controls)
        const runSection = document.querySelector('.run-section');
        if (runSection) {
            runSection.style.display = (tabId === 'tab4') ? 'none' : '';
        }
    },

    handleKeyboard(e) {
        const tabs = Array.from(document.querySelectorAll('.tab-button'));
        const currentIndex = tabs.findIndex(tab => tab.classList.contains('active'));

        let newIndex = currentIndex;

        if (e.key === 'ArrowLeft') {
            newIndex = Math.max(0, currentIndex - 1);
            e.preventDefault();
        } else if (e.key === 'ArrowRight') {
            newIndex = Math.min(tabs.length - 1, currentIndex + 1);
            e.preventDefault();
        } else if (e.key === 'Home') {
            newIndex = 0;
            e.preventDefault();
        } else if (e.key === 'End') {
            newIndex = tabs.length - 1;
            e.preventDefault();
        } else {
            return;
        }

        if (newIndex !== currentIndex) {
            tabs[newIndex].focus();
            this.switchTab(tabs[newIndex].dataset.tab);
        }
    }
};

// ============================================================
// Mode-Specific UI Manager (Transformers sensitivity handling)
// ============================================================
const ModeManager = {
    noSensitivityModes: ['transformers'],

    init() {
        const modeSelect = document.getElementById('mode');
        modeSelect.addEventListener('change', (e) => this.handleModeChange(e.target.value));
        // Apply initial state
        this.handleModeChange(modeSelect.value);
    },

    handleModeChange(mode) {
        const sensitivitySelect = document.getElementById('sensitivity');
        const sensitivityLabel = sensitivitySelect.previousElementSibling;
        const transformersInfoRow = document.getElementById('transformersInfoRow');

        if (this.noSensitivityModes.includes(mode)) {
            // Disable sensitivity and show N/A
            sensitivitySelect.disabled = true;
            sensitivitySelect.dataset.previousValue = sensitivitySelect.value;

            // Add N/A option if not exists
            let naOption = sensitivitySelect.querySelector('option[value="n/a"]');
            if (!naOption) {
                naOption = document.createElement('option');
                naOption.value = 'n/a';
                naOption.textContent = 'N/A (not applicable)';
                sensitivitySelect.appendChild(naOption);
            }
            sensitivitySelect.value = 'n/a';

            // Show info row
            if (transformersInfoRow) transformersInfoRow.style.display = (mode === 'transformers') ? 'block' : 'none';
            sensitivityLabel.textContent = 'Sensitivity (not used for this mode):';
        } else {
            // Re-enable sensitivity
            sensitivitySelect.disabled = false;
            if (sensitivitySelect.dataset.previousValue && sensitivitySelect.dataset.previousValue !== 'n/a') {
                sensitivitySelect.value = sensitivitySelect.dataset.previousValue;
            } else if (sensitivitySelect.value === 'n/a') {
                // Default to aggressive if no previous value
                sensitivitySelect.value = 'aggressive';
            }

            // Hide info row
            if (transformersInfoRow) transformersInfoRow.style.display = 'none';
            sensitivityLabel.textContent = 'Sensitivity (accuracy vs false-positives):';
        }
    },

    isTransformersMode() {
        return document.getElementById('mode').value === 'transformers';
    }
};

// ============================================================
// Transformers Parameter Manager
// ============================================================
const TransformersManager = {
    params: null,
    customized: false,

    defaults: {
        model_id: 'kotoba-tech/kotoba-whisper-bilingual-v1.0',
        chunk_length_s: 15,
        stride_length_s: null,
        batch_size: 8,
        scene: 'none',
        beam_size: 5,
        temperature: 0.0,
        attn_implementation: 'sdpa',
        timestamps: 'segment',
        language: 'ja',
        device: 'auto',
        dtype: 'auto',
    },

    getParams() {
        return this.customized && this.params
            ? { ...this.defaults, ...this.params }
            : { ...this.defaults };
    },

    setParams(params) {
        this.params = params;
        this.customized = true;
    },

    resetToDefaults() {
        this.params = null;
        this.customized = false;
    }
};

// ============================================================
// Qwen3-ASR Manager (v1.8.4+)
// ============================================================
const QwenManager = {
    // v1.9.4: the Customize-dialog values that depend on the pass's model,
    // sensitivity and speech segmenter. Python (get_qwen_schema) resolves them as
    // the run will; a key missing from the schema is a control this segmenter
    // does not have, and is removed so it is neither shown nor sent.
    SEGMENTER_KEYS: ['chunk_threshold_ms', 'max_group_duration', 'vad_threshold',
                     'vad_start_pad', 'vad_end_pad', 'vad_decoder', 'vad_grow_floor',
                     'vad_gap_merge_ms', 'max_speech_duration'],

    applySegmenterDefaults(values, schema) {
        const aud = (schema && schema.audio) || {};
        for (const key of this.SEGMENTER_KEYS) {
            if (aud[key] && aud[key].default !== undefined) {
                values[key] = aud[key].default;
            } else {
                delete values[key];
            }
        }
        return values;
    },

    params: null,
    customized: false,

    defaults: {
        // Model
        model_id: 'Qwen/Qwen3-ASR-1.7B',
        language: null,  // null = auto-detect
        context: '',
        device: 'auto',
        dtype: 'auto',
        attn_implementation: 'auto',
        // Audio
        framer: 'vad-grouped',
        safe_chunking: true,
        scene_min_duration: 12,
        scene_max_duration: 48,
        scene_clustering_threshold: 22,  // v1.9.2 CFF2 (semantic detector); O1 made 22 the one product-wide value
        chunk_threshold_ms: 300,
        max_group_duration: 3,
        vad_threshold: 0.25,
        vad_start_pad: 100,
        vad_end_pad: 100,
        // Scene detection (from main dropdown)
        scene: 'semantic',
        input_mode: 'assembly',
        // Generation
        batch_size: 1,
        max_new_tokens: 4096,
        repetition_penalty: 1.1,
        max_tokens_per_audio_second: 20.0,
        // Alignment
        // 1.10.1 (owner W498 D1): VAD Only and no timing model are the default for Qwen3-ASR and
        // anime-whisper -- no aligner is loaded, each subtitle takes its VAD group's edges. The
        // aligner choice below is what an aligner mode uses when the user picks one (1.10.0, item 12).
        aligner_backend: 'crispasr',
        aligner_id: 'wav2vec2-ja',
        timing_model: 'none',
        assembly_cleaner: 'qwen3',
        timestamp_mode: 'vad_only',
        stepdown: false,  // 1.10.0 (owner W266 1): a collapsed scene takes its VAD groups' times
        stepdown_initial_group: 6.0,
        stepdown_fallback_group: 6.0,
        // Output
        regroup_mode: 'off',
        postprocess_preset: 'high_moan',
    },

    getParams() {
        return this.customized && this.params
            ? { ...this.defaults, ...this.params }
            : { ...this.defaults };
    },

    setParams(params) {
        this.params = params;
        this.customized = true;
    },

    resetToDefaults() {
        this.params = null;
        this.customized = false;
    }
};

// ============================================================
// UI Helpers - Loading States
// ============================================================
const UIHelpers = {
    showLoadingState(button, isLoading) {
        if (isLoading) {
            button.disabled = true;
            button.classList.add('loading');
        } else {
            button.disabled = false;
            button.classList.remove('loading');
        }
    },

    showError(title, message) {
        ErrorHandler.show(title, message);
    },

    showSuccess(title, message) {
        ErrorHandler.showSuccess(title, message);
    }
};

// ============================================================
// File List Management
// ============================================================
const FileListManager = {
    init() {
        const fileList = document.getElementById('fileList');

        // Click handling for selection
        fileList.addEventListener('click', (e) => {
            const item = e.target.closest('.file-item');
            if (item) {
                this.handleItemClick(item, e);
            }
        });

        // Keyboard navigation
        fileList.addEventListener('keydown', (e) => {
            this.handleKeyboard(e);
        });

        // Drag-and-drop support
        this.initializeDragDrop();

        // Button handlers (real API calls)
        document.getElementById('addFilesBtn').addEventListener('click', () => this.addFiles());
        document.getElementById('addFolderBtn').addEventListener('click', () => this.addFolder());
        document.getElementById('removeSelectedBtn').addEventListener('click', () => this.removeSelected());
        document.getElementById('clearBtn').addEventListener('click', () => this.clearAll());
    },

    initializeDragDrop() {
        const fileList = document.getElementById('fileList');

        // WebView2 fires 'drop' only after a preventDefault()-ed 'dragover'.
        // Binding on document makes the whole window a drop target.
        const showDragFeedback = () => { if (fileList) fileList.classList.add('drag-over'); };
        const clearDragFeedback = () => { if (fileList) fileList.classList.remove('drag-over'); };

        ['dragenter', 'dragover'].forEach((type) => {
            document.addEventListener(type, (e) => {
                e.preventDefault();
                if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
                showDragFeedback();
            });
        });

        document.addEventListener('dragleave', (e) => {
            // Clear only when the cursor leaves the window, so moving between children doesn't flicker.
            if (!e.relatedTarget) clearDragFeedback();
        });

        document.addEventListener('drop', (e) => {
            // No stopPropagation(): the Python drop handler in main.py must still run.
            e.preventDefault();
            clearDragFeedback();
        });
    },

    /**
     * Add the items of a drop, filtered the way the Add File(s) and Add Folder buttons filter.
     * Called by the Python drop handler in main.py, which tells folders from files and media from the rest.
     * The AI SRT Translate tab (tab4) takes .srt files, and a folder adds the .srt files directly inside it.
     * The other tabs take media files and folders.
     * @param {Array<{path: string, is_dir: boolean, srt_files?: string[], is_media?: boolean}>} entries - The dropped items.
     * @returns {void}
     */
    addDroppedFiles(entries) {
        if (!Array.isArray(entries) || entries.length === 0) {
            return;
        }

        const isSrtMode = AppState.activeTab === 'tab4';

        let addedCount = 0;
        let duplicates = 0;
        let rejected = 0;
        const add = (path) => {
            if (!AppState.selectedFiles.includes(path)) {
                AppState.selectedFiles.push(path);
                addedCount++;
            } else {
                duplicates++;
            }
        };

        entries.forEach(({ path, is_dir: isDir, srt_files: srtFiles = [], is_media: isMedia }) => {
            if (isDir && isSrtMode) {
                if (srtFiles.length > 0) srtFiles.forEach(add);
                else ConsoleManager.log(`⚠ No .srt files found in ${path}`, 'warning');
            } else if (isSrtMode ? path.toLowerCase().endsWith('.srt') : (isDir || isMedia)) {
                add(path);
            } else {
                rejected++;
            }
        });

        if (addedCount > 0) {
            this.render();
            ConsoleManager.log(`✓ Added ${addedCount} item(s) via drag-and-drop`, 'success');
        }

        if (duplicates > 0) {
            ConsoleManager.log(`ℹ Skipped ${duplicates} duplicate(s)`, 'info');
        }

        if (rejected > 0) {
            const accepts = isSrtMode
                ? '.srt subtitle files (or folders)'
                : 'video/audio files (or folders)';
            ConsoleManager.log(
                `⚠ Ignored ${rejected} incompatible item(s) — the ${isSrtMode ? 'AI SRT Translate' : 'current'} tab accepts ${accepts}.`,
                'warning'
            );
        }
    },

    render() {
        const fileList = document.getElementById('fileList');
        const emptyState = document.getElementById('emptyState');

        if (AppState.selectedFiles.length === 0) {
            // Show empty state
            emptyState.style.display = 'flex';
            // Remove all file items
            fileList.querySelectorAll('.file-item').forEach(item => item.remove());
            this.updateButtons();
            // Ensure Start button reflects current file presence
            FormManager.validateForm();
            return;
        }

        // Hide empty state
        emptyState.style.display = 'none';

        // Render file items
        const existingItems = Array.from(fileList.querySelectorAll('.file-item'));
        const existingPaths = existingItems.map(item => item.dataset.path);

        AppState.selectedFiles.forEach((file, index) => {
            if (!existingPaths.includes(file)) {
                const item = this.createFileItem(file, index);
                fileList.appendChild(item);
            }
        });

        // Remove items no longer in the list
        existingItems.forEach(item => {
            if (!AppState.selectedFiles.includes(item.dataset.path)) {
                item.remove();
            }
        });

        this.updateButtons();
        // After any change to the file list, re-validate to enable/disable Start
        FormManager.validateForm();
    },

    createFileItem(path, index) {
        const item = document.createElement('div');
        item.className = 'file-item';
        item.dataset.path = path;
        item.dataset.index = index;
        item.tabIndex = 0;

        const icon = document.createElement('span');
        icon.className = 'file-icon';
        // Detect if folder (ends with path separator or no extension)
        const isFolder = path.endsWith('/') || path.endsWith('\\') || !path.includes('.');
        icon.textContent = isFolder ? '📁' : '📄';

        const pathSpan = document.createElement('span');
        pathSpan.className = 'file-path';
        pathSpan.textContent = path;

        item.appendChild(icon);
        item.appendChild(pathSpan);

        return item;
    },

    handleItemClick(item, event) {
        const index = parseInt(item.dataset.index);

        if (event.ctrlKey || event.metaKey) {
            // Ctrl+Click: Toggle selection
            this.toggleSelection(index);
        } else if (event.shiftKey && AppState.selectedIndices.size > 0) {
            // Shift+Click: Range selection
            const lastIndex = Math.max(...Array.from(AppState.selectedIndices));
            this.selectRange(lastIndex, index);
        } else {
            // Normal click: Single selection
            this.selectSingle(index);
        }

        this.updateSelectionUI();
        this.updateButtons();
    },

    toggleSelection(index) {
        if (AppState.selectedIndices.has(index)) {
            AppState.selectedIndices.delete(index);
        } else {
            AppState.selectedIndices.add(index);
        }
    },

    selectSingle(index) {
        AppState.selectedIndices.clear();
        AppState.selectedIndices.add(index);
    },

    selectRange(start, end) {
        const [min, max] = [Math.min(start, end), Math.max(start, end)];
        for (let i = min; i <= max; i++) {
            AppState.selectedIndices.add(i);
        }
    },

    updateSelectionUI() {
        document.querySelectorAll('.file-item').forEach(item => {
            const index = parseInt(item.dataset.index);
            item.classList.toggle('selected', AppState.selectedIndices.has(index));
        });
    },

    updateButtons() {
        const hasFiles = AppState.selectedFiles.length > 0;
        const hasSelection = AppState.selectedIndices.size > 0;

        const busy = AppState.isRunning || AppState.isStarting;
        document.getElementById('removeSelectedBtn').disabled = !hasSelection || busy;
        document.getElementById('clearBtn').disabled = !hasFiles || busy;
    },

    handleKeyboard(e) {
        const items = Array.from(document.querySelectorAll('.file-item'));
        if (items.length === 0) return;

        const currentIndex = Array.from(AppState.selectedIndices).sort((a, b) => b - a)[0] || 0;

        let newIndex = currentIndex;

        if (e.key === 'ArrowDown') {
            newIndex = Math.min(items.length - 1, currentIndex + 1);
            e.preventDefault();
        } else if (e.key === 'ArrowUp') {
            newIndex = Math.max(0, currentIndex - 1);
            e.preventDefault();
        } else if (e.key === 'Delete' || e.key === 'Backspace') {
            this.removeSelected();
            e.preventDefault();
            return;
        } else {
            return;
        }

        if (e.shiftKey) {
            this.selectRange(currentIndex, newIndex);
        } else {
            this.selectSingle(newIndex);
        }

        this.updateSelectionUI();
        this.updateButtons();

        // Scroll into view
        if (items[newIndex]) {
            items[newIndex].scrollIntoView({ block: 'nearest' });
        }
    },

    // Real API methods — tab-aware: SRT Translate tab uses .srt file filters
    async addFiles() {
        const btn = document.getElementById('addFilesBtn');
        UIHelpers.showLoadingState(btn, true);

        try {
            // When SRT Translate tab is active, filter for .srt files
            const isSrtMode = AppState.activeTab === 'tab4';
            const result = isSrtMode
                ? await pywebview.api.select_srt_files()
                : await pywebview.api.select_files();

            if (result.success && result.paths && result.paths.length > 0) {
                // Add selected files (avoid duplicates)
                result.paths.forEach(file => {
                    if (!AppState.selectedFiles.includes(file)) {
                        AppState.selectedFiles.push(file);
                    }
                });

                this.render();
                const label = isSrtMode ? 'SRT file(s)' : 'file(s)';
                ConsoleManager.log(`Added ${result.paths.length} ${label}`, 'info');
            }
            // If cancelled, result.success will be false but no error message needed
        } catch (error) {
            ErrorHandler.show('File Selection Error', error.toString());
        } finally {
            UIHelpers.showLoadingState(btn, false);
        }
    },

    async addFolder() {
        const btn = document.getElementById('addFolderBtn');
        UIHelpers.showLoadingState(btn, true);

        try {
            // When SRT Translate tab is active, scan folder for .srt files
            if (AppState.activeTab === 'tab4') {
                const result = await pywebview.api.select_srt_folder();
                if (result.success && result.paths && result.paths.length > 0) {
                    result.paths.forEach(filePath => {
                        if (!AppState.selectedFiles.includes(filePath)) {
                            AppState.selectedFiles.push(filePath);
                        }
                    });
                    this.render();
                    ConsoleManager.log(`Added ${result.paths.length} SRT file(s) from folder`, 'info');
                } else if (result.message) {
                    ConsoleManager.log(result.message, 'warning');
                }
            } else {
                const result = await pywebview.api.select_folder();
                if (result.success && result.path) {
                    // Add folder (avoid duplicates)
                    if (!AppState.selectedFiles.includes(result.path)) {
                        AppState.selectedFiles.push(result.path);
                    }
                    this.render();
                    ConsoleManager.log(`Added folder: ${result.path}`, 'info');
                }
            }
            // If cancelled, result.success will be false but no error message needed
        } catch (error) {
            ErrorHandler.show('Folder Selection Error', error.toString());
        } finally {
            UIHelpers.showLoadingState(btn, false);
        }
    },

    removeSelected() {
        if (AppState.selectedIndices.size === 0) return;

        // Remove selected items (in reverse order to maintain indices)
        const indicesToRemove = Array.from(AppState.selectedIndices).sort((a, b) => b - a);
        indicesToRemove.forEach(index => {
            AppState.selectedFiles.splice(index, 1);
        });

        AppState.selectedIndices.clear();
        this.render();
        ConsoleManager.log(`Removed ${indicesToRemove.length} item(s)`, 'info');
    },

    clearAll() {
        if (AppState.selectedFiles.length === 0) return;

        const count = AppState.selectedFiles.length;
        AppState.selectedFiles = [];
        AppState.selectedIndices.clear();
        this.render();
        ConsoleManager.log(`Cleared ${count} item(s)`, 'info');
    }
};

// ============================================================
// Form Control Logic
// ============================================================
const FormManager = {
    init() {
        // Model override toggle
        const modelOverrideCheckbox = document.getElementById('modelOverrideEnabled');
        const modelSelect = document.getElementById('modelSelection');

        modelOverrideCheckbox.addEventListener('change', () => {
            modelSelect.disabled = !modelOverrideCheckbox.checked;
        });

        // Validate on form changes
        document.querySelectorAll('input, select').forEach(input => {
            input.addEventListener('change', () => this.validateForm());
        });
    },

    validateForm() {
        const hasFiles = AppState.selectedFiles.length > 0;
        const startBtn = document.getElementById('startBtn');

        // Disable start button if no files selected, a run is starting, or a run is running
        startBtn.disabled = !hasFiles || AppState.isRunning || AppState.isStarting;

        // Also update the SRT Translate tab's Start button (shared file list)
        const translatorStartBtn = document.getElementById('translatorStartBtn');
        if (translatorStartBtn) {
            translatorStartBtn.disabled = !hasFiles || (TranslatorManager.state && TranslatorManager.state.isRunning);
        }

        return hasFiles;
    },

    collectFormData() {
        // Collect all form values for API
        const mode = document.getElementById('mode').value;
        const isTransformers = mode === 'transformers';

        // Base options common to all modes
        const baseOptions = {
            inputs: AppState.selectedFiles,
            output_dir: document.getElementById('outputDir').value,
            mode: mode,
            source_language: document.getElementById('source-language').value,
            subs_language: document.getElementById('language').value,
            debug: document.getElementById('debugLogging').checked,
            keep_temp: document.getElementById('keepTemp').checked,
            skip_existing: document.getElementById('skipExisting').checked,
            fail_on_empty: document.getElementById('failOnEmpty').checked,
            fail_on_suspect: document.getElementById('failOnSuspect').checked,
            // 1.10.3 (owner W753 CL2, W754): Advanced Options' subtitle sanitization gate, strict by default
            subs_sanitization_gate: document.getElementById('subsSanitizationGate')?.value || 'strict',
            asr_telemetry: document.getElementById('asrTelemetry').checked,
            // v1.9.2 (CFF1): minutes of scene audio before the recognizer is reloaded (0 = never)
            model_refresh_audio_minutes: document.getElementById('modelRefreshAudioMinutes').value,
            temp_dir: document.getElementById('tempDir').value.trim(),
            // #415: downloaded Hugging Face models only (--offline)
            offline_mode: document.getElementById('offlineMode').checked,
            output_format: document.getElementById('outputFormat').value,
        };

        // Transformers mode: Minimal args by default (use model's internal defaults)
        // Only pass full params if user explicitly customized via Ensemble tab
        if (isTransformers) {
            const isCustomized = TransformersManager.customized;

            // Essential args (always passed)
            const essentialOptions = {
                ...baseOptions,
                hf_device: 'auto',  // Always pass device
                hf_customized: isCustomized,  // Signal to backend
            };

            // If customized, include all HF parameters
            if (isCustomized) {
                const hfParams = TransformersManager.getParams();
                return {
                    ...essentialOptions,
                    hf_model_id: hfParams.model_id,
                    hf_chunk_length: hfParams.chunk_length_s,
                    hf_stride: hfParams.stride_length_s,
                    hf_batch_size: hfParams.batch_size,
                    hf_scene: hfParams.scene,
                    hf_beam_size: hfParams.beam_size,
                    hf_temperature: hfParams.temperature,
                    hf_attn: hfParams.attn_implementation,
                    hf_timestamps: hfParams.timestamps,
                    hf_language: hfParams.language,
                    hf_dtype: hfParams.dtype,
                };
            }

            // Default: minimal args - let model use its tuned defaults
            return essentialOptions;
        }

        // Legacy mode handling (all other modes)
        const modelOverrideEnabled = document.getElementById('modelOverrideEnabled').checked;
        const asyncProcessingEnabled = document.getElementById('asyncProcessing').checked;

        return {
            ...baseOptions,
            sensitivity: document.getElementById('sensitivity').value,

            // Model override (conditional)
            model_override: modelOverrideEnabled
                ? document.getElementById('modelSelection').value
                : '',

            // Async processing (conditional)
            async_processing: asyncProcessingEnabled,

        };
    }
};

// ============================================================
// Console Management
// ============================================================
const ConsoleManager = {
    init() {
        document.getElementById('clearConsoleBtn').addEventListener('click', () => this.clear());
        const copyBtn = document.getElementById('copyConsoleBtn');
        if (copyBtn) copyBtn.addEventListener('click', () => this.copy());
    },

    // 1.10.3 (owner W749 4): the console's text to the clipboard, every API key masked by
    // api.py mask_keys (the keys typed in the two key boxes are passed so that they are masked
    // wherever they appear). If the masking cannot run, nothing is copied.
    async copy() {
        const btn = document.getElementById('copyConsoleBtn');
        const output = document.getElementById('consoleOutput');
        const text = Array.from(output.querySelectorAll('.console-line'))
            .map(line => line.textContent).join('\n');
        const keys = ['translatorApiKey', 'translationApiKey']
            .map(id => (document.getElementById(id) || {}).value || '')
            .filter(value => value.trim());
        let masked = null;
        try {
            const result = await pywebview.api.console_text_for_copy(text, keys);
            if (result && result.success) masked = result.text;
        } catch (e) {
            masked = null;
        }
        if (masked === null) return;
        if (await this._toClipboard(masked) && btn) {
            btn.textContent = 'Copied';
            clearTimeout(this._copyTimer);
            this._copyTimer = setTimeout(() => { btn.textContent = 'Copy'; }, 1500);
        }
    },

    async _toClipboard(text) {
        try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
                await navigator.clipboard.writeText(text);
                return true;
            }
        } catch (e) {
            // the page may not be allowed the Clipboard API: the older way below
        }
        const area = document.createElement('textarea');
        area.value = text;
        area.setAttribute('readonly', '');
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        let copied = false;
        try {
            copied = document.execCommand('copy');
        } catch (e) {
            copied = false;
        }
        document.body.removeChild(area);
        return copied;
    },

    log(message, type = 'info') {
        const output = document.getElementById('consoleOutput');
        const line = document.createElement('div');
        line.className = `console-line ${type}`;
        line.textContent = message;
        output.appendChild(line);

        this._autoScroll(output);
    },

    // Scroll to bottom unless the user unchecked the Auto-scroll toggle.
    // requestAnimationFrame ensures the DOM has been updated first.
    _autoScroll(output) {
        const toggle = document.getElementById('consoleAutoScroll');
        if (toggle && !toggle.checked) return;
        requestAnimationFrame(() => {
            if (output) {
                output.scrollTop = output.scrollHeight;
            }
        });
    },

    clear() {
        const output = document.getElementById('consoleOutput');
        output.innerHTML = '<div class="console-line">Ready.</div>';
    },

    appendRaw(text) {
        const output = document.getElementById('consoleOutput');

        // Split by lines but preserve empty lines
        const lines = text.split('\n');

        lines.forEach((line, index) => {
            // Skip the last empty line from split
            if (index === lines.length - 1 && line === '') return;

            const lineEl = document.createElement('div');
            lineEl.className = 'console-line';
            lineEl.textContent = line || ' '; // Use space for empty lines to preserve height
            output.appendChild(lineEl);
        });

        this._autoScroll(output);
    }
};

// ============================================================
// Progress Management
// ============================================================
const ProgressManager = {
    init() {
        this.progressBar = document.getElementById('progressBar');
        this.progressFill = document.getElementById('progressFill');
        this.statusLabel = document.getElementById('statusLabel');
    },

    setIndeterminate(active) {
        this.progressBar.classList.toggle('indeterminate', active);
    },

    setProgress(percent) {
        this.progressBar.classList.remove('indeterminate');
        this.progressFill.style.width = `${percent}%`;
    },

    setStatus(text) {
        this.statusLabel.textContent = text;
    },

    reset() {
        this.setIndeterminate(false);
        this.setProgress(0);
        this.setStatus('Idle');
    }
};

// ============================================================
// Error Handler
// ============================================================
const ErrorHandler = {
    show(title, message) {
        // Log to console
        ConsoleManager.log(`✗ ${title}: ${message}`, 'error');

        // Also show browser alert for critical errors
        // In future, could be replaced with custom modal dialog
        // The GUI's own titles and messages in the chosen language; a message from the
        // program (no catalogue entry) stays as it is.
        alert(`${I18n.t(title)}\n\n${I18n.t(message)}`);
    },

    showWarning(title, message) {
        ConsoleManager.log(`⚠ ${title}: ${message}`, 'warning');
    },

    showSuccess(title, message) {
        ConsoleManager.log(`✓ ${title}: ${message}`, 'success');
    }
};

// ============================================================
// A run that did not start, or ended without a run summary (design 22.9.2; owner D-G)
// ============================================================
const RunStopDialog = {
    show(title, text, offerCpu) {
        ConsoleManager.log(`✗ ${title}: ${text}`, 'error');
        document.getElementById('runStopTitle').textContent = title;
        document.getElementById('runStopText').textContent = text;
        document.getElementById('runStopCpuBtn').style.display = offerCpu ? '' : 'none';
        document.getElementById('runStopModal').classList.add('active');
    },

    close() {
        document.getElementById('runStopModal').classList.remove('active');
    },

    async runOnCpu() {
        // "Run on the CPU this time": the same run again with --device cpu (every part on the CPU).
        this.close();
        if (!ProcessManager.beginStart()) return;   // one start at a time (owner W647 1)
        let result = null;
        try {
            result = await pywebview.api.rerun_on_cpu();
        } catch (error) {
            result = { success: false, message: error.toString() };
        } finally {
            ProcessManager.endStart(!!(result && result.success));
        }
        if (result && result.success) {
            AppState.isRunning = true;
            ProcessManager.updateButtonStates();
            ProgressManager.setIndeterminate(true);
            ProgressManager.setStatus('Running on the CPU (not accelerated)...');
            // The command line is echoed by the API (api.py) into the run's output (owner W509: not twice). The
            // stopped run ended the log polling; start it again, or this run's console stays empty to the end.
            ProcessManager.stopLogPolling();
            ProcessManager.startLogPolling();
            ProcessManager.startStatusMonitoring();
        } else {
            ErrorHandler.show('The run could not start again', (result && result.message) || '');
        }
    }
};

// ============================================================
// Process Management (Real API Integration)
// ============================================================
const ProcessManager = {
    // One start at a time (1.10.2, owner W647 1). beginStart() is called at the click, before the start call:
    // it answers false when a run is already starting or running, else it greys the Start button and shows
    // "Starting...". endStart(started) is called when the start call has returned.
    beginStart() {
        if (AppState.isStarting || AppState.isRunning) return false;
        AppState.isStarting = true;
        this.updateButtonStates();
        // What the status line said before; a start that fails puts it back (it may name why the last run stopped).
        this._statusBeforeStart = ProgressManager.statusLabel.textContent;
        ProgressManager.setIndeterminate(true);
        ProgressManager.setStatus('Starting...');
        return true;
    },

    endStart(started) {
        AppState.isStarting = false;
        if (!started) {
            ProgressManager.setIndeterminate(false);
            ProgressManager.setStatus(this._statusBeforeStart);
        }
        this.updateButtonStates();
    },

    async start() {
        // A run is already starting or running: this click starts nothing.
        if (AppState.isStarting || AppState.isRunning) return;

        // Validate form
        if (!FormManager.validateForm()) {
            ErrorHandler.show('No Files Selected', 'Please add at least one file or folder before starting.');
            return;
        }

        if (!this.beginStart()) return;
        let started = false;
        try {
            // Collect form options
            const options = FormManager.collectFormData();

            // Capture translation settings before starting (in case user switches tabs)
            TranslateIntegrationManager.captureSettingsOnStart();

            // Start process via API
            const result = await pywebview.api.start_process(options);

            if (result.success) {
                // Update UI state
                started = true;
                AppState.isRunning = true;
                this.updateButtonStates();

                // Start progress indication
                ProgressManager.setIndeterminate(true);
                ProgressManager.setStatus('Running...');

                // Log command
                if (result.command) {
                    // The command line is echoed by the API (api.py) into the run's output; not twice (owner W509).
                }

                // Start log polling
                this.startLogPolling();

                // Start status monitoring
                this.startStatusMonitoring();

                ConsoleManager.log('Process started successfully', 'info');
            } else {
                ErrorHandler.show('Start Failed', result.message);
            }
        } catch (error) {
            ErrorHandler.show('Start Error', error.toString());
        } finally {
            this.endStart(started);
        }
    },

    async cancel() {
        try {
            const result = await pywebview.api.cancel_process();

            if (result.success) {
                ConsoleManager.log('Process cancelled by user', 'warning');

                // Stop polling
                this.stopLogPolling();
                this.stopStatusMonitoring();

                // Update UI
                AppState.isRunning = false;
                this.updateButtonStates();
                ProgressManager.reset();
                ProgressManager.setStatus('Cancelled');
            } else {
                ErrorHandler.show('Cancel Failed', result.message);
            }
        } catch (error) {
            ErrorHandler.show('Cancel Error', error.toString());
        }
    },

    startLogPolling() {
        // Never two readers: an earlier one left running would take lines out of the queue and drop them.
        this.stopLogPolling();
        // Poll every 100ms for new logs
        AppState.logPollInterval = setInterval(async () => {
            try {
                const logs = await pywebview.api.get_logs();

                // Guard against overlapping async callbacks (same race as status monitor)
                if (!AppState.logPollInterval) return;

                if (logs && logs.length > 0) {
                    logs.forEach(line => {
                        // Remove trailing newline if present
                        const cleanLine = line.replace(/\n$/, '');
                        if (cleanLine) {
                            ConsoleManager.appendRaw(cleanLine);
                        }
                    });
                }
            } catch (error) {
                console.error('Log polling error:', error);
                // Don't show error to user - just log to console
            }
        }, 100);
    },

    stopLogPolling() {
        if (AppState.logPollInterval) {
            clearInterval(AppState.logPollInterval);
            AppState.logPollInterval = null;
        }
    },

    startStatusMonitoring() {
        // Never two monitors (same reason as the log reader above).
        this.stopStatusMonitoring();
        // Poll every 500ms for process status
        AppState.statusPollInterval = setInterval(async () => {
            try {
                const status = await pywebview.api.get_process_status();

                // Guard: another concurrent callback may have already handled completion
                // and called stopStatusMonitoring() while this one was awaiting.
                // setInterval with async callbacks does not prevent overlap — multiple
                // in-flight callbacks can all see status='completed' when the pywebview
                // message queue drains after heavy LLM streaming. Only the first one
                // should act; the rest must exit here.
                if (!AppState.statusPollInterval) return;

                // Update status label, with the per-file indicator when available
                if (status.current_file) {
                    const count = status.files_total
                        ? ` (${status.files_current}/${status.files_total})`
                        : '';
                    const passLabel = (status.pass_number && status.pass_total)
                        ? ` Pass ${status.pass_number}/${status.pass_total}`
                        : '';
                    ProgressManager.setStatus(
                        `Transcribing${passLabel}: ${status.current_file}${count}`);
                    if (typeof status.progress === 'number') {
                        ProgressManager.setProgress(status.progress);
                    }
                } else {
                    ProgressManager.setStatus(this.formatStatus(status.status));
                }

                // Check if process finished
                if (status.status === 'completed' ||
                    status.status === 'error' ||
                    status.status === 'cancelled') {

                    // Stop polling
                    this.stopLogPolling();
                    this.stopStatusMonitoring();

                    // Fetch any remaining logs
                    await this.fetchRemainingLogs();

                    // Update UI
                    AppState.isRunning = false;
                    this.updateButtonStates();

                    // Show completion status, in the CLI's own words: the per-file
                    // tally from whisperjav_run.json. The exit status is the CLI's
                    // decision; the GUI repeats it and never re-derives it.
                    const summary = status.run_summary || null;
                    const tally = summary ? summary.tally : null;
                    if (status.status === 'completed') {
                        ProgressManager.setProgress(100);
                        ProgressManager.setStatus(tally ? `Finished · ${tally}` : 'Finished');

                        // For Ensemble Mode (tab3), translation is handled by CLI --translate flag
                        // For other modes, trigger separate translation subprocess if enabled
                        const isEnsembleMode = AppState.activeTab === 'tab3';
                        const needsALook = summary && (summary.counts.empty > 0 || summary.counts.suspect > 0);
                        // The tally is in the run summary and in the API's closing line; this line says only
                        // what they do not (owner W509: the end lines once).
                        const body = needsALook ? 'Some files ended empty or suspect (listed above).' : '';
                        this.logFileStates(summary);

                        if (isEnsembleMode) {
                            // CLI handled everything including translation (if enabled)
                            const note = TranslateIntegrationManager.wasEnabledOnStart()
                                ? `${body} Translation was run as part of the ensemble.`.trim()
                                : body;
                            if (note) {
                                ErrorHandler.showSuccess('Finished', note);
                            }
                        } else {
                            // Transcription Mode - translation needs separate subprocess (legacy)
                            if (body) {
                                ErrorHandler.showSuccess('Finished', body);
                            }

                            if (TranslateIntegrationManager.wasEnabledOnStart()) {
                                // Use output_files from API (computed based on mode/language)
                                const outputFiles = status.output_files || [];
                                if (outputFiles.length > 0) {
                                    TranslateIntegrationManager.onTranscriptionComplete(outputFiles);
                                } else {
                                    console.warn('Translation enabled but no output files returned from API');
                                }
                            }
                        }
                    } else if (status.status === 'error') {
                        ProgressManager.reset();
                        this.logFileStates(summary);
                        if (summary && summary.note) {
                            ProgressManager.setStatus(`Stopped · ${tally}`);
                            ErrorHandler.show('Run stopped', `${summary.note} Files: ${tally}. Exit status ${status.exit_code}.`);
                        } else if (tally) {
                            ProgressManager.setStatus(`Finished with failures · ${tally}`);
                            ErrorHandler.show('Finished with failures',
                                `Files: ${tally}. Exit status ${status.exit_code}; a run fails on: ${(summary.fails_on || ['failed']).join(', ')}. See the RUN SUMMARY in the console.`);
                        } else if (status.working_folder_in_use) {
                            // Another run uses the working folder: this run refused to start (1.10.2, owner W648 2).
                            ProgressManager.setStatus(`The run did not start (exit status ${status.exit_code})`);
                            RunStopDialog.show('The run did not start',
                                `${status.working_folder_in_use} Nothing was processed.`, false);
                        } else if (status.exit_code === 3) {
                            // design 22.9.2 (owner D-G): this install's NVIDIA GPU cannot be used now.
                            ProgressManager.setStatus('The run did not start (exit status 3)');
                            RunStopDialog.show('The NVIDIA GPU cannot be used', status.reason || '', true);
                        } else if (status.exit_code === 2 || status.exit_code === 4) {
                            // T68: an argument error (2) or PyTorch missing (4): nothing was processed.
                            ProgressManager.setStatus(`The run did not start (exit status ${status.exit_code})`);
                            // The probe's reason already ends with "Nothing was processed." (P7 finding 7).
                            const reason = (status.reason || '').replace(/\s*Nothing was processed\.\s*$/, '');
                            RunStopDialog.show('The run did not start',
                                `${reason} Nothing was processed.`.trim(), false);
                        } else {
                            // T68x: a crash, possibly after some files were written -- not "did not start".
                            ProgressManager.setStatus(`Ended without a run summary (exit status ${status.exit_code})`);
                            RunStopDialog.show('The run ended without a run summary',
                                `WhisperJAV stopped (exit status ${status.exit_code}) before it could write its run ` +
                                `summary. Files finished before that are in the output folder. The console shows what happened.`,
                                false);
                        }
                    } else if (status.status === 'cancelled') {
                        ProgressManager.reset();
                        ProgressManager.setStatus('Cancelled');
                    }
                }
            } catch (error) {
                console.error('Status monitoring error:', error);
                // Don't show error to user - just log to console
            }
        }, 500);
    },

    stopStatusMonitoring() {
        if (AppState.statusPollInterval) {
            clearInterval(AppState.statusPollInterval);
            AppState.statusPollInterval = null;
        }
    },

    async fetchRemainingLogs() {
        // Fetch any remaining logs after process completes
        try {
            const logs = await pywebview.api.get_logs();
            if (logs && logs.length > 0) {
                logs.forEach(line => {
                    const cleanLine = line.replace(/\n$/, '');
                    if (cleanLine) {
                        ConsoleManager.appendRaw(cleanLine);
                    }
                });
            }
        } catch (error) {
            console.error('Error fetching remaining logs:', error);
        }
    },

    logFileStates(summary) {
        // State-aware close: name every file that did not end 'done', in the
        // CLI's words, and say where the manifest is. 'done' files are counted
        // in the tally; the RUN SUMMARY table in the console has all of them.
        if (!summary) return;
        const files = summary.files || [];
        for (const f of files) {
            if (f.state === 'done') continue;
            const level = f.state === 'failed' ? 'error' : (f.state === 'skipped' ? 'info' : 'warning');
            ConsoleManager.log(`${f.state}: ${f.name}${f.detail ? ' — ' + f.detail : ''}`, level);
        }
        // The manifest's path is the run summary's last line (owner W509: said once).
    },

    formatStatus(status) {
        // Format status for display
        const statusMap = {
            'idle': 'Idle',
            'running': 'Running...',
            'completed': 'Finished',
            'cancelled': 'Cancelled',
            'error': 'Finished with failures'
        };
        return statusMap[status] || status;
    },

    updateButtonStates() {
        const startBtn = document.getElementById('startBtn');
        const cancelBtn = document.getElementById('cancelBtn');
        const hasFiles = AppState.selectedFiles.length > 0;

        // Start button: enabled only if files exist and no run is starting or running
        startBtn.disabled = !hasFiles || AppState.isRunning || AppState.isStarting;

        // Cancel button: enabled only if running
        cancelBtn.disabled = !AppState.isRunning;

        // File management buttons: disabled if running
        FileListManager.updateButtons();
    }
};

// ============================================================
// Directory Controls (Real API Integration)
// ============================================================
const DirectoryControls = {
    _savedOutputDir: '',  // Stores previous output dir when source mode is toggled on

    init() {
        document.getElementById('browseOutputBtn').addEventListener('click', () => this.browseOutput());
        document.getElementById('openOutputBtn').addEventListener('click', () => this.openOutput());
        document.getElementById('browseTempBtn').addEventListener('click', () => this.browseTemp());

        // "Save next to source video" checkbox toggle
        const sourceCheckbox = document.getElementById('outputToSource');
        sourceCheckbox.addEventListener('change', () => this.toggleSourceOutput(sourceCheckbox.checked));
    },

    toggleSourceOutput(enabled) {
        const outputDirInput = document.getElementById('outputDir');
        const browseBtn = document.getElementById('browseOutputBtn');

        if (enabled) {
            // Save current value and switch to "source" sentinel
            this._savedOutputDir = outputDirInput.value;
            outputDirInput.value = 'source';
            AppState.outputDir = 'source';
            outputDirInput.disabled = true;
            browseBtn.disabled = true;
        } else {
            // Restore previous output directory (prefer saved, then fallback)
            const restoreDir = this._savedOutputDir && this._savedOutputDir !== 'source'
                ? this._savedOutputDir
                : (AppState._fallbackOutputDir || AppState.outputDir);
            outputDirInput.value = restoreDir;
            AppState.outputDir = restoreDir;
            outputDirInput.disabled = false;
            browseBtn.disabled = false;
        }
    },

    // #454: called after Remember settings restores the form. The "Save next to source
    // video" box is not saved; the Output field is, and the field is what the run sends
    // as --output-dir. So set the box from the field: blank or "source" means next to
    // the video (a blank used to stay under a ticked box and reach the program as
    // --output-dir "", which wrote into site-packages); any other folder means that
    // folder, with the box unticked so the screen shows where the files will go.
    syncOutputDir() {
        const sourceCheckbox = document.getElementById('outputToSource');
        const outputDirInput = document.getElementById('outputDir');
        const browseBtn = document.getElementById('browseOutputBtn');
        if (!sourceCheckbox || !outputDirInput) return;
        const value = (outputDirInput.value || '').trim();
        const toSource = !value || value.toLowerCase() === 'source';
        sourceCheckbox.checked = toSource;
        if (toSource) {
            outputDirInput.value = 'source';
        } else {
            this._savedOutputDir = outputDirInput.value;
        }
        AppState.outputDir = outputDirInput.value;
        outputDirInput.disabled = toSource;
        if (browseBtn) browseBtn.disabled = toSource;
    },

    async browseOutput() {
        try {
            const result = await pywebview.api.select_output_directory();

            if (result.success && result.path) {
                document.getElementById('outputDir').value = result.path;
                AppState.outputDir = result.path;
                ConsoleManager.log(`Output directory: ${result.path}`, 'info');
            }
            // If cancelled, result.success will be false but no error message needed
        } catch (error) {
            ErrorHandler.show('Browse Output Error', error.toString());
        }
    },

    async openOutput() {
        let path = document.getElementById('outputDir').value;

        if (!path) {
            ErrorHandler.showWarning('No Output Directory', 'Please specify an output directory first.');
            return;
        }

        // "source" is a sentinel meaning "save next to source file" —
        // resolve to the parent directory of the first selected file
        if (path === 'source' && AppState.selectedFiles.length > 0) {
            const firstFile = AppState.selectedFiles[0];
            const lastSlash = Math.max(firstFile.lastIndexOf('/'), firstFile.lastIndexOf('\\'));
            if (lastSlash > 0) {
                path = firstFile.substring(0, lastSlash);
            }
        }

        try {
            const result = await pywebview.api.open_output_folder(path);

            if (result.success) {
                ConsoleManager.log(`Opened folder: ${path}`, 'info');
            } else {
                ErrorHandler.show('Open Folder Failed', result.message);
            }
        } catch (error) {
            ErrorHandler.show('Open Folder Error', error.toString());
        }
    },

    async browseTemp() {
        try {
            const result = await pywebview.api.select_folder();

            if (result.success && result.path) {
                document.getElementById('tempDir').value = result.path;
                ConsoleManager.log(`Temp directory: ${result.path}`, 'info');
            }
            // If cancelled, result.success will be false but no error message needed
        } catch (error) {
            ErrorHandler.show('Browse Temp Error', error.toString());
        }
    }
};

// ============================================================
// Speech Enhancer menu with the "For VAD only" tick box (1.10.2)
// ============================================================
// Owner W596 3: "enhance for VAD only" is the default for every speech enhancer; in the Speech Enhancer
// pull-down, under a divider, a tick box "For VAD only", ticked, which the user may untick. A native <select>
// cannot hold a tick box, so each pass's select stays in the page, hidden, and keeps its value, its change
// events and its disabled state for the rest of this file; this menu is drawn from it. The tick box is the
// pass's existing #passN-enhance-for-vad (its row is never shown); the menu shows it where its row's
// data-applicable is '1' (EnsembleManager.updateEnhanceForVadCheckbox). Texts drafted for the owner's approval.
const EnhancerMenu = {
    VAD_LABEL: 'For VAD only',
    VAD_TITLE: 'The cleaned-up audio is used to find the speech; the original audio goes to the ASR model. '
        + 'On by default. Untick it to give the cleaned-up audio to the ASR model too.',
    _menus: {},
    _globalBound: false,

    attach(passId) {
        const select = document.getElementById(`${passId}-enhancer`);
        if (!select || this._menus[passId]) return;
        const box = document.getElementById(`${passId}-enhance-for-vad`);
        const row = document.getElementById(`${passId}-enhance-vad-row`);

        const wrap = document.createElement('div');
        wrap.className = 'enh-dd';
        select.parentNode.insertBefore(wrap, select);
        wrap.appendChild(select);
        const button = document.createElement('button');
        button.type = 'button';
        button.className = select.className;
        button.classList.add('enh-dd-button');
        button.setAttribute('aria-haspopup', 'listbox');
        // The button and the menu copy the select's texts, which I18n has already translated (and translate their
        // own two texts with I18n.t), so I18n does not walk them; the select itself stays translated as before.
        button.setAttribute('data-i18n-skip', '');
        select.classList.add('enh-dd-native');
        wrap.appendChild(button);
        const menu = document.createElement('div');
        menu.className = 'enh-dd-menu';
        menu.setAttribute('role', 'listbox');
        menu.setAttribute('data-i18n-skip', '');
        menu.style.display = 'none';
        wrap.appendChild(menu);
        const m = { passId, select, box, row, wrap, button, menu };
        this._menus[passId] = m;

        button.addEventListener('click', (e) => {
            e.stopPropagation();
            if (menu.style.display === 'none') this.open(passId); else this.close(passId);
        });
        menu.addEventListener('click', (e) => e.stopPropagation());
        select.addEventListener('change', () => this.refresh(passId));
        box?.addEventListener('change', () => this.refresh(passId));

        // Values set from code (presets, saved settings, pipeline presets) fire no event: repaint on them too.
        const repaint = () => this.refresh(passId);
        const hook = (el, proto, prop) => {
            const d = Object.getOwnPropertyDescriptor(proto, prop);
            if (!el || !d) return;
            Object.defineProperty(el, prop, {
                configurable: true,
                get() { return d.get.call(this); },
                set(v) { d.set.call(this, v); repaint(); }
            });
        };
        hook(select, HTMLSelectElement.prototype, 'value');
        hook(select, HTMLSelectElement.prototype, 'selectedIndex');
        hook(box, HTMLInputElement.prototype, 'checked');
        new MutationObserver(repaint).observe(select, {
            attributes: true, attributeFilter: ['disabled', 'label', 'title', 'class'],
            childList: true, subtree: true, characterData: true
        });
        if (row) new MutationObserver(repaint).observe(row, { attributes: true, attributeFilter: ['data-applicable'] });

        if (!this._globalBound) {
            this._globalBound = true;
            document.addEventListener('click', () => this.closeAll());
            document.addEventListener('keydown', (e) => { if (e.key === 'Escape') this.closeAll(); });
        }
        this.refresh(passId);
    },

    _short(text) {
        // "htdemucs (Demucs v4)" -> "htdemucs"; also the full-width brackets of the Chinese texts.
        return String(text || '').replace(/\s*[(（].*$/, '').trim();
    },

    _applies(m) {
        return !!m.box && !!m.row && m.row.dataset.applicable === '1';
    },

    refresh(passId) {
        const m = this._menus[passId];
        if (!m) return;
        const sel = m.select;
        const opt = sel.options[sel.selectedIndex];
        const group = opt && opt.parentElement && opt.parentElement.tagName === 'OPTGROUP' ? opt.parentElement : null;
        const optText = opt ? opt.textContent.trim() : '';
        // 1.10.2 (owner W598 2a): each entry carries its own name; a section heading (Vocal Separation, DSP) only
        // groups them, so the closed menu shows the entry's name.
        const shown = this._short(optText);
        const isReal = !!opt && opt.value !== 'none' && opt.value !== '';
        const vadOn = this._applies(m) && isReal && m.box.checked;
        m.button.textContent = shown;
        const vadNote = vadOn ? ` — ${I18n.t(this.VAD_LABEL)}` : '';
        m.button.title = (group ? `${group.label}: ${optText}` : optText) + vadNote;
        m.button.disabled = sel.disabled;
        if (sel.disabled) this.close(passId);
        if (m.menu.style.display !== 'none') this._build(m);
    },

    _item(m, opt, nested) {
        const div = document.createElement('div');
        div.className = 'enh-dd-item' + (nested ? '' : ' top');
        div.setAttribute('role', 'option');
        div.textContent = opt.textContent.trim();
        if (opt.title) div.title = opt.title;
        const off = opt.disabled || opt.classList.contains('coming-soon');
        if (off) div.classList.add('disabled');
        if (opt.value === m.select.value) {
            div.classList.add('selected');
            div.setAttribute('aria-selected', 'true');
        }
        if (!off) {
            div.addEventListener('click', () => {
                if (m.select.value !== opt.value) {
                    m.select.value = opt.value;
                    m.select.dispatchEvent(new Event('change', { bubbles: true }));
                }
                this.close(m.passId);
            });
        }
        return div;
    },

    _build(m) {
        const menu = m.menu;
        menu.innerHTML = '';
        for (const child of m.select.children) {
            if (child.tagName === 'OPTGROUP') {
                const head = document.createElement('div');
                head.className = 'enh-dd-group';
                head.textContent = child.label;
                menu.appendChild(head);
                for (const opt of child.children) {
                    if (opt.tagName === 'OPTION') menu.appendChild(this._item(m, opt, true));
                }
            } else if (child.tagName === 'OPTION') {
                menu.appendChild(this._item(m, child, false));
            } else if (child.tagName === 'HR') {
                const hr = document.createElement('hr');
                hr.className = 'enh-dd-divider';
                menu.appendChild(hr);
            }
        }
        if (this._applies(m)) {
            const hr = document.createElement('hr');
            hr.className = 'enh-dd-divider';
            menu.appendChild(hr);
            const label = document.createElement('label');
            label.className = 'enh-dd-vad';
            label.title = I18n.t(this.VAD_TITLE);
            const cb = document.createElement('input');
            cb.type = 'checkbox';
            cb.checked = m.box.checked;
            cb.addEventListener('change', () => {
                m.box.checked = cb.checked;
                m.box.dispatchEvent(new Event('change', { bubbles: true }));
            });
            const span = document.createElement('span');
            span.textContent = I18n.t(this.VAD_LABEL);
            label.appendChild(cb);
            label.appendChild(span);
            menu.appendChild(label);
        }
    },

    open(passId) {
        const m = this._menus[passId];
        if (!m || m.select.disabled) return;
        this.closeAll();
        this._build(m);
        m.menu.style.display = 'block';
        m.button.setAttribute('aria-expanded', 'true');
    },

    close(passId) {
        const m = this._menus[passId];
        if (!m) return;
        m.menu.style.display = 'none';
        m.button.setAttribute('aria-expanded', 'false');
    },

    closeAll() {
        Object.keys(this._menus).forEach(k => this.close(k));
    }
};

// ============================================================
// Two-Pass Ensemble Manager
// ============================================================
const EnsembleManager = {
    // 1.10.2 (owner W603, rule (ii)): a remembered setting or an Ensemble preset can name a
    // speech enhancer the Speech Enhancer menu no longer offers. That pass is then marked
    // until the user chooses an entry in its menu, and Start is refused while it is marked
    // (text approved, owner W603). removedEnhancer holds the saved value while the mark
    // stands, so the settings file keeps it until the user chooses (it is not rewritten on load).
    removedEnhancer: { pass1: null, pass2: null },

    // State - Full Configuration Snapshot approach
    state: {
        pass1: {
            // 1.10.0 (owner W343, W344): pass 1 is Cohere-CrispASR ("cohere") / balanced /
            // semantic / none / FireRedVAD. Keep in step with index.html's selected options,
            // CRISPASR_DEFAULT_SENSITIVITY in config/segmenter_presets.py and applyPipelinePresets below.
            pipeline: 'cohere-crispasr',
            sensitivity: 'balanced',
            sceneDetector: 'semantic',
            speechEnhancer: 'none',
            speechSegmenter: 'firered-vad',
            vadVersion: '4.0',  // v1.9.2: which Silero build the BUILT-IN VAD runs (balanced only).
                                // Keep in step with defaultVadVersion below and with
                                // DEFAULT_VAD_VERSION in modules/silero_vad_adapter.py.
            model: 'cohere-asr-ja-v0.1',
            customized: false,
            params: null,  // null = use defaults, object = full custom config
            presetName: null,  // Name of loaded preset, or null if none
            isTransformers: false,  // Track if using Transformers pipeline
            isQwen: false,  // ChronosJAV umbrella: any of qwen / anime-whisper / cohere
            isAnimeWhisper: false,  // Track if using Anime-Whisper specifically
            isCohere: false,  // Track if using Cohere-Transcribe specifically (v1.8.14)
            isCrispasr: true,  // Track if using a CrispASR pipeline (parakeet-crispasr / cohere-crispasr, 1.10.0)
            isXxl: false,  // Track if using BYOP Faster Whisper XXL (pass 1 too since 1.10.0, item 5)
            framer: 'vad-grouped',  // Qwen temporal framer (vad-grouped/full-scene)
            dspEffects: ['loudnorm'],  // Default FFmpeg DSP effects
            // Dual-track: use enhanced audio for VAD only, original for ASR. On by default since 1.10.2 (owner W596 3).
            enhanceForVad: true,
            // A CrispASR pass's word timestamps, from its Customize Timing tab (1.10.1; owner W413): 'model',
            // 'aligner', or null for the pipeline's default (crispasrDefaults). Sent as --passN-word-timestamps.
            wordTimestamps: null
        },
        pass2: {
            enabled: false,
            // 1.10.0 (owner W343, W344): pass 2 is Parakeet-CrispASR ("parakeet") / aggressive /
            // semantic / none / TEN VAD, and stays off until the user ticks it.
            pipeline: 'parakeet-crispasr',
            sensitivity: 'aggressive',
            sceneDetector: 'semantic',
            speechEnhancer: 'none',
            speechSegmenter: 'ten',  // TEN VAD on pass 2 for segmentation diversity vs pass 1's FireRedVAD
            vadVersion: '4.0',  // v1.9.2: which Silero build the BUILT-IN VAD runs (balanced only).
                                // Keep in step with defaultVadVersion below and with
                                // DEFAULT_VAD_VERSION in modules/silero_vad_adapter.py.
            model: 'parakeet-tdt-0.6b-ja',
            customized: false,
            params: null,
            presetName: null,  // Name of loaded preset, or null if none
            isTransformers: false,
            isQwen: false,  // ChronosJAV umbrella: any of qwen / anime-whisper / cohere
            isAnimeWhisper: false,
            isCohere: false,  // v1.8.14: Cohere-Transcribe preview (gated HF model)
            isCrispasr: true,  // Track if using a CrispASR pipeline (parakeet-crispasr / cohere-crispasr, 1.10.0)
            isXxl: false,  // Track if using BYOP Faster Whisper XXL
            framer: 'vad-grouped',  // Qwen temporal framer (vad-grouped/full-scene)
            dspEffects: ['loudnorm'],  // Default FFmpeg DSP effects
            // Dual-track: use enhanced audio for VAD only, original for ASR. On by default since 1.10.2 (owner W596 3).
            enhanceForVad: true,
            // A CrispASR pass's word timestamps, from its Customize Timing tab (1.10.1; owner W413): 'model',
            // 'aligner', or null for the pipeline's default (crispasrDefaults). Sent as --passN-word-timestamps.
            wordTimestamps: null
        },
        // BYOP Faster Whisper XXL: one program and one Extra Args box for the install, used by
        // whichever pass is XXL -- either or both (1.10.0, item 5; owner W271 3). Each pass sends
        // its own model from its Model column.
        xxl: {
            exePath: '',  // Persisted path to XXL executable
            extraArgs: '--verbose True --standard_asia'  // Default XXL args (model flows via the Model column)
        },
        mergeStrategy: 'pass1_primary',
        serialMode: true,  // 1.10.1: "Finish each file" ticked by default (owner W493 1)
        currentCustomize: null  // 'pass1' or 'pass2'
    },

    // Model options for different pipeline types
    legacyModels: [
        { value: 'large-v2', label: 'Large V2' },
        { value: 'large-v3', label: 'Large V3' },
        { value: 'turbo', label: 'Turbo' },
        // v1.9.0: whisper-ja-1.5B Japanese finetune (CT2 conversion, word timestamps
        // intact). Balanced pipeline only — the Fidelity (OpenAI Whisper) pipeline
        // cannot load CTranslate2 checkpoints.
        { value: 'TransWithAI/whisper-ja-1.5B-ct2', label: 'whisper-ja-1.5B (CT2, JA)' }
    ],
    transformersModels: [
        { value: 'kotoba-tech/kotoba-whisper-bilingual-v1.0', label: 'Kotoba Bilingual v1.0' },
        { value: 'kotoba-tech/kotoba-whisper-v2.2', label: 'Kotoba v2.2 (Latest)' },
        { value: 'kotoba-tech/kotoba-whisper-v2.1', label: 'Kotoba v2.1' },
        { value: 'kotoba-tech/kotoba-whisper-v2.0', label: 'Kotoba v2.0' },
        { value: 'openai/whisper-large-v3-turbo', label: 'Whisper Large v3 Turbo' },
        { value: 'openai/whisper-large-v2', label: 'Whisper Large v2' }
    ],
    qwenModels: [
        { value: 'Qwen/Qwen3-ASR-1.7B', label: 'Qwen3-ASR-1.7B    8GB' },
        { value: 'Qwen/Qwen3-ASR-0.6B', label: 'Qwen3-ASR-0.6B    4GB' },
        // v1.9.0 (R6.4): full SFT on litagin galgame speech corpus. Published
        // CER 0.1437→0.1285 vs base (anime speech −26.8% rel.); owner-tested.
        { value: 'jaykwok/Qwen3-ASR-1.7B-JA-Anime-Galgame', label: 'JA Anime-Galgame 1.7B    8GB' },
        // v1.9.0 (R6.1): JA finetune focused on proper nouns / kanji-heavy
        // expressions; owner-tested.
        { value: 'neosophie/Qwen3-ASR-1.7B-JA', label: 'JA-tuned 1.7B (neosophie)    8GB' }
    ],
    animeWhisperModels: [
        { value: 'litagin/anime-whisper', label: 'anime-whisper    ~4GB' },
        { value: 'efwkjn/whisper-ja-anime-v0.3', label: 'efwkjn/whisper-ja-anime-v0.3    ~3GB (experimental, #232)' },
        { value: 'kotoba-tech/kotoba-whisper-v2.0', label: 'Kotoba v2.0    ~2GB' },
        { value: 'kotoba-tech/kotoba-whisper-v2.1', label: 'Kotoba v2.1    ~2GB' }
    ],
    cohereModels: [
        // v1.8.14: single official Cohere repo (gated). Finetune variants
        // can be added in v1.9.0 once a v1.8.14 benchmark cycle establishes
        // a quality baseline.
        { value: 'CohereLabs/cohere-transcribe-03-2026', label: 'Cohere-Transcribe-03-2026    ~4-8GB (gated)' }
    ],
    // The CrispASR pipelines' models (1.10.0; 1.10.1, owner W400, W401): per pipeline, the short names
    // --passN-model takes, the pipeline's default first, each named by its quantization and the GPU memory
    // it needs. Keep in step with whisperjav/crispasr/manifest.py (PIPELINE_MODELS, PIPELINE_DEFAULT_MODEL,
    // menu_label); tests/test_gui_crispasr_pipelines.py compares them.
    crispasrModels: {
        'parakeet-crispasr': [
            { value: 'parakeet-tdt-0.6b-ja', label: 'Parakeet TDT 0.6B ja (q8_0), ~0.9 GB VRAM' },
            { value: 'parakeet-tdt-0.6b-ja-f16', label: 'Parakeet TDT 0.6B ja (f16), ~1.5 GB VRAM' }
        ],
        'cohere-crispasr': [
            { value: 'cohere-asr-ja-v0.1', label: 'Cohere Transcribe ja v0.1 (q8_0), ~2.5 GB VRAM' },
            { value: 'cohere-asr-ja-v0.1-f16', label: 'Cohere Transcribe ja v0.1 (f16), ~4.1 GB VRAM' },
            { value: 'cohere-asr-ja', label: 'Cohere ASR ja (q8_0), ~2.5 GB VRAM' },
            { value: 'cohere-asr-ja-f16', label: 'Cohere ASR ja (f16), ~4.1 GB VRAM' },
            { value: 'cohere-transcribe-2', label: 'Cohere Transcribe 2 (q8_0), ~2.9 GB VRAM' },
            { value: 'cohere-transcribe-2-f16', label: 'Cohere Transcribe 2 (f16), ~4.4 GB VRAM' },
            { value: 'cohere-transcribe-2-nano', label: 'Cohere Transcribe 2 Nano (q8_0), ~1.1 GB VRAM' },
            { value: 'cohere-transcribe-2-nano-f16', label: 'Cohere Transcribe 2 Nano (f16), ~1.1 GB VRAM' }
        ],
        'reazonspeech-crispasr': [
            { value: 'reazonspeech-nemo-v2-f16', label: 'ReazonSpeech NeMo v2 (f16), ~1.5 GB VRAM' },
            { value: 'reazonspeech-nemo-v2-q8_0', label: 'ReazonSpeech NeMo v2 (q8_0), ~0.9 GB VRAM' }
        ],
        'kotoba-crispasr': [
            { value: 'kotoba-whisper-v2.0-f16', label: 'Kotoba-Whisper v2.0 (f16), ~1.9 GB VRAM' },
            { value: 'kotoba-whisper-v2.0-q5_0', label: 'Kotoba-Whisper v2.0 (q5_0), ~0.9 GB VRAM' }
        ],
        'whisper-turbo-crispasr': [
            { value: 'whisper-large-v3-turbo-f16', label: 'Whisper large-v3-turbo (f16), ~2.0 GB VRAM' },
            { value: 'whisper-large-v3-turbo-q8_0', label: 'Whisper large-v3-turbo (q8_0), ~1.3 GB VRAM' }
        ],
        'whisper-large-crispasr': [
            { value: 'whisper-large-v2-f16', label: 'Whisper large-v2 (f16), ~4.1 GB VRAM' },
            { value: 'whisper-large-v2-q8_0', label: 'Whisper large-v2 (q8_0), ~2.7 GB VRAM' },
            { value: 'whisper-large-v3-f16', label: 'Whisper large-v3 (f16), ~4.3 GB VRAM' },
            { value: 'whisper-large-v3-q5_0', label: 'Whisper large-v3 (q5_0), ~2.2 GB VRAM' }
        ],
        'moss-crispasr': [
            { value: 'moss-transcribe-diarize-0.9b-f16', label: 'MOSS-Transcribe-Diarize 0.9B (f16), ~2.1 GB VRAM' },
            { value: 'moss-transcribe-diarize-0.9b-q8_0', label: 'MOSS-Transcribe-Diarize 0.9B (q8_0), ~1.7 GB VRAM' }
        ],
        // 1.10.2 (owner W574): only the files the GGUF model test tool ran.
        'haas-crispasr': [
            { value: 'haas-ja-v1.0-f16', label: 'Haas ja v1.0 (f16), ~1.6 GB VRAM' },
            { value: 'haas-ja-v1.0-q8_0', label: 'Haas ja v1.0 (q8_0), ~0.9 GB VRAM' }
        ],
        'qwen3-asr-crispasr': [
            { value: 'qwen3-asr-1.7b-f16', label: 'Qwen3-ASR 1.7B (f16), ~6.3 GB VRAM' },
            { value: 'qwen3-asr-1.7b-ja-anime-q8_0', label: 'Qwen3-ASR 1.7B JA Anime-Galgame (q8_0), ~3.6 GB VRAM' }
        ]
    },
    // Each CrispASR pipeline's speech segmenter and sensitivity when a pass names none
    // (CRISPASR_DEFAULT_SEGMENTERS, CRISPASR_DEFAULT_SENSITIVITY, config/segmenter_presets.py; owner W202 3,
    // W343, W344, W401); tests/test_gui_crispasr_pipelines.py compares them. wordTimestamps: where the pass's
    // subtitle times come from by default (crispasr/manifest.py word_timestamps_for; owner W411-W414). scene:
    // the scene detector a pass starts on (crispasr/pass_settings.py scene_detector_for; semantic when absent;
    // MOSS-CrispASR semantic too, owner W482; silero before it, W426 4).
    crispasrDefaults: {
        'parakeet-crispasr': { segmenter: 'ten', sensitivity: 'aggressive', wordTimestamps: 'model' },
        'cohere-crispasr': { segmenter: 'firered-vad', sensitivity: 'balanced', wordTimestamps: 'aligner' },
        'reazonspeech-crispasr': { segmenter: 'ten', sensitivity: 'aggressive', wordTimestamps: 'model' },
        'kotoba-crispasr': { segmenter: 'firered-vad', sensitivity: 'balanced', wordTimestamps: 'model' },
        'whisper-turbo-crispasr': { segmenter: 'firered-vad', sensitivity: 'balanced', wordTimestamps: 'model' },
        'whisper-large-crispasr': { segmenter: 'firered-vad', sensitivity: 'balanced', wordTimestamps: 'model' },
        // MOSS-CrispASR (owner W482): semantic scenes of 90-240 s and FireRedVAD (crispasr/pass_settings.py).
        'moss-crispasr': { segmenter: 'firered-vad', sensitivity: 'balanced', wordTimestamps: 'model', scene: 'semantic' },
        // 1.10.2 (owner W574): Parakeet-CrispASR's segmenter settings, on whose VAD groups both were measured;
        // Qwen3-ASR's text is timed by the aligner (its model gives no times).
        'haas-crispasr': { segmenter: 'ten', sensitivity: 'aggressive', wordTimestamps: 'model' },
        'qwen3-asr-crispasr': { segmenter: 'ten', sensitivity: 'aggressive', wordTimestamps: 'aligner' }
    },
    crispasrDefaultScene(pipeline) {
        const defaults = this.crispasrDefaults[pipeline];
        return (defaults && defaults.scene) || 'semantic';
    },
    // R-SCN (1.10.1; owner W448-W455; design docs/plans/design/2026-11-02-rscn-design.md section 15): the scene
    // detector rscn is offered for the pipelines the command line accepts it for (crispasr/pass_settings.py
    // RSCN_PIPELINES; tests/test_gui_rscn.py compares the two lists). Not offered in 1.10.1 (owner W482): the list
    // is empty, the dropdowns have no rscn option and the Customize Scene tab does not list it; the code stays for
    // the new scene detector R to replace (W481).
    rscnPipelines: [],
    offersRscn(pipeline) {
        return this.rscnPipelines.includes(pipeline);
    },
    // Enable or disable the rscn option of a pass's Scene Detector dropdown for the pipeline the pass now runs. A pass
    // that held rscn and moved to a pipeline without it goes back to that pipeline's own scene detector, with one
    // log-panel line; a saved preset that carries rscn is kept only where the pipeline offers it.
    updateRscnOption(passKey) {
        const select = document.getElementById(`${passKey}-scene`);
        if (!select) return;
        const passState = this.state[passKey];
        const offered = this.offersRscn(passState.pipeline);
        const option = Array.from(select.options).find(o => o.value === 'rscn');
        if (option) option.disabled = !offered;
        if (!offered && passState.sceneDetector === 'rscn') {
            // The row keeps what it shows (a preset's rscn was not taken into it, setSilent); else the pipeline's own.
            const shown = select.value && select.value !== 'rscn' ? select.value : '';
            const fallback = shown || (this.isCrispasrPipeline(passState.pipeline)
                ? this.crispasrDefaultScene(passState.pipeline) : 'semantic');
            passState.sceneDetector = fallback;
            select.value = fallback;
            ConsoleManager.log(
                `${passKey === 'pass1' ? 'Pass 1' : 'Pass 2'}: the R-SCN scene detector is not offered in this ` +
                `version, so ${this.pipelineLabel(passKey)} runs with ${fallback}.`, 'warning');
        }
    },
    // BYOP Faster Whisper XXL (1.10.0, item 5): the model names XXL takes, sent as --passN-model.
    // large-v2 first, the default (owner W24 2; DEFAULT_XXL_MODEL in byop/xxl_runner.py); the
    // list is owner W271 2.
    xxlModels: [
        { value: 'large-v2', label: 'Large V2' },
        { value: 'large-v3', label: 'Large V3' },
        { value: 'large-v3-turbo', label: 'Large V3 Turbo' },
        { value: 'medium', label: 'Medium' }
    ],

    async init() {
        // SYNC: Initialize state from actual HTML form values
        // This handles browser form persistence across page reloads/sessions
        // Without this, checkbox can appear checked but JavaScript state is false

        // Pass 1 state sync
        this.state.pass1.pipeline = document.getElementById('pass1-pipeline').value;
        this.state.pass1.sensitivity = document.getElementById('pass1-sensitivity').value;
        this.state.pass1.sceneDetector = document.getElementById('pass1-scene').value;
        this.state.pass1.speechEnhancer = document.getElementById('pass1-enhancer').value;
        const seg1 = document.getElementById('pass1-segmenter');
        if (seg1.dataset.mode === 'vad-version') {
            this.state.pass1.vadVersion = seg1.value;
        } else {
            this.state.pass1.speechSegmenter = seg1.value;
        }
        this.state.pass1.model = document.getElementById('pass1-model').value;

        // Pass 2 state sync
        this.state.pass2.enabled = document.getElementById('pass2-enabled').checked;
        this.state.pass2.pipeline = document.getElementById('pass2-pipeline').value;
        this.state.pass2.sensitivity = document.getElementById('pass2-sensitivity').value;
        this.state.pass2.sceneDetector = document.getElementById('pass2-scene').value;
        this.state.pass2.speechEnhancer = document.getElementById('pass2-enhancer').value;
        const seg2 = document.getElementById('pass2-segmenter');
        if (seg2.dataset.mode === 'vad-version') {
            this.state.pass2.vadVersion = seg2.value;
        } else {
            this.state.pass2.speechSegmenter = seg2.value;
        }
        this.state.pass2.model = document.getElementById('pass2-model').value;
        // 1.10.2 (owner W596 3): the "For VAD only" tick box of each Speech Enhancer menu (ticked in index.html).
        ['pass1', 'pass2'].forEach(p => {
            const box = document.getElementById(`${p}-enhance-for-vad`);
            if (box) this.state[p].enhanceForVad = box.checked;
        });

        this.state.mergeStrategy = document.getElementById('merge-strategy').value;
        this.state.serialMode = document.getElementById('ensemble-serial').checked;

        // Update isTransformers, isQwen, isAnimeWhisper, isCohere flags based on synced pipeline values.
        // isQwen is the ChronosJAV umbrella flag (any of qwen / anime-whisper / cohere); the
        // specific-backend flags discriminate within the umbrella.
        this.state.pass1.isTransformers = this.state.pass1.pipeline === 'transformers';
        this.state.pass1.isQwen = (this.state.pass1.pipeline === 'qwen' || this.state.pass1.pipeline === 'anime-whisper' || this.state.pass1.pipeline === 'cohere');
        this.state.pass1.isAnimeWhisper = this.state.pass1.pipeline === 'anime-whisper';
        this.state.pass1.isCohere = this.state.pass1.pipeline === 'cohere';
        this.state.pass1.isCrispasr = this.isCrispasrPipeline(this.state.pass1.pipeline);
        this.state.pass1.isXxl = this.state.pass1.pipeline === 'xxl';
        this.state.pass2.isTransformers = this.state.pass2.pipeline === 'transformers';
        this.state.pass2.isQwen = (this.state.pass2.pipeline === 'qwen' || this.state.pass2.pipeline === 'anime-whisper' || this.state.pass2.pipeline === 'cohere');
        this.state.pass2.isAnimeWhisper = this.state.pass2.pipeline === 'anime-whisper';
        this.state.pass2.isCohere = this.state.pass2.pipeline === 'cohere';
        this.state.pass2.isCrispasr = this.isCrispasrPipeline(this.state.pass2.pipeline);
        this.state.pass2.isXxl = this.state.pass2.pipeline === 'xxl';
        // R-SCN (1.10.1): the rscn option follows each pass's pipeline from the start.
        this.updateRscnOption('pass1');
        this.updateRscnOption('pass2');

        // Load persisted BYOP preferences (XXL exe path, extra args)
        try {
            const byopPrefs = await pywebview.api.get_byop_preferences();
            if (byopPrefs) {
                if (byopPrefs.xxl_exe_path) {
                    this.state.xxl.exePath = byopPrefs.xxl_exe_path;
                    const pathInput = document.getElementById('xxl-exe-path');
                    if (pathInput) pathInput.value = byopPrefs.xxl_exe_path;
                }
                if (byopPrefs.xxl_extra_args) {
                    this.state.xxl.extraArgs = byopPrefs.xxl_extra_args;
                    const argsInput = document.getElementById('xxl-extra-args');
                    if (argsInput) argsInput.value = byopPrefs.xxl_extra_args;
                }
            }
        } catch (e) {
            // BYOP preferences not available — first run or backend not ready
        }

        // Swap model options for non-legacy passes.
        // Order matters: more specific ChronosJAV backends (anime-whisper, cohere)
        // must be checked before the isQwen umbrella, because isQwen is true
        // for all of them.
        ['pass1', 'pass2'].forEach(passKey => {
            if (this.state[passKey].isXxl) this.swapModelOptions(passKey, 'xxl');
        });
        if (this.state.pass1.isAnimeWhisper) {
            this.swapModelOptions('pass1', 'anime-whisper');
        } else if (this.state.pass1.isCohere) {
            this.swapModelOptions('pass1', 'cohere');
        } else if (this.state.pass1.isCrispasr) {
            this.swapModelOptions('pass1', this.state.pass1.pipeline);
        } else if (this.state.pass1.isQwen) {
            this.swapModelOptions('pass1', 'qwen');
        }
        if (this.state.pass2.isAnimeWhisper) {
            this.swapModelOptions('pass2', 'anime-whisper');
        } else if (this.state.pass2.isCohere) {
            this.swapModelOptions('pass2', 'cohere');
        } else if (this.state.pass2.isCrispasr) {
            this.swapModelOptions('pass2', this.state.pass2.pipeline);
        } else if (this.state.pass2.isQwen) {
            this.swapModelOptions('pass2', 'qwen');
        }

        // v1.9.3: filter the legacy passes at startup too. The branches above only cover
        // the non-legacy families, so a pass left on a legacy pipeline kept index.html's
        // static option list -- which carries every model, including turbo for Balanced,
        // the pair the compatibility filtering exists to prevent. Nothing rebuilt it until
        // the user touched the pipeline dropdown.
        ['pass1', 'pass2'].forEach(passKey => {
            const s = this.state[passKey];
            const isLegacyFamily = !s.isTransformers && !s.isQwen && !s.isCrispasr && !s.isXxl;
            if (isLegacyFamily) {
                this.swapModelOptions(passKey, 'legacy');
            }
        });

        // Pass 2 enable/disable
        document.getElementById('pass2-enabled').addEventListener('change', (e) => {
            this.state.pass2.enabled = e.target.checked;
            this.updatePass2State();
        });

        // Pipeline selection changes with customization warning
        document.getElementById('pass1-pipeline').addEventListener('change', (e) => {
            this.handlePipelineChange('pass1', e.target.value, e.target);
        });
        document.getElementById('pass1-sensitivity').addEventListener('change', (e) => {
            this.handleSensitivityChange('pass1', e.target.value, e.target);
        });

        document.getElementById('pass2-pipeline').addEventListener('change', (e) => {
            this.handlePipelineChange('pass2', e.target.value, e.target);
        });
        document.getElementById('pass2-sensitivity').addEventListener('change', (e) => {
            this.handleSensitivityChange('pass2', e.target.value, e.target);
        });

        // New dropdown event handlers - Pass 1
        document.getElementById('pass1-scene').addEventListener('change', (e) => {
            // A disabled option (rscn for a pipeline without it, 1.10.1) is not a choice: keep what the pass had.
            const chosen = e.target.options[e.target.selectedIndex];
            if (chosen && chosen.disabled) {
                e.target.value = this.state.pass1.sceneDetector;
                return;
            }
            if (!this.confirmComponentChangeReset('pass1', 'scene')) {
                e.target.value = this.state.pass1.sceneDetector;
                return;
            }
            this.state.pass1.sceneDetector = e.target.value;
        });
        document.getElementById('pass1-enhancer').addEventListener('change', (e) => {
            const selectedOption = e.target.options[e.target.selectedIndex];
            // Block selection of disabled/coming-soon options
            if (selectedOption.disabled || selectedOption.classList.contains('coming-soon')) {
                e.target.value = this.state.pass1.speechEnhancer; // Revert to previous
                return;
            }
            this.state.pass1.speechEnhancer = e.target.value;
            this.clearRemovedEnhancer('pass1');
            this.updateDspPanel('pass1');
            this.updateEnhanceForVadCheckbox('pass1');
        });
        document.getElementById('pass1-enhance-for-vad')?.addEventListener('change', (e) => {
            this.state.pass1.enhanceForVad = e.target.checked;
        });
        document.getElementById('pass1-segmenter').addEventListener('change', (e) => {
            // v1.9.2: on a balanced pass this dropdown selects the built-in VAD's
            // Silero version, not an external segmenter.
            if (e.target.dataset.mode === 'vad-version') {
                this.state.pass1.vadVersion = e.target.value;
            } else {
                if (!this.confirmComponentChangeReset('pass1', 'segmenter')) {
                    e.target.value = this.state.pass1.speechSegmenter;
                    return;
                }
                this.state.pass1.speechSegmenter = e.target.value;
            }
        });
        document.getElementById('pass1-model').addEventListener('change', (e) => {
            this.state.pass1.model = e.target.value;
            this.updateCrispasrStatus('pass1');
        });

        // New dropdown event handlers - Pass 2
        document.getElementById('pass2-scene').addEventListener('change', (e) => {
            // A disabled option (rscn for a pipeline without it, 1.10.1) is not a choice: keep what the pass had.
            const chosen = e.target.options[e.target.selectedIndex];
            if (chosen && chosen.disabled) {
                e.target.value = this.state.pass2.sceneDetector;
                return;
            }
            if (!this.confirmComponentChangeReset('pass2', 'scene')) {
                e.target.value = this.state.pass2.sceneDetector;
                return;
            }
            this.state.pass2.sceneDetector = e.target.value;
        });
        document.getElementById('pass2-enhancer').addEventListener('change', (e) => {
            const selectedOption = e.target.options[e.target.selectedIndex];
            // Block selection of disabled/coming-soon options
            if (selectedOption.disabled || selectedOption.classList.contains('coming-soon')) {
                e.target.value = this.state.pass2.speechEnhancer; // Revert to previous
                return;
            }
            this.state.pass2.speechEnhancer = e.target.value;
            this.clearRemovedEnhancer('pass2');
            this.updateDspPanel('pass2');
            this.updateEnhanceForVadCheckbox('pass2');
        });
        document.getElementById('pass2-enhance-for-vad')?.addEventListener('change', (e) => {
            this.state.pass2.enhanceForVad = e.target.checked;
        });
        document.getElementById('pass2-segmenter').addEventListener('change', (e) => {
            // v1.9.2: on a balanced pass this dropdown selects the built-in VAD's
            // Silero version, not an external segmenter.
            if (e.target.dataset.mode === 'vad-version') {
                this.state.pass2.vadVersion = e.target.value;
            } else {
                if (!this.confirmComponentChangeReset('pass2', 'segmenter')) {
                    e.target.value = this.state.pass2.speechSegmenter;
                    return;
                }
                this.state.pass2.speechSegmenter = e.target.value;
            }
        });

        // BYOP: Browse for XXL executable
        document.getElementById('xxl-browse-btn')?.addEventListener('click', async () => {
            try {
                const result = await pywebview.api.select_xxl_exe();
                if (result.success && result.path) {
                    document.getElementById('xxl-exe-path').value = result.path;
                    this.state.xxl.exePath = result.path;
                    // Persist for future sessions
                    pywebview.api.save_byop_preferences({ xxl_exe_path: result.path });
                }
            } catch (e) {
                ConsoleManager.log(`Failed to browse for XXL: ${e.message}`, 'error');
            }
        });

        // BYOP: Extra args input
        document.getElementById('xxl-extra-args')?.addEventListener('change', (e) => {
            this.state.xxl.extraArgs = e.target.value.trim();
            // Persist for future sessions
            pywebview.api.save_byop_preferences({ xxl_extra_args: this.state.xxl.extraArgs });
        });

        // DSP effects checkbox handlers
        this.initDspCheckboxes();
        document.getElementById('pass2-model').addEventListener('change', (e) => {
            this.state.pass2.model = e.target.value;
            this.updateCrispasrStatus('pass2');
        });

        // Merge strategy
        document.getElementById('merge-strategy').addEventListener('change', (e) => {
            this.state.mergeStrategy = e.target.value;
        });

        // Serial mode (finish each file before starting next)
        document.getElementById('ensemble-serial').addEventListener('change', (e) => {
            this.state.serialMode = e.target.checked;
        });

        // Customize buttons
        document.getElementById('customize-pass1').addEventListener('click', () => this.openCustomize('pass1'));
        document.getElementById('customize-pass2').addEventListener('click', () => this.openCustomize('pass2'));

        // Parameter guide buttons
        document.getElementById('guide-pass1')?.addEventListener('click', () => pywebview.api.open_guide('qwen_guide'));
        document.getElementById('guide-pass2')?.addEventListener('click', () => pywebview.api.open_guide('qwen_guide'));

        // Modal controls
        document.getElementById('customizeModalClose').addEventListener('click', () => this.closeModal());
        document.getElementById('customizeModalApply').addEventListener('click', () => this.applyCustomization());
        document.getElementById('customizeModalOK').addEventListener('click', () => this.okAndClose());
        document.getElementById('customizeModalReset').addEventListener('click', () => this.resetToDefaults());

        // Preset controls
        document.getElementById('presetSaveBtn').addEventListener('click', () => this.saveCurrentAsPreset());
        document.getElementById('presetDeleteBtn').addEventListener('click', () => this.deleteSelectedPreset());
        document.getElementById('presetSelector').addEventListener('change', (e) => {
            const name = e.target.value;
            // Show/hide delete button
            document.getElementById('presetDeleteBtn').style.display = name ? '' : 'none';
            if (name) this.loadPresetIntoModal(name);
        });

        // Modal tab switching
        document.querySelectorAll('.modal-tab').forEach(tab => {
            tab.addEventListener('click', () => this.switchModalTab(tab.dataset.tab));
        });

        // Close modal on overlay click
        document.getElementById('customizeModal').addEventListener('click', (e) => {
            if (e.target.id === 'customizeModal') {
                this.closeModal();
            }
        });

        // Initialize UI state based on synced values
        // v1.9.2: the browser can restore a pass's Pipeline to Balanced across a
        // reload without firing a change event, so the segmenter dropdown is put in
        // the right mode here too, not only in handlePipelineChange.
        this.populateSegmenterOptions('pass1');
        this.populateSegmenterOptions('pass2');
        this.updatePass2State();
        this.updateBadges();
        this.updateRowGreyingState('pass1');
        this.updateRowGreyingState('pass2');
        // 1.10.2 (owner W596 3): the Speech Enhancer menus with their "For VAD only" tick box.
        EnhancerMenu.attach('pass1');
        EnhancerMenu.attach('pass2');
        this.updateEnhanceForVadCheckbox('pass1');
        this.updateEnhanceForVadCheckbox('pass2');
    },

    // The CrispASR pipelines (1.10.0; 1.10.1, owner W401): the keys of crispasrModels, which are
    // CRISPASR_PIPELINES in whisperjav/crispasr/manifest.py.
    isCrispasrPipeline(pipeline) {
        return Object.prototype.hasOwnProperty.call(this.crispasrModels, pipeline);
    },

    CRISPASR_CJK_NOTE: 'Experimental (early release). The GGUF (CrispASR) pipelines need folder names in plain Western letters (ASCII). When your user folder has Chinese, Japanese or Korean characters, WhisperJAV links or copies the model to a plain-named folder (the original stays where it is).',

    // Each CrispASR pipeline's speech segmenter when a pass names none (CRISPASR_DEFAULT_SEGMENTERS,
    // config/segmenter_presets.py; owner W202 3, W344); tests/test_gui_crispasr_pipelines.py compares them.
    crispasrDefaultSegmenter(pipeline) {
        return this.crispasrDefaults[pipeline].segmenter;
    },

    // Each CrispASR pipeline's sensitivity when a pass names none (CRISPASR_DEFAULT_SENSITIVITY,
    // config/segmenter_presets.py; owner W343, W344); tests/test_gui_crispasr_pipelines.py compares them.
    crispasrDefaultSensitivity(pipeline) {
        return this.crispasrDefaults[pipeline].sensitivity;
    },

    // The CrispASR status panel under a pass row (owner W133 2; route B design 12, T16): the model,
    // downloaded or not, and where CrispASR runs, or why it cannot run here. Shown for a pass that
    // runs a CrispASR pipeline, and since 1.10.0 (item 12) for a ChronosJAV pass, whose aligner and
    // timing model run in CrispASR; filled from api.get_crispasr_status /
    // get_chronosjav_crispasr_status, which never download.
    async updateCrispasrStatus(passKey) {
        const passState = this.state[passKey];
        // The CJK folder-name note (owner W203 O14, T24) on the Pipeline dropdown itself while a GGUF
        // pipeline is selected: a tooltip on an <option> inside an open dropdown may not be shown.
        const pipelineSelect = document.getElementById(`${passKey}-pipeline`);
        if (pipelineSelect) pipelineSelect.title = passState.isCrispasr ? this.CRISPASR_CJK_NOTE : '';
        const panel = document.getElementById(`${passKey}-crispasr-status`);
        if (!panel) return;
        const enabled = passKey === 'pass1' || this.state.pass2.enabled;
        if (!(passState.isCrispasr || passState.isQwen) || !enabled) {
            panel.style.display = 'none';
            return;
        }
        const pipeline = passState.pipeline;
        const model = passState.model || '';
        // A CrispASR pass's Timing tab choice (1.10.1): the aligner line follows it; '' = the pipeline's default.
        const wordTimestamps = passState.wordTimestamps || '';
        // A ChronosJAV pass: the aligner and timing model it will use (QwenManager defaults, or the
        // values applied in its Customize window).
        const chronos = passState.isQwen
            ? { ...QwenManager.defaults, ...((passState.customized && passState.params) || {}) }
            : null;
        const key = chronos
            ? [chronos.aligner_backend, chronos.aligner_id, chronos.timing_model, chronos.timestamp_mode].join('|')
            : '';
        try {
            const result = chronos
                ? await pywebview.api.get_chronosjav_crispasr_status(
                    chronos.aligner_backend, chronos.aligner_id, chronos.timing_model, chronos.timestamp_mode)
                : await pywebview.api.get_crispasr_status(pipeline, model, wordTimestamps);
            // The pass may have changed while CrispASR was asked.
            if (passState.pipeline !== pipeline || (passState.model || '') !== model
                || (passState.wordTimestamps || '') !== wordTimestamps
                || !(passState.isCrispasr || passState.isQwen)) return;
            if (chronos) {
                const now = { ...QwenManager.defaults, ...((passState.customized && passState.params) || {}) };
                if ([now.aligner_backend, now.aligner_id, now.timing_model, now.timestamp_mode].join('|') !== key) return;
            }
            if (!result || !result.success || !result.lines.length) {
                panel.style.display = 'none';
                return;
            }
            panel.replaceChildren(...result.lines.map((text) => {
                const line = document.createElement('div');
                line.className = 'crispasr-status-line';
                line.textContent = text;
                return line;
            }));
            panel.classList.toggle('cannot-run', !result.can_run);
            panel.style.display = 'block';
        } catch (error) {
            console.error('CrispASR status:', error);
            panel.style.display = 'none';
        }
    },

    handlePipelineChange(passKey, newValue, selectElement) {
        const passState = this.state[passKey];
        const isTransformers = newValue === 'transformers';
        // ChronosJAV umbrella: any of qwen / anime-whisper / cohere
        const isQwen = (newValue === 'qwen' || newValue === 'anime-whisper' || newValue === 'cohere');
        const isAnimeWhisper = newValue === 'anime-whisper';
        const isCohere = newValue === 'cohere';
        const isXxl = newValue === 'xxl';
        const isCrispasr = this.isCrispasrPipeline(newValue);
        const wasTransformers = passState.isTransformers;
        const wasQwen = passState.isQwen;
        const wasAnimeWhisper = passState.isAnimeWhisper;
        const wasCohere = passState.isCohere;

        // Determine pipeline category for model swapping. Specific ChronosJAV
        // backends (anime-whisper, cohere) take precedence over the qwen umbrella.
        // Each CrispASR pipeline is its own category, named as the pipeline: it has its own models.
        const crispasrType = (pipeline) => this.isCrispasrPipeline(pipeline) ? pipeline : null;
        // XXL (1.10.0, item 5) is its own category too: its Model column lists the models XXL runs.
        const getPipelineType = (isT, isQ, isAW, isC, crispasr, isX) =>
            isX ? 'xxl' : (isT ? 'transformers' : (isAW ? 'anime-whisper' : (isC ? 'cohere' : (crispasr || (isQ ? 'qwen' : 'legacy')))));
        const oldType = getPipelineType(wasTransformers, wasQwen, wasAnimeWhisper, wasCohere, crispasrType(passState.pipeline), passState.isXxl);
        const newType = getPipelineType(isTransformers, isQwen, isAnimeWhisper, isCohere, crispasrType(newValue), isXxl);

        if (passState.customized) {
            // Warn user that custom params will be reset
            if (confirm(I18n.t(`You have custom parameters for ${passKey === 'pass1' ? 'Pass 1' : 'Pass 2'}. Changing the pipeline will reset them. Continue?`))) {
                passState.pipeline = newValue;
                passState.wordTimestamps = null;  // the new pipeline's own default (1.10.1)
                passState.customized = false;
                passState.params = null;
                passState.presetName = null;
                passState.isTransformers = isTransformers;
                passState.isQwen = isQwen;
                passState.isAnimeWhisper = isAnimeWhisper;
                passState.isCohere = isCohere;
                passState.isCrispasr = isCrispasr;
                passState.isXxl = isXxl;
                this.updateBadges();
                this.updateRowGreyingState(passKey);
                this.updateByopPanel();
                // v1.9.3: also re-run for a legacy->legacy change. All four legacy
                // pipelines share the type 'legacy', so the old condition never
                // refiltered the model list when moving between them (Balanced and
                // Fidelity run different engines and allow different models).
                if (oldType !== newType || newType === 'legacy') {
                    this.swapModelOptions(passKey, newType);
                }
                this.applyPipelinePresets(passKey, newType);
                this.updateRscnOption(passKey);
            } else {
                // Revert selection
                selectElement.value = passState.pipeline;
            }
        } else {
            passState.pipeline = newValue;
            passState.wordTimestamps = null;  // the new pipeline's own default (1.10.1)
            passState.presetName = null;
            passState.isTransformers = isTransformers;
            passState.isQwen = isQwen;
            passState.isAnimeWhisper = isAnimeWhisper;
            passState.isCohere = isCohere;
            passState.isCrispasr = isCrispasr;
            passState.isXxl = isXxl;
            this.updateRowGreyingState(passKey);
            this.updateByopPanel();
            // v1.9.3: see the note above -- legacy->legacy must refilter too.
            if (oldType !== newType || newType === 'legacy') {
                this.swapModelOptions(passKey, newType);
            }
            this.applyPipelinePresets(passKey, newType);
            this.updateRscnOption(passKey);
            this.updateBadges();
        }
    },

    // v1.9.2 (S7/S8): the Silero builds the balanced pipeline's BUILT-IN VAD can run.
    // Order and default come from whisperjav/modules/silero_vad_adapter.py.
    // Labels must match VAD_VERSION_LABELS in whisperjav/modules/silero_vad_adapter.py.
    vadVersionOptions: [
        { value: '3.1', label: 'Internal FW Silero VAD 3.1' },
        { value: '4.0', label: 'Internal FW Silero VAD 4.0 (default)' },
        { value: '6.2', label: 'Internal FW Silero VAD 6.2 (latest)' },
    ],
    defaultVadVersion: '4.0',

    // The external-segmenter option list, captured from index.html the first time a
    // dropdown is swapped, so the markup stays the single source for that list.
    _externalSegmenterHTML: {},

    /**
     * Rebuild a pass's Speech Segmenter dropdown for the pipeline it now runs.
     *
     * v1.9.2 (S2/S9/S9.1): the balanced pipeline has NO external speech segmenter.
     * It runs faster-whisper's built-in VAD, so for a balanced pass this dropdown
     * becomes the VAD *version* selector -- Silero 3.1, 4.0 (default), 6.2 and
     * nothing else. Every other pipeline gets the external list back unchanged.
     * `dataset.mode` tells the change handler, the DOM sync and the availability
     * check which of the two things the select currently means.
     */
    populateSegmenterOptions(passKey) {
        const select = document.getElementById(`${passKey}-segmenter`);
        if (!select) return;
        if (this._externalSegmenterHTML[passKey] === undefined) {
            this._externalSegmenterHTML[passKey] = I18n.englishHTML(select);  // 1.10.0 (item 6)
        }
        const passState = this.state[passKey];
        const isBalanced = passState.pipeline === 'balanced';

        if (isBalanced) {
            if (select.dataset.mode !== 'vad-version') {
                select.innerHTML = this.vadVersionOptions.map(o =>
                    `<option value="${o.value}">${o.label}</option>`).join('');
                select.dataset.mode = 'vad-version';
            }
            const version = passState.vadVersion || this.defaultVadVersion;
            passState.vadVersion = version;
            select.value = version;
            select.title = 'Which version of the internal FW Silero VAD to use. '
                + 'Balanced has no external speech segmenter since v1.9.2.';
            // Keep the backend name consistent for everything that still reads it
            // (Customize > Segmenter tab, get_pipeline_defaults, saved presets).
            passState.speechSegmenter = 'faster-whisper';
        } else if (select.dataset.mode === 'vad-version') {
            select.innerHTML = this._externalSegmenterHTML[passKey];
            delete select.dataset.mode;
            select.title = '';
            // Availability marking was applied to the options we just replaced.
            this.updateSegmenterAvailability();
        }
    },

    // Set scene detector, segmenter, and sensitivity to appropriate defaults for the pipeline type
    applyPipelinePresets(passKey, pipelineType) {
        // v1.9.2: put the right OPTION LIST in the segmenter dropdown before anything
        // below assigns a value to it -- balanced gets the Silero VAD versions,
        // everything else gets the external segmenters back.
        this.populateSegmenterOptions(passKey);

        const sceneSelect = document.getElementById(`${passKey}-scene`);
        const segmenterSelect = document.getElementById(`${passKey}-segmenter`);
        const sensitivitySelect = document.getElementById(`${passKey}-sensitivity`);

        // The CrispASR pipelines (1.10.0): the same defaults as the command line. The speech
        // segmenter and sensitivity are each pipeline's own when a pass names none
        // (CRISPASR_DEFAULT_SEGMENTERS, CRISPASR_DEFAULT_SENSITIVITY, config/segmenter_presets.py:
        // TEN VAD at aggressive for Parakeet, FireRedVAD at balanced for Cohere, owner W343, W344);
        // the scene detector starts at the pipeline's own (semantic, owner W214 2; MOSS-CrispASR semantic too,
        // W482: crispasrDefaultScene), and the user may choose another (design 22.9.1).
        if (this.isCrispasrPipeline(pipelineType)) {
            const segmenter = this.crispasrDefaultSegmenter(pipelineType);
            const sensitivity = this.crispasrDefaultSensitivity(pipelineType);
            const scene = this.crispasrDefaultScene(pipelineType);
            sceneSelect.value = scene;
            segmenterSelect.value = segmenter;
            sensitivitySelect.value = sensitivity;
            this.state[passKey].sceneDetector = scene;
            this.state[passKey].speechSegmenter = segmenter;
            this.state[passKey].sensitivity = sensitivity;
            return;
        }

        // v1.8.13: WhisperSeg is the system-wide segmenter default, and most branches
        // below set it as the per-pipeline preset. Two do not: a Balanced pass has no
        // external segmenter at all (v1.9.2), and Fidelity uses FireRedVAD
        // (2026-09-12). Users can override via the dropdown (e.g. switch to
        // silero-v3.1 for non-JA audio).
        if (pipelineType === 'anime-whisper') {
            // v1.9.0: pass 1 anime-whisper defaults to aggressive — the tuned
            // WhisperSeg row (wide-net capture).
            // v1.9.5 (owner, 2026-10-12): pass 2 anime-whisper is TEN VAD at
            // aggressive (ENSEMBLE_PASS_DEFAULTS, config/segmenter_presets.py).
            const animeSensitivity = 'aggressive';
            const animeSegmenter = passKey === 'pass2' ? 'ten' : 'whisperseg';
            sceneSelect.value = 'semantic';
            segmenterSelect.value = animeSegmenter;
            sensitivitySelect.value = animeSensitivity;
            this.state[passKey].sceneDetector = 'semantic';
            this.state[passKey].speechSegmenter = animeSegmenter;
            this.state[passKey].sensitivity = animeSensitivity;
            this.state[passKey].framer = 'vad-grouped';
        } else if (pipelineType === 'cohere') {
            // Cohere prefers long contiguous segments — same defaults as
            // anime-whisper / qwen (semantic + whisperseg + balanced sensitivity),
            // but with full-scene framer to give the model larger context.
            sceneSelect.value = 'semantic';
            segmenterSelect.value = 'whisperseg';
            sensitivitySelect.value = 'balanced';
            this.state[passKey].sceneDetector = 'semantic';
            this.state[passKey].speechSegmenter = 'whisperseg';
            this.state[passKey].sensitivity = 'balanced';
            this.state[passKey].framer = 'vad-grouped';
        } else if (pipelineType === 'qwen') {
            // v1.9.0: qwen on pass 2 pairs with TEN VAD at balanced.
            // v1.9.5 (owner, 2026-10-12): pass 1 qwen is FireRedVAD at aggressive
            // (ENSEMBLE_PASS_DEFAULTS, config/segmenter_presets.py).
            const qwenSegmenter = passKey === 'pass2' ? 'ten' : 'firered-vad';
            const qwenSensitivity = passKey === 'pass2' ? 'balanced' : 'aggressive';
            sceneSelect.value = 'semantic';
            segmenterSelect.value = qwenSegmenter;
            sensitivitySelect.value = qwenSensitivity;
            this.state[passKey].sceneDetector = 'semantic';
            this.state[passKey].speechSegmenter = qwenSegmenter;
            this.state[passKey].sensitivity = qwenSensitivity;
            this.state[passKey].framer = 'vad-grouped';
        } else {
            // Whisper-based pipeline defaults (balanced, faster, fast, fidelity)
            const pipeline = this.state[passKey].pipeline;
            if (pipeline === 'balanced') {
                // Balanced defaults to faster-whisper's built-in VAD (fastest; one
                // transcribe call per scene), the same default as main.py and the
                // ensemble pass worker. Picking a WhisperJAV segmenter instead
                // auto-applies the fine-grained grouping (handled in main.py).
                // v1.9.2: scene detection is SEMANTIC, like every other pipeline and
                // like DEFAULT_SCENE_DETECTOR on the CLI. This branch used to force
                // auditok, which silently overrode the new default the moment a user
                // picked Balanced in the Ensemble tab.
                // v1.9.2 (S2/S9): balanced offers no external segmenter. The
                // dropdown becomes the Silero VERSION selector, default 4.0
                // (S8; 4.0 since 2026-09-12, was 3.1).
                sceneSelect.value = 'semantic';
                this.state[passKey].sceneDetector = 'semantic';
                this.state[passKey].speechSegmenter = 'faster-whisper';
                this.populateSegmenterOptions(passKey);
            } else if (pipeline === 'fidelity') {
                // Owner, 2026-09-12: fidelity's default speech segmenter is
                // FireRedVAD (was whisperseg since v1.8.13). Same default as
                // `--mode fidelity` and an --ensemble fidelity pass -- keep in step
                // with FIDELITY_DEFAULT_SEGMENTER in
                // whisperjav/config/segmenter_presets.py. The option itself is in
                // index.html for both passes.
                sceneSelect.value = 'semantic';
                segmenterSelect.value = 'firered-vad';
                this.state[passKey].sceneDetector = 'semantic';
                this.state[passKey].speechSegmenter = 'firered-vad';
            } else {
                // faster, fast — runtime has vad=none per LEGACY_PIPELINES, but
                // dropdown still gets the system-wide default for UI consistency
                sceneSelect.value = 'semantic';
                segmenterSelect.value = 'whisperseg';
                this.state[passKey].sceneDetector = 'semantic';
                this.state[passKey].speechSegmenter = 'whisperseg';
            }
            sensitivitySelect.value = 'aggressive';
            this.state[passKey].sensitivity = 'aggressive';
        }
    },

    // v1.9.3: the name of a pipeline as the user sees it in the row ("Balanced"), not the
    // internal id ("balanced"). Console messages are read by users, so they get the label.
    pipelineLabel(passKey) {
        const select = document.getElementById(`${passKey}-pipeline`);
        const option = select && select.options[select.selectedIndex];
        // 1.10.0 (item 6): the English name, also when the window shows Chinese.
        return (option && I18n.englishText(option).trim()) || this.state[passKey].pipeline;
    },

    // Swap model dropdown options based on pipeline type
    // pipelineType: 'legacy' | 'transformers' | 'qwen' | 'anime-whisper' | 'cohere' |
    //               a CrispASR pipeline (isCrispasrPipeline) | 'xxl'
    swapModelOptions(passKey, pipelineType) {
        const modelSelect = document.getElementById(`${passKey}-model`);
        let models;
        // true only when a legacy pipeline's compatibility list actually narrowed the
        // choice -- switching to another family (qwen, transformers, ...) swaps the list
        // wholesale and is not a "dropped selection" worth reporting.
        let narrowedByPipeline = false;

        if (this.isCrispasrPipeline(pipelineType)) {
            models = this.crispasrModels[pipelineType];
        } else switch (pipelineType) {
            case 'transformers':
                models = this.transformersModels;
                break;
            case 'anime-whisper':
                models = this.animeWhisperModels;
                break;
            case 'cohere':
                models = this.cohereModels;
                break;
            case 'qwen':
                models = this.qwenModels;
                break;
            case 'xxl':
                models = this.xxlModels;
                break;
            default: {
                // v1.9.3: the row now honours the same per-pipeline compatibility the
                // Customize modal uses. 'legacy' covers four pipelines on two different
                // engines, and the unfiltered list offered every model to all of them --
                // so Balanced could be set to 'turbo' (faster-whisper has none) and
                // Fidelity to the CT2 model (OpenAI Whisper cannot load it). Nothing
                // validates the pair downstream: main.py and pass_worker.py have no such
                // guard, so the row was the only thing that could prevent it.
                const pipeline = this.state[passKey].pipeline;
                const allowed = this.pipelineModelCompatibility[pipeline];
                if (allowed) {
                    models = this.legacyModels.filter(m => allowed.includes(m.value));
                    narrowedByPipeline = true;
                } else {
                    models = this.legacyModels;
                }
                break;
            }
        }

        // Keep the current model if the new pipeline can still run it. Previously this
        // always reset to the first option, which silently discarded a deliberate choice
        // whenever the list was rebuilt.
        // A compatibility list that shares no value with legacyModels would leave this
        // empty and throw inside a change handler, half-updating the row. Not reachable
        // today (every compatibility list shares a value with legacyModels),
        // but fall back to the unfiltered list rather than crash.
        if (!models.length) {
            ConsoleManager.log(
                `Pass ${passKey === 'pass1' ? '1' : '2'}: no model is listed as working ` +
                `with ${this.pipelineLabel(passKey)}, so all models are being shown.`, 'warn');
            models = this.legacyModels;
            narrowedByPipeline = false;
        }

        const previous = this.state[passKey].model;
        const previousLabel = (this.legacyModels.find(m => m.value === previous) || {}).label || previous;
        const kept = models.some(m => m.value === previous) ? previous : null;
        const chosen = kept || models[0].value;

        // Clear existing options
        modelSelect.innerHTML = '';

        // Add new options
        models.forEach(model => {
            const option = document.createElement('option');
            option.value = model.value;
            option.textContent = model.label;
            if (model.value === chosen) option.selected = true;
            modelSelect.appendChild(option);
        });

        modelSelect.value = chosen;
        this.state[passKey].model = chosen;

        // Say so when a selection was dropped, rather than changing it silently
        // (owner's decision, 2026-09-16). Only when a real previous choice was lost --
        // not on the first build, and not when switching to an unrelated pipeline family
        // whose model list never contained it.
        if (!kept && previous && narrowedByPipeline
                && this.legacyModels.some(m => m.value === previous)) {
            const chosenLabel = (models.find(m => m.value === chosen) || {}).label || chosen;
            ConsoleManager.log(
                `Pass ${passKey === 'pass1' ? '1' : '2'}: ${this.pipelineLabel(passKey)} ` +
                `cannot use "${previousLabel}", so "${chosenLabel}" has been selected ` +
                `instead.`, 'warn');
        }
    },

    // Update row greying based on pipeline type
    // - XXL (BYOP): Disable every control but the Model column (external tool, no WhisperJAV
    //   config applies; the model it runs is chosen here since 1.10.0, #449)
    // - Transformers: Disable sensitivity AND segmenter (uses HF internal chunking)
    // - Qwen: Disable sensitivity only, KEEP segmenter (uses post-ASR VAD filter)
    // - Legacy: Enable both
    updateRowGreyingState(passKey) {
        const passState = this.state[passKey];
        const sensitivitySelect = document.getElementById(`${passKey}-sensitivity`);
        const segmenterSelect = document.getElementById(`${passKey}-segmenter`);

        // Check if pass2 is disabled (controls should be disabled regardless of pipeline)
        const isPass2Disabled = passKey === 'pass2' && !this.state.pass2.enabled;

        // XXL (BYOP): Disable all pipeline controls — external tool handles everything
        if (passState.isXxl) {
            const xxlTitle = 'Not applicable — XXL Faster Whisper uses its own settings';
            sensitivitySelect.disabled = true;
            sensitivitySelect.title = xxlTitle;
            segmenterSelect.disabled = true;
            segmenterSelect.title = xxlTitle;

            const sceneSelect = document.getElementById(`${passKey}-scene`);
            const enhancerSelect = document.getElementById(`${passKey}-enhancer`);
            const modelSelect = document.getElementById(`${passKey}-model`);
            const customizeBtn = document.getElementById(`customize-${passKey}`);
            if (sceneSelect) { sceneSelect.disabled = true; sceneSelect.title = xxlTitle; }
            if (enhancerSelect) { enhancerSelect.disabled = true; enhancerSelect.title = xxlTitle; }
            // The model XXL runs reaches XXL as --passN-model (1.10.0, item 5, #449).
            // Text G1, approved by the owner as drafted (W275).
            if (modelSelect) {
                modelSelect.disabled = isPass2Disabled;
                modelSelect.title = 'The Whisper model XXL runs. XXL downloads it the first time it is used.';
            }
            if (customizeBtn) { customizeBtn.disabled = true; customizeBtn.title = xxlTitle; }

            // Hide guide button and DSP panel
            const guideBtn = document.getElementById(`guide-${passKey}`);
            if (guideBtn) guideBtn.style.display = 'none';
            this.updateDspPanel(passKey);
            this.updateCrispasrStatus(passKey);
            return;
        }

        // A CrispASR pipeline (1.10.0) uses the model, the speech segmenter, the sensitivity (which
        // picks the segmenter's preset, design 4.5), the source language, and since design 22.9.1
        // (owner W212 D3, W214 2, W232 8) the scene detector (semantic by default), the speech
        // enhancer, Enhance for VAD only and Customize (Segmenter, Enhancer, Scene tabs). Nothing is
        // greyed: "None" as the speech segmenter sends each scene to the model whole (owner W457, W458).
        const noneSegmenter = segmenterSelect.querySelector('option[value="none"]');
        if (noneSegmenter) noneSegmenter.disabled = false;
        if (passState.isCrispasr) {
            sensitivitySelect.disabled = isPass2Disabled;
            sensitivitySelect.title = 'Picks the speech segmenter\'s preset: the detection threshold and related settings';
            segmenterSelect.disabled = isPass2Disabled;
            segmenterSelect.title = '';

            const sceneSelect = document.getElementById(`${passKey}-scene`);
            const enhancerSelect = document.getElementById(`${passKey}-enhancer`);
            const modelSelect = document.getElementById(`${passKey}-model`);
            const customizeBtn = document.getElementById(`customize-${passKey}`);
            if (sceneSelect) { sceneSelect.disabled = isPass2Disabled; sceneSelect.title = ''; }
            if (enhancerSelect) { enhancerSelect.disabled = isPass2Disabled; enhancerSelect.title = ''; }
            if (modelSelect) { modelSelect.disabled = isPass2Disabled; modelSelect.title = ''; }
            if (customizeBtn) { customizeBtn.disabled = isPass2Disabled; customizeBtn.title = ''; }

            const guideBtn = document.getElementById(`guide-${passKey}`);
            if (guideBtn) guideBtn.style.display = 'none';
            this.updateDspPanel(passKey);
            this.updateCrispasrStatus(passKey);
            return;
        }

        // Re-enable controls that XXL may have disabled (scene, enhancer, model, customize)
        const sceneSelect = document.getElementById(`${passKey}-scene`);
        const enhancerSelect = document.getElementById(`${passKey}-enhancer`);
        const modelSelect = document.getElementById(`${passKey}-model`);
        const customizeBtn = document.getElementById(`customize-${passKey}`);
        if (sceneSelect) { sceneSelect.disabled = isPass2Disabled; sceneSelect.title = ''; }
        if (enhancerSelect) { enhancerSelect.disabled = isPass2Disabled; enhancerSelect.title = ''; }
        if (modelSelect) { modelSelect.disabled = isPass2Disabled; modelSelect.title = ''; }
        if (customizeBtn) { customizeBtn.disabled = isPass2Disabled; customizeBtn.title = ''; }

        // Sensitivity: Disabled only for Transformers (Qwen now uses sensitivity presets)
        const disableSensitivity = passState.isTransformers;

        // Segmenter: Only disabled for Transformers (uses HF internal chunking)
        // Qwen DOES use segmenter as a post-ASR VAD filter (--qwen-segmenter)
        const disableSegmenter = passState.isTransformers;

        if (disableSensitivity) {
            sensitivitySelect.disabled = true;
            sensitivitySelect.title = 'Sensitivity not applicable for Transformers mode';

            // Set sensitivity to 'none' for visual clarity (if option exists)
            if (sensitivitySelect.querySelector('option[value="none"]')) {
                sensitivitySelect.value = 'none';
                passState.sensitivity = 'none';
            }
        } else {
            // Re-enable sensitivity (unless pass2 is disabled)
            sensitivitySelect.style.display = '';
            sensitivitySelect.disabled = isPass2Disabled;
            sensitivitySelect.title = passState.isQwen
                ? `Segmenter sensitivity preset for ${passState.isAnimeWhisper ? 'Anime-Whisper' : (passState.isCohere ? 'Cohere-Transcribe' : 'Qwen3-ASR')}`
                : '';
        }

        if (disableSegmenter) {
            segmenterSelect.disabled = true;
            segmenterSelect.title = 'Transformers uses HF internal chunking';

            // Set segmenter to 'none' for visual clarity (if option exists)
            if (segmenterSelect.querySelector('option[value="none"]')) {
                segmenterSelect.value = 'none';
                passState.speechSegmenter = 'none';
            }
        } else {
            // Re-enable segmenter (unless pass2 is disabled)
            // Note: Qwen uses segmenter as post-ASR VAD filter
            segmenterSelect.disabled = isPass2Disabled;
            if (segmenterSelect.dataset.mode === 'vad-version') {
                segmenterSelect.title = 'Which version of the internal FW Silero VAD to use. '
                    + 'Balanced has no external speech segmenter since v1.9.2.';
            } else {
                segmenterSelect.title = passState.isQwen ? `Post-ASR VAD filter for ${passState.isAnimeWhisper ? 'Anime-Whisper' : (passState.isCohere ? 'Cohere-Transcribe' : 'Qwen3-ASR')}` : '';
            }
        }

        // Parameter guide button: visible only for Qwen pipelines
        const guideBtn = document.getElementById(`guide-${passKey}`);
        if (guideBtn) guideBtn.style.display = passState.isQwen ? '' : 'none';

        // The two branches above (XXL, CrispASR) refresh the enhancer-dependent
        // panels before returning; this ordinary path did not, so on a fresh
        // window Pass 1's DSP panel and both passes' "Enhance for VAD only" row
        // kept whatever the markup said until something was clicked. This runs at
        // start-up, on a pipeline change and after a preset is loaded.
        this.updateDspPanel(passKey);
        this.updateCrispasrStatus(passKey);
    },

    // 1.10.2 (known fault K2 of 1.10.1): Customize values are set for one speech segmenter and one scene detector.
    // When either changes after Apply, the saved values are reset -- after asking -- as a pipeline or sensitivity
    // change already does; before, the new one ran with the earlier one's values (e.g. TEN with FireRedVAD's
    // threshold). Returns false when the user keeps the custom values (the caller then puts the dropdown back).
    confirmComponentChangeReset(passKey, component) {
        const passState = this.state[passKey];
        if (!passState.customized) return true;
        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        const text = component === 'scene'
            ? `You have custom parameters for ${passLabel}. Changing the scene detector will reset them. Continue?`
            : `You have custom parameters for ${passLabel}. Changing the speech segmenter will reset them. Continue?`;
        if (!confirm(I18n.t(text))) return false;
        passState.customized = false;
        passState.params = null;
        passState.presetName = null;
        this.updateBadges();
        return true;
    },

    handleSensitivityChange(passKey, newValue, selectElement) {
        const passState = this.state[passKey];

        if (passState.customized) {
            // Warn user that custom params will be reset
            if (confirm(I18n.t(`You have custom parameters for ${passKey === 'pass1' ? 'Pass 1' : 'Pass 2'}. Changing the sensitivity will reset them. Continue?`))) {
                passState.sensitivity = newValue;
                passState.customized = false;
                passState.params = null;
                passState.presetName = null;
                this.updateBadges();
            } else {
                // Revert selection
                selectElement.value = passState.sensitivity;
            }
        } else {
            passState.sensitivity = newValue;
        }
    },

    updatePass2State() {
        const enabled = this.state.pass2.enabled;
        const pass2Row = document.getElementById('pass2-row');
        const mergeRow = document.getElementById('merge-row');

        // Enable/disable all pass 2 controls
        document.getElementById('pass2-pipeline').disabled = !enabled;
        document.getElementById('pass2-scene').disabled = !enabled;
        document.getElementById('pass2-enhancer').disabled = !enabled;
        document.getElementById('pass2-model').disabled = !enabled;
        document.getElementById('customize-pass2').disabled = !enabled;
        document.getElementById('merge-strategy').disabled = !enabled;

        // Sensitivity and Segmenter handled by updateRowGreyingState (may be additionally disabled for Transformers)
        if (!enabled) {
            document.getElementById('pass2-sensitivity').disabled = true;
            document.getElementById('pass2-segmenter').disabled = true;
        }

        // Visual feedback - grey out entire row
        if (enabled) {
            pass2Row.classList.remove('disabled');
            mergeRow.classList.remove('disabled');
            // Re-apply pipeline-specific greying
            this.updateRowGreyingState('pass2');
        } else {
            pass2Row.classList.add('disabled');
            mergeRow.classList.add('disabled');
        }

        // Update DSP and BYOP panel visibility for Pass 2
        this.updateDspPanel('pass2');
        this.updateByopPanel();
    },

    // 1.10.2 (owner W603): a speech enhancer value the Speech Enhancer menu does not offer -- see removedEnhancer above.
    // None and an empty value are not a choice of enhancer and are never marked.
    isRemovedEnhancer(value) {
        const wanted = String(value ?? '').trim();
        if (!wanted || wanted === 'none') return false;
        const select = document.getElementById('pass1-enhancer');
        if (!select) return false;
        return !Array.from(select.options).some(o => o.value === wanted && !o.dataset.removedEnhancer);
    },

    markRemovedEnhancer(passKey, value) {
        this.removedEnhancer[passKey] = value;
        const select = document.getElementById(`${passKey}-enhancer`);
        if (!select) return;
        // The list shows the removed name in a disabled entry while the mark stands.
        // Without it the list would show an ordinary entry (None), and choosing the
        // entry already shown fires no change event, so the mark could not be cleared.
        let marker = select.querySelector('option[data-removed-enhancer]');
        if (!marker) {
            marker = document.createElement('option');
            marker.value = '';
            marker.disabled = true;
            marker.dataset.removedEnhancer = '1';
            select.insertBefore(marker, select.firstChild);
        }
        // The name as saved, without what follows a colon ("zipenhancer:onnx" -> "zipenhancer").
        const name = String(value).split(':')[0].trim();
        marker.textContent = `${name} (no longer offered)`;
        marker.selected = true;
        this.updateDspPanel(passKey);
    },

    clearRemovedEnhancer(passKey) {
        this.removedEnhancer[passKey] = null;
        const marker = document.getElementById(`${passKey}-enhancer`)
            ?.querySelector('option[data-removed-enhancer]');
        if (marker) marker.remove();
    },

    // The passes that will run with a removed enhancer still marked. A pass whose
    // enhancer list does not apply (pass 2 off, XXL) is not counted: its list cannot be
    // used, so the user could not clear the mark. A CrispASR pass uses its enhancer
    // since design 22.9.1, so it counts.
    passesWithRemovedEnhancer() {
        return ['pass1', 'pass2'].filter(k => this.removedEnhancer[k]
            && (k === 'pass1' || this.state.pass2.enabled)
            && !this.state[k].isXxl);
    },

    // DSP Effects Panel Management
    updateDspPanel(passId) {
        const panel = document.getElementById(`${passId}-dsp-panel`);
        const enhancer = document.getElementById(`${passId}-enhancer`).value;
        const isEnabled = passId === 'pass1' || this.state.pass2.enabled;

        if (panel) {
            // Show panel only when FFmpeg DSP is selected and pass is enabled
            // Also hide when XXL is selected (external tool, no DSP) -- in either pass
            const isXxl = !!this.state[passId]?.isXxl;
            if (enhancer === 'ffmpeg-dsp' && isEnabled && !isXxl) {
                panel.style.display = 'block';
            } else {
                panel.style.display = 'none';
            }
        }

        // "Enhance for VAD only" depends on exactly the same thing this does --
        // which enhancer the pass has selected -- so it is refreshed here rather
        // than only from the enhancer dropdown's change handler. Before v1.9.3 it
        // was refreshed nowhere else, so a pass that already had an enhancer when
        // the window opened, or that got one from a preset, kept the checkbox
        // hidden until the user re-picked the enhancer by hand.
        this.updateEnhanceForVadCheckbox(passId);
    },

    // Enhance-for-VAD: where the "For VAD only" tick box of the Speech Enhancer menu applies.
    // 1.10.2 (owner W596 3): ticked by default; the menu (EnhancerMenu) shows it under a divider, so the old
    // row under the menu is never shown; its tick box carries the value.
    updateEnhanceForVadCheckbox(passId) {
        const row = document.getElementById(`${passId}-enhance-vad-row`);
        if (!row) return;
        const isEnabled = passId === 'pass1' || this.state.pass2.enabled;
        const isXxl = !!this.state[passId]?.isXxl;
        // Owner, 2026-09-17: "balanced shall not have the VAD only enhancement."
        // Balanced detects speech inside faster-whisper's own call, on the audio
        // it recognises, so there is no second track to feed. Offering the box
        // there would promise something the pipeline cannot do. Transformers runs
        // no separate speech segmenter either. The value is kept, not cleared: the
        // GUI sends no flag for these pipelines (api.py ONE_TRACK_PIPELINES), and a
        // pass switched back to another pipeline keeps the user's choice.
        const isBalanced = this.state[passId]?.pipeline === 'balanced';
        const isTransformers = !!this.state[passId]?.isTransformers;
        // 1.10.2 (step 7 review): fast and faster run no speech enhancer and no separate speech segmenter, and the
        // GUI sends no flag for them either (api.py ONE_TRACK_PIPELINES); the tick box is not offered there.
        const isFastOrFaster = ['fast', 'faster'].includes(this.state[passId]?.pipeline);
        row.style.display = 'none';
        row.dataset.applicable = (isEnabled && !isXxl && !isBalanced && !isTransformers && !isFastOrFaster)
            ? '1' : '0';
        // The tick box and the stored value are two separate things, and until
        // now only the balanced rule above ever wrote the box. Anything else
        // that set the value -- ticking it inside the Customize window, or
        // loading a preset saved with it on -- left the row showing unticked
        // while the run still sent the flag: the user saw "off" and got the
        // dual track. Repainting the row now always shows what will run.
        const box = document.getElementById(`${passId}-enhance-for-vad`);
        if (box) box.checked = !!this.state[passId]?.enhanceForVad;
    },

    // BYOP Settings Panel Management
    updateByopPanel() {
        const panel = document.getElementById('byop-settings-panel');
        if (!panel) return;

        // Shown when either pass is XXL (pass 1 since 1.10.0, item 5); one panel for both.
        const showByop = this.state.pass1.isXxl || (this.state.pass2.enabled && this.state.pass2.isXxl);
        panel.style.display = showByop ? 'block' : 'none';

        // Sync input fields from state
        if (showByop) {
            const pathInput = document.getElementById('xxl-exe-path');
            const argsInput = document.getElementById('xxl-extra-args');
            if (pathInput && !pathInput.value && this.state.xxl.exePath) {
                pathInput.value = this.state.xxl.exePath;
            }
            if (argsInput && !argsInput.value && this.state.xxl.extraArgs) {
                argsInput.value = this.state.xxl.extraArgs;
            }
        }
    },

    initDspCheckboxes() {
        // Initialize event listeners for DSP effect checkboxes
        ['pass1', 'pass2'].forEach(passId => {
            const checkboxes = document.querySelectorAll(`input[name="${passId}-dsp"]`);
            checkboxes.forEach(checkbox => {
                checkbox.addEventListener('change', () => {
                    this.updateDspEffectsState(passId);
                });
            });
        });

        // Sync initial state from DOM (in case of browser form persistence)
        this.updateDspEffectsState('pass1');
        this.updateDspEffectsState('pass2');
    },

    updateDspEffectsState(passId) {
        const checkboxes = document.querySelectorAll(`input[name="${passId}-dsp"]:checked`);
        const effects = Array.from(checkboxes).map(cb => cb.value);

        // Update state
        this.state[passId].dspEffects = effects.length > 0 ? effects : ['loudnorm']; // Default to loudnorm if none selected
    },

    getDspEffectsString(passId) {
        // Get comma-separated string of selected DSP effects for CLI
        const effects = this.state[passId].dspEffects;
        return effects.join(',');
    },

    updateBadges() {
        const updateBadge = (passKey) => {
            const badge = document.getElementById(`${passKey}-badge`);
            const btn = document.getElementById(`customize-${passKey}`);
            const passState = this.state[passKey];
            if (!badge) return;
            // 1.10.0 (item 6): a preset's name is the user's own text, never translated.
            badge.toggleAttribute('data-i18n-skip', !!passState.presetName);

            if (passState.presetName) {
                // Preset loaded — show truncated name
                const name = passState.presetName;
                badge.textContent = name.length > 15 ? name.slice(0, 15) + '\u2026' : name;
                badge.className = 'pass-badge preset';
                badge.title = name;
            } else if (passState.customized) {
                badge.textContent = 'Custom';
                badge.className = 'pass-badge custom';
                badge.title = '';
            } else {
                badge.textContent = 'Default';
                badge.className = 'pass-badge default';
                badge.title = '';
            }

            if (btn) {
                btn.textContent = (passState.presetName || passState.customized)
                    ? 'Edit Parameters' : 'Customize Parameters';
            }
        };

        updateBadge('pass1');
        updateBadge('pass2');
    },

    async loadComponents() {
        // Placeholder for future dynamic loading
    },

    // Parameter categorization for tabs - complete mapping
    paramCategories: {
        transcriber: [
            'temperature', 'compression_ratio_threshold', 'logprob_threshold',
            'logprob_margin', 'no_speech_threshold', 'drop_nonverbal_vocals',
            'post_model_filter_enabled',
            'condition_on_previous_text', 'initial_prompt', 'word_timestamps',
            'prepend_punctuations', 'append_punctuations', 'clip_timestamps',
            'hallucination_silence_threshold'
        ],
        decoder: [
            'task', 'language', 'best_of', 'beam_size', 'patience',
            'length_penalty', 'prefix', 'suppress_tokens', 'suppress_blank',
            'without_timestamps', 'max_initial_timestamp'
        ],
        vad: [
            'threshold', 'min_speech_duration_ms',
            'max_speech_duration_s', 'min_silence_duration_ms', 'speech_pad_ms'
        ]
        // Engine options = everything else (varies by pipeline backend)
    },

    // Parameter metadata with proper constraints for sliders
    // AUDIT FIX: Ranges aligned with backend Pydantic Field constraints
    parameterMetadata: {
        // === Transcriber parameters ===
        logprob_threshold: { type: 'float', ge: -5.0, le: 0.0, step: 0.05 },          // H4 fix: step 0.1→0.05 to reach balanced default -0.75
        logprob_margin: { type: 'float', ge: 0.0, le: 5.0, step: 0.1 },               // Fixed: was 1.0, backend allows 5.0
        no_speech_threshold: { type: 'float', ge: 0.0, le: 1.0, step: 0.01 },
        compression_ratio_threshold: { type: 'float', ge: 1.0, le: 5.0, step: 0.1 }, // Fixed: was 0.0-10.0, backend is 1.0-5.0
        temperature: { type: 'float', ge: 0.0, le: 1.0, step: 0.01, isArrayAllowed: true },  // Note: can be array
        hallucination_silence_threshold: { type: 'float', ge: 0.0, le: 10.0, step: 0.1 },    // Fixed: was 5.0, backend allows 10.0

        // === Decoder parameters ===
        patience: { type: 'float', ge: 0.0, le: 5.0, step: 0.1 },
        length_penalty: { type: 'float', ge: -2.0, le: 2.0, step: 0.1 },             // C2 fix: ge 0.0→-2.0 to allow conservative preset -0.5
        max_initial_timestamp: { type: 'float', ge: 0.0, le: 30.0, step: 0.5 },
        beam_size: { type: 'int', ge: 1, le: 20, step: 1 },                        // Fixed: was 10, backend allows 20
        best_of: { type: 'int', ge: 1, le: 10, step: 1 },

        // === External VAD parameters (Silero VAD for balanced/fidelity) ===
        threshold: { type: 'float', ge: 0.0, le: 1.0, step: 0.01 },

        // === VAD parameters (faster-whisper's built-in VAD and external Silero VAD) ===
        vad_filter: { type: 'boolean', default: true },
        vad_threshold: { type: 'float', ge: 0.0, le: 1.0, step: 0.01 },
        min_speech_duration_ms: { type: 'int', ge: 0, le: 5000, step: 10 },        // Fixed: was 1000, backend allows 5000
        max_speech_duration_s: { type: 'float', ge: 0.0, le: 300.0, step: 1.0 },     // Fixed: was 60.0, silero allows 300.0
        min_silence_duration_ms: { type: 'int', ge: 0, le: 5000, step: 10 },       // Fixed: was 2000, backend allows 5000
        speech_pad_ms: { type: 'int', ge: 0, le: 2000, step: 10 },                 // Fixed: was 500, backend allows 2000

        // === Engine parameters (NEW - were missing) ===
        repetition_penalty: { type: 'float', ge: 1.0, le: 3.0, step: 0.1 },          // Added: for faster_whisper
        no_repeat_ngram_size: { type: 'int', ge: 0, le: 10, step: 1 },             // Added: for faster_whisper
        chunk_length: { type: 'int', ge: 1, le: 30, step: 1 },                     // Added: for faster_whisper

        // === Boolean parameters (explicit type for robustness) ===
        suppress_blank: { type: 'boolean', default: true },
        without_timestamps: { type: 'boolean', default: false },
        condition_on_previous_text: { type: 'boolean', default: false },
        word_timestamps: { type: 'boolean', default: true },
        drop_nonverbal_vocals: { type: 'boolean', default: false },
        post_model_filter_enabled: { type: 'boolean', default: true },  // Default: ON (OpenAI Whisper). Faster-Whisper preset overrides to False.
        log_progress: { type: 'boolean', default: false },
        multilingual: { type: 'boolean', default: false },
        regroup: { type: 'boolean', default: true },
        vad: { type: 'boolean', default: true }
    },

    // Model compatibility per pipeline. This is the ONLY place the engine constraint is
    // written down, and as of v1.9.3 both the Ensemble row and the Customize modal read
    // it (see swapModelOptions) -- before, only the modal did, so the row offered
    // combinations that cannot run and nothing validates them downstream.
    //
    // balanced / fast / faster run CTranslate2 via faster-whisper, which has no 'turbo'.
    // fidelity runs OpenAI Whisper, which has turbo but cannot load a CTranslate2
    // checkpoint. whisper-ja-1.5B-ct2 is CT2, so it is Balanced only by the owner's
    // decision of 2026-09-16 -- fast/faster share the engine and could run it, but it
    // ships as Balanced-only and stays that way until he says otherwise.
    pipelineModelCompatibility: {
        balanced: ['large-v2', 'large-v3', 'TransWithAI/whisper-ja-1.5B-ct2'],
        faster: ['large-v2', 'large-v3'],
        fast: ['large-v2', 'large-v3'],
        fidelity: ['large-v2', 'large-v3', 'turbo'],
    },

    async openCustomize(passKey) {
        // passKey is 'pass1' or 'pass2'
        const btn = document.getElementById(`customize-${passKey}`);
        if (btn) btn.classList.add('loading');
        try {
        const passState = this.state[passKey];

        // The Timing tab is a CrispASR pass's only (1.10.1): hidden here for every pipeline, and shown again
        // by openCrispasrCustomize. Every opener comes through this function.
        this.showTimingTab(false);

        // Route to pipeline-specific handler if applicable
        if (passState.isTransformers) {
            await this.openTransformersCustomize(passKey);
            return;
        }
        if (passState.isQwen) {
            await this.openQwenCustomize(passKey);
            return;
        }
        if (passState.isCrispasr) {
            await this.openCrispasrCustomize(passKey);
            return;
        }

        // Legacy pipeline customize flow
        this.state.currentCustomize = passKey;
        const pipeline = passState.pipeline;
        const sensitivity = passState.sensitivity;

        try {
            // Get resolved pipeline parameters. v1.9.0: pass the pass's segmenter so
            // the panel reflects the actual balanced VAD defaults (native
            // faster_whisper_vad preset, or Test-D grouping for an external segmenter).
            // v1.9.2: also pass the pass's scene detector, so the panel shows that
            // backend's own scene parameters rather than auditok's names for every pass.
            const result = await pywebview.api.get_pipeline_defaults(
                pipeline, sensitivity, passState.speechSegmenter || '', passState.sceneDetector || ''
            );

            if (!result.success) {
                ErrorHandler.show('Error', 'Failed to load pipeline parameters: ' + result.error);
                return;
            }

            // Store all params by category
            const allDefaults = {
                transcriber: {},
                decoder: {},
                engine: {},
                vad: {},
                // v1.9.2: seed the Scene tab from the RESOLVED scene parameters, not from
                // the tool YAML's defaults — otherwise saving a customised pass writes the
                // YAML values back over the pipeline's own (Balanced resolves 28 s / 240 s).
                scene: {
                    scene_detection_method: passState.sceneDetector || 'semantic',
                    ...(result.scene_params || {})
                }
            };

            // Categorize decoder params (from API's decoder section)
            for (const [key, value] of Object.entries(result.params.decoder || {})) {
                if (this.paramCategories.transcriber.includes(key)) {
                    allDefaults.transcriber[key] = value;
                } else if (this.paramCategories.decoder.includes(key)) {
                    allDefaults.decoder[key] = value;
                } else {
                    // Everything else goes to engine
                    allDefaults.engine[key] = value;
                }
            }

            // Categorize provider params (from API's provider section)
            for (const [key, value] of Object.entries(result.params.provider || {})) {
                if (this.paramCategories.transcriber.includes(key)) {
                    allDefaults.transcriber[key] = value;
                } else if (this.paramCategories.decoder.includes(key)) {
                    allDefaults.decoder[key] = value;
                } else if (this.paramCategories.vad.includes(key)) {
                    allDefaults.vad[key] = value;
                } else {
                    // Everything else goes to engine
                    allDefaults.engine[key] = value;
                }
            }

            // VAD params (from API's vad section)
            for (const [key, value] of Object.entries(result.params.vad || {})) {
                if (this.paramCategories.vad.includes(key)) {
                    allDefaults.vad[key] = value;
                } else {
                    // Some VAD sections have engine-specific params (e.g., stable_ts vad/vad_threshold)
                    allDefaults.engine[key] = value;
                }
            }

            // Get scene detection method if available
            if (result.scene_detection_method) {
                allDefaults.scene.scene_detection_method = result.scene_detection_method;
            }

            // Store defaults for reset functionality
            this._currentDefaults = allDefaults;

            // If already customized, use stored params; otherwise use defaults
            let currentValues;
            if (passState.customized && passState.params) {
                currentValues = { ...passState.params };
            } else {
                // Flatten all defaults
                currentValues = {
                    ...allDefaults.transcriber,
                    ...allDefaults.decoder,
                    ...allDefaults.engine,
                    ...allDefaults.vad,
                    ...allDefaults.scene
                };
            }

            // Set modal title
            const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
            const customStatus = passState.customized ? ' [Custom]' : ' [Default]';
            document.getElementById('customizeModalTitle').textContent =
                `${passLabel} Settings (${pipeline} / ${sensitivity})${customStatus}`;

            // Clear all tab panels (new structure: model, quality, segmenter, enhancer, scene)
            const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene'];
            tabs.forEach(tab => {
                const tabEl = document.getElementById(`tab-${tab}`);
                if (tabEl) tabEl.innerHTML = '';
            });

            // Hide Context tab (Qwen-only)
            const contextTab = document.querySelector('[data-tab="context"]');
            if (contextTab) contextTab.style.display = 'none';
            const contextPanel = document.getElementById('tab-context');
            if (contextPanel) contextPanel.innerHTML = '';

            // Get current model settings.
            // v1.9.3: seed from the row when there is no customized value. `result.model`
            // is NOT a model name for the standard pipelines -- get_pipeline_defaults
            // returns the whole model *section* there (a dict; api.py, the standard-
            // pipeline return), and only the kotoba/V3 branch returns a string. A dict
            // never matches an entry in allowedModels, so generateModelTab fell back to
            // allowedModels[0] and the Model tab opened on 'large-v2' for every legacy
            // pass regardless of what the row said.
            const rowModel = passState.model;
            const resultModel = (result.model && typeof result.model === 'object')
                ? result.model.model_name
                : result.model;
            const currentModel = (passState.customized && passState.params && passState.params.model_name)
                ? passState.params.model_name
                : (rowModel || resultModel || 'large-v2');
            // T58 (design 22.3.1, owner W237 1): Auto by default -- as this install is made for.
            const currentDevice = passState.customized && passState.params.device
                ? passState.params.device
                : 'auto';

            // v1.9.3: restore this modal's own tab labels before filling the panels.
            // The modal has ONE set of tab buttons shared by every pipeline, and
            // generateTransformersTabs() and generateQwenTabs() rename them in place
            // (e.g. Qwen turns Segmenter into "Generation" and hides Context). Nothing
            // renamed them back, so opening a legacy pass's Customize after a
            // Transformers or Qwen one showed the previous pipeline's labels over this
            // pipeline's content -- the Segmenter tab appeared to have vanished when it
            // had only been relabelled. These are the labels index.html ships with.
            const legacyTabLabels = {
                'model': 'Model',
                'quality': 'Quality',
                'segmenter': 'Segmenter',
                'enhancer': 'Enhancer',
                'scene': 'Scene',
                'context': 'Context'
            };
            Object.entries(legacyTabLabels).forEach(([tab, label]) => {
                const tabBtn = document.querySelector(`[data-tab="${tab}"]`);
                if (tabBtn) {
                    tabBtn.textContent = label;
                    // Context is unused by the legacy pipelines and hidden by default;
                    // the others must be visible again after Qwen hid Context.
                    tabBtn.style.display = tab === 'context' ? 'none' : '';
                }
            });

            // Generate Model tab
            this.generateModelTab('tab-model', currentModel, currentDevice, pipeline);

            // Generate Quality tab (combines transcriber, decoder, and engine params)
            const qualityParams = {
                ...allDefaults.transcriber,
                ...allDefaults.decoder,
                ...allDefaults.engine
            };
            await this.generateQualityTab('tab-quality', qualityParams, currentValues, allDefaults.engine);

            // Generate Segmenter tab (backend-specific parameters)
            const segmenterBackend = passState.speechSegmenter || 'silero';
            await this.generateSegmenterTab('tab-segmenter', segmenterBackend, currentValues, passState.customized, passState.sensitivity);

            // Generate Enhancer tab (backend-specific parameters)
            const enhancerBackend = passState.speechEnhancer || 'none';
            await this.generateEnhancerTab('tab-enhancer', enhancerBackend, passState.dspEffects || ['loudnorm']);

            // Generate Scene tab (backend-specific parameters)
            const sceneBackend = passState.sceneDetector || 'semantic';
            await this.generateSceneTab('tab-scene', sceneBackend, currentValues);

            // Reset to first tab
            this.switchModalTab('model');

            // Populate preset dropdown
            await this.refreshPresetList();

            // Show modal
            document.getElementById('customizeModal').classList.add('active');

        } catch (error) {
            ErrorHandler.show('Error', 'Failed to open customize dialog: ' + error);
        }
        } finally {
            if (btn) btn.classList.remove('loading');
        }
    },

    // Customize for a GGUF (CrispASR) pass (design 22.9.1; owner W214 2, W232 8): three tabs --
    // Segmenter, Enhancer, Scene -- seeded with the values the pass runs with. No Model or Quality
    // tab: no Device control (W217 14; --device governs the pass) and no ASR model or decoder
    // setting; the two pause values stay in the code until tuning (W211 3, W217 20).
    async openCrispasrCustomize(passKey) {
        const passState = this.state[passKey];
        this.state.currentCustomize = passKey;
        const sensitivity = passState.sensitivity || 'balanced';
        const sceneBackend = passState.sceneDetector || this.crispasrDefaultScene(passState.pipeline);
        const result = await pywebview.api.get_crispasr_customize_defaults(
            passState.pipeline, sensitivity, passState.speechSegmenter || '', sceneBackend);
        if (!result || !result.success) {
            ErrorHandler.show('Error', 'Failed to load the pass settings: ' + (result ? result.error : ''));
            return;
        }
        // The model's own tab (1.10.1): MOSS-CrispASR's MOSS settings (crispasr/moss_prompt.py); null otherwise.
        const modelTab = result.model || null;
        const modelDefaults = modelTab ? modelTab.defaults : {};
        const defaults = { ...result.segmenter, scene_detection_method: sceneBackend, ...result.scene, ...modelDefaults };
        this._currentDefaults = { transcriber: {}, decoder: {}, engine: { ...modelDefaults }, vad: result.segmenter,
                                  scene: { scene_detection_method: sceneBackend, ...result.scene } };
        const currentValues = (passState.customized && passState.params)
            ? { ...defaults, ...passState.params } : defaults;

        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        document.getElementById('customizeModalTitle').textContent =
            `${passLabel} Settings (${this.pipelineLabel(passKey)} / ${sensitivity})` +
            (passState.customized ? ' [Custom]' : ' [Default]');
        ['model', 'quality', 'segmenter', 'enhancer', 'scene', 'context'].forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (panel) panel.innerHTML = '';
            const tabBtn = document.querySelector(`[data-tab="${tab}"]`);
            if (tabBtn) {
                tabBtn.textContent = tab.charAt(0).toUpperCase() + tab.slice(1);
                tabBtn.style.display = ['segmenter', 'enhancer', 'scene'].includes(tab) ? '' : 'none';
            }
        });
        await this.generateSegmenterTab('tab-segmenter', result.segmenter_backend, currentValues, true, sensitivity);
        await this.generateEnhancerTab('tab-enhancer', passState.speechEnhancer || 'none', passState.dspEffects || ['loudnorm']);
        await this.generateSceneTab('tab-scene', sceneBackend, currentValues);
        if (modelTab) this.generateCrispasrModelTab(modelTab, currentValues);
        this.generateCrispasrTimingTab(passKey);
        this.showTimingTab(true);
        this.switchModalTab('segmenter');
        await this.refreshPresetList();
        document.getElementById('customizeModal').classList.add('active');
    },

    // The model's own tab of a CrispASR pass (1.10.1): MOSS-CrispASR's MOSS settings, from the owner's reference
    // command (W428 I1 4; crispasr/moss_prompt.py GUI_SCHEMA). Drawn in the Context panel, which the CrispASR window
    // does not otherwise use, under the tab name the back end gives ("MOSS"). Its values are --passN-params keys,
    // collected by applyCustomization with the other tabs'.
    generateCrispasrModelTab(modelTab, currentValues) {
        const container = document.getElementById('tab-context');
        const tabBtn = document.querySelector('[data-tab="context"]');
        if (!container || !tabBtn) return;
        container.innerHTML = '';
        tabBtn.textContent = modelTab.title;
        tabBtn.style.display = '';
        const group = document.createElement('div');
        group.className = 'param-group';
        for (const [paramName, schema] of Object.entries(modelTab.schema || {})) {
            const defaultValue = (modelTab.defaults || {})[paramName];
            const value = currentValues[paramName] !== undefined && currentValues[paramName] !== null
                ? currentValues[paramName] : defaultValue;
            group.appendChild(this.generateSchemaControl(paramName, schema, value, defaultValue));
        }
        container.appendChild(group);
    },

    // The Timing tab of a CrispASR pass (1.10.1; owner W411-W414, texts W413 2): where the pass's subtitle times
    // come from, in one dropdown with the pipeline's default (crispasrDefaults) marked. Not a --passN-params
    // value: Apply stores it in passState.wordTimestamps, sent as --passN-word-timestamps (api._crispasr_pass_args).
    CRISPASR_WORD_TIMESTAMP_OPTIONS: {
        model: { text: 'From the model', defaultText: 'From the model (default)' },
        aligner: { text: 'From the aligner (wav2vec2-ja)', defaultText: 'From the aligner (wav2vec2-ja) (default)' }
    },
    // A pipeline whose model gives no times of its own (1.10.2, owner W574: Qwen3-ASR-CrispASR): without the aligner
    // each VAD group is one subtitle at its edges, so "From the model" would promise times the model does not give.
    CRISPASR_NO_MODEL_TIMES: {
        'qwen3-asr-crispasr': 'From the VAD groups (this model gives no times)'
    },

    crispasrDefaultWordTimestamps(pipeline) {
        const defaults = this.crispasrDefaults[pipeline];
        return defaults ? defaults.wordTimestamps : null;   // null: not a CrispASR pipeline
    },

    // Shown only while a CrispASR pass's Customize window is open; openCustomize and closeModal hide it.
    showTimingTab(show) {
        const tabBtn = document.querySelector('[data-tab="timing"]');
        if (tabBtn) tabBtn.style.display = show ? '' : 'none';
        if (!show) {
            const panel = document.getElementById('tab-timing');
            if (panel) panel.innerHTML = '';
        }
    },

    generateCrispasrTimingTab(passKey) {
        const passState = this.state[passKey];
        const container = document.getElementById('tab-timing');
        if (!container) return;
        container.innerHTML = '';
        const pipelineDefault = this.crispasrDefaultWordTimestamps(passState.pipeline);
        const current = passState.wordTimestamps || pipelineDefault;
        const control = document.createElement('div');
        control.className = 'param-control';
        const label = document.createElement('label');
        label.textContent = 'Word timestamps';
        label.htmlFor = 'crispasrWordTimestamps';
        control.appendChild(label);
        const select = document.createElement('select');
        select.id = 'crispasrWordTimestamps';
        select.className = 'form-select';
        for (const [value, texts] of Object.entries(this.CRISPASR_WORD_TIMESTAMP_OPTIONS)) {
            const option = document.createElement('option');
            option.value = value;
            const noTimes = value === 'model' ? this.CRISPASR_NO_MODEL_TIMES[passState.pipeline] : null;
            option.textContent = noTimes || (value === pipelineDefault ? texts.defaultText : texts.text);
            option.selected = value === current;
            select.appendChild(option);
        }
        control.appendChild(select);
        container.appendChild(control);
    },

    generateTabControls(tabId, params, currentValues) {
        const container = document.getElementById(tabId);

        if (Object.keys(params).length === 0) {
            container.innerHTML = '<p class="tab-empty">No parameters in this category.</p>';
            return;
        }

        for (const [paramName, defaultValue] of Object.entries(params)) {
            // Look up constraints from metadata
            const metadata = this.parameterMetadata[paramName] || {};
            const param = {
                name: paramName,
                // AUDIT FIX: Pass paramName to inferType for metadata-based type detection
                type: this.inferType(defaultValue, paramName),
                description: '',
                constraints: metadata
            };
            const control = this.generateParamControl(param, currentValues[paramName], defaultValue);
            container.appendChild(control);
        }
    },

    generateSceneDetectionTab(tabId, currentMethod) {
        const container = document.getElementById(tabId);

        const control = document.createElement('div');
        control.className = 'param-control';
        control.dataset.param = 'scene_detection_method';

        const label = document.createElement('label');
        label.textContent = 'Scene Detection Method';
        control.appendChild(label);

        const select = document.createElement('select');
        select.className = 'param-select form-select';

        const options = [
            { value: 'auditok', label: 'Auditok (Energy-based)' },
            { value: 'silero', label: 'Silero (Neural VAD)' },
            { value: 'semantic', label: 'Semantic (Texture Clustering)' }
        ];

        options.forEach(opt => {
            const option = document.createElement('option');
            option.value = opt.value;
            option.textContent = opt.label;
            if (opt.value === currentMethod) option.selected = true;
            select.appendChild(option);
        });

        control.appendChild(select);

        const desc = document.createElement('p');
        desc.className = 'param-description';
        desc.textContent = 'Method used to split audio into scenes before transcription.';
        control.appendChild(desc);

        container.appendChild(control);
    },

    // ========== New Tab Generation Methods (Phase 2) ==========

    /**
     * Generate Quality tab - combines transcriber, decoder, and engine params.
     */
    async generateQualityTab(tabId, qualityParams, currentValues, engineParams) {
        const container = document.getElementById(tabId);
        if (!container) return;

        // Group parameters for better organization
        const groups = {
            thresholds: {
                label: 'Quality Thresholds',
                description: 'Control transcription quality and filtering',
                params: ['temperature', 'compression_ratio_threshold', 'logprob_threshold',
                         'logprob_margin', 'no_speech_threshold', 'hallucination_silence_threshold']
            },
            decoding: {
                label: 'Decoding Settings',
                description: 'Control how the model generates text',
                params: ['beam_size', 'best_of', 'patience', 'length_penalty',
                         'suppress_blank', 'without_timestamps', 'condition_on_previous_text']
            },
            advanced: {
                label: 'Advanced Options',
                description: 'Additional parameters for fine-tuning',
                params: ['word_timestamps', 'repetition_penalty', 'no_repeat_ngram_size', 'chunk_length', 'max_initial_timestamp']  // M2 fix: added chunk_length
            }
        };

        // Generate each group
        for (const [groupKey, group] of Object.entries(groups)) {
            const groupDiv = document.createElement('div');
            groupDiv.className = 'param-group';

            // Group header
            const header = document.createElement('div');
            header.className = 'param-group-header';
            header.innerHTML = `<h4>${group.label}</h4><p class="param-group-desc">${group.description}</p>`;
            groupDiv.appendChild(header);

            // Generate controls for params in this group
            let hasParams = false;
            for (const paramName of group.params) {
                // Check if param exists in qualityParams or engineParams
                let defaultValue = qualityParams[paramName];
                if (defaultValue === undefined && engineParams) {
                    defaultValue = engineParams[paramName];
                }
                if (defaultValue === undefined) continue;

                hasParams = true;
                const metadata = this.parameterMetadata[paramName] || {};
                const param = {
                    name: paramName,
                    type: this.inferType(defaultValue, paramName),
                    description: this.getQualityParamDescription(paramName),
                    constraints: metadata
                };
                const currentValue = currentValues[paramName] !== undefined ? currentValues[paramName] : defaultValue;
                const control = this.generateParamControl(param, currentValue, defaultValue);
                groupDiv.appendChild(control);
            }

            if (hasParams) {
                container.appendChild(groupDiv);
            }
        }

        // If no params at all, show empty message
        if (container.children.length === 0) {
            container.innerHTML = '<p class="tab-empty">No quality parameters available for this pipeline.</p>';
        }
    },

    getQualityParamDescription(paramName) {
        const descriptions = {
            temperature: 'Sampling temperature (0 = deterministic, higher = more random). Can be array for fallback.',
            compression_ratio_threshold: 'Skip segments with high compression ratio (repetitive text)',
            logprob_threshold: 'Skip segments with low average log probability',
            logprob_margin: 'Margin for log probability threshold',
            no_speech_threshold: 'Threshold for detecting no speech (higher = stricter)',
            hallucination_silence_threshold: 'Skip silent segments that may cause hallucinations',
            beam_size: 'Number of beams for beam search (higher = better but slower)',
            best_of: 'Number of candidates for sampling',
            patience: 'Patience factor for beam search',
            length_penalty: 'Penalty for long sequences',
            suppress_blank: 'Suppress blank outputs at start of sampling',
            without_timestamps: 'Skip timestamp prediction (faster but no timing)',
            condition_on_previous_text: 'Use previous text as context (can cause loops)',
            word_timestamps: 'Enable word-level timestamps',
            repetition_penalty: 'Penalty for repeating tokens',
            no_repeat_ngram_size: 'Prevent repeating n-grams of this size',
            max_initial_timestamp: 'Maximum initial timestamp position',
            post_model_filter_enabled: 'Enable post-model quality gate (logprob filter). Default OFF for Faster-Whisper, ON for OpenAI Whisper. Disable to let all model output through to the sanitizer.'
        };
        return descriptions[paramName] || '';
    },

    /**
     * Generate Segmenter tab - loads backend-specific parameters from API.
     */
    async generateSegmenterTab(tabId, backend, currentValues, isCustomized, sensitivity) {
        const container = document.getElementById(tabId);
        if (!container) return;

        try {
            // Load schema from API
            const result = await pywebview.api.get_segmenter_schema(backend);

            if (!result.success) {
                container.innerHTML = `<p class="tab-error">Failed to load segmenter schema: ${result.error}</p>`;
                return;
            }

            // Backend header
            const header = document.createElement('div');
            header.className = 'backend-header';
            header.innerHTML = `
                <h4>${result.display_name || backend}</h4>
                <p class="backend-desc">${result.description || ''}</p>
            `;
            container.appendChild(header);

            // Show info message if present (for "none" backend)
            if (result.info_message) {
                const info = document.createElement('div');
                info.className = 'backend-info';
                info.innerHTML = `<p>${result.info_message}</p>`;
                container.appendChild(info);
            }

            // Generate controls from schema parameters
            const parameters = result.parameters || {};
            const defaults = result.defaults || {};

            if (Object.keys(parameters).length === 0) {
                if (!result.info_message) {
                    container.innerHTML += '<p class="tab-empty">No configurable parameters for this segmenter.</p>';
                }
                return;
            }

            // Resolve sensitivity-appropriate preset overrides (M5 fix)
            const presets = result.presets || {};
            const activeSensitivity = sensitivity || 'balanced';
            const presetOverrides = presets[activeSensitivity] || {};

            // Group parameters if groups are provided
            const groups = result.groups || { general: Object.keys(parameters) };

            for (const [groupName, paramNames] of Object.entries(groups)) {
                const groupDiv = document.createElement('div');
                groupDiv.className = 'param-group';

                if (groupName !== 'general') {
                    const groupHeader = document.createElement('h5');
                    groupHeader.className = 'param-group-title';
                    groupHeader.textContent = groupName.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                    groupDiv.appendChild(groupHeader);
                }

                for (const paramName of paramNames) {
                    const paramSchema = parameters[paramName];
                    if (!paramSchema) continue;

                    const defaultValue = defaults[paramName];
                    // M5 fix: resolve value priority:
                    // 1. User's customized value (if customized)
                    // 2. Sensitivity preset override (if not customized)
                    // 3. Backend's YAML spec default
                    let currentValue;
                    if (isCustomized && currentValues[paramName] !== undefined) {
                        currentValue = currentValues[paramName];
                    } else {
                        currentValue = (presetOverrides[paramName] !== undefined)
                            ? presetOverrides[paramName]
                            : defaultValue;
                    }

                    const control = this.generateSchemaControl(paramName, paramSchema, currentValue, defaultValue);
                    groupDiv.appendChild(control);
                }

                container.appendChild(groupDiv);
            }

        } catch (error) {
            container.innerHTML = `<p class="tab-error">Error loading segmenter parameters: ${error}</p>`;
        }
    },

    /**
     * Generate Enhancer tab - loads backend-specific parameters from API.
     */
    async generateEnhancerTab(tabId, backend, currentDspEffects) {
        const container = document.getElementById(tabId);
        if (!container) return;

        try {
            // Load schema from API
            const result = await pywebview.api.get_enhancer_schema(backend);

            if (!result.success) {
                container.innerHTML = `<p class="tab-error">Failed to load enhancer schema: ${result.error}</p>`;
                return;
            }

            // Backend header
            const header = document.createElement('div');
            header.className = 'backend-header';
            header.innerHTML = `
                <h4>${result.display_name || backend}</h4>
                <p class="backend-desc">${result.description || ''}</p>
            `;
            container.appendChild(header);

            // Show info message if present
            if (result.info_message) {
                const info = document.createElement('div');
                info.className = 'backend-info';
                info.innerHTML = `<p>${result.info_message}</p>`;
                container.appendChild(info);
            }

            // Generate controls from schema parameters
            const parameters = result.parameters || {};
            const defaults = result.defaults || {};

            if (Object.keys(parameters).length === 0) {
                if (!result.info_message) {
                    container.innerHTML += '<p class="tab-empty">No configurable parameters for this enhancer.</p>';
                }
                return;
            }

            // Special handling for FFmpeg DSP effects checkbox list
            for (const [paramName, paramSchema] of Object.entries(parameters)) {
                if (paramSchema.type === 'checkbox_list') {
                    const control = this.generateCheckboxListControl(
                        paramName,
                        paramSchema,
                        backend === 'ffmpeg-dsp' ? currentDspEffects : paramSchema.default
                    );
                    container.appendChild(control);
                } else {
                    const defaultValue = defaults[paramName];
                    const control = this.generateSchemaControl(paramName, paramSchema, defaultValue, defaultValue);
                    container.appendChild(control);
                }
            }

        } catch (error) {
            container.innerHTML = `<p class="tab-error">Error loading enhancer parameters: ${error}</p>`;
        }
    },

    /**
     * Generate checkbox list control for FFmpeg DSP effects.
     */
    generateCheckboxListControl(paramName, schema, currentValues) {
        const container = document.createElement('div');
        container.className = 'param-control checkbox-list-control';
        container.dataset.param = paramName;

        const label = document.createElement('label');
        label.textContent = schema.label || paramName;
        container.appendChild(label);

        if (schema.description) {
            const desc = document.createElement('p');
            desc.className = 'param-description';
            desc.textContent = schema.description;
            container.appendChild(desc);
        }

        const checkboxContainer = document.createElement('div');
        checkboxContainer.className = 'checkbox-list';

        const options = schema.options || [];
        const selectedValues = Array.isArray(currentValues) ? currentValues : (schema.default || []);

        for (const opt of options) {
            const checkboxWrapper = document.createElement('div');
            checkboxWrapper.className = 'checkbox-item';

            const checkbox = document.createElement('input');
            checkbox.type = 'checkbox';
            checkbox.id = `${paramName}-${opt.value}`;
            checkbox.value = opt.value;
            checkbox.checked = selectedValues.includes(opt.value);
            checkbox.className = 'effect-checkbox';

            const checkboxLabel = document.createElement('label');
            checkboxLabel.htmlFor = checkbox.id;
            checkboxLabel.className = 'checkbox-label';

            let labelHtml = `<span class="effect-name">${opt.label}</span>`;
            if (opt.description) {
                labelHtml += `<span class="effect-desc">${opt.description}</span>`;
            }
            if (opt.warning) {
                labelHtml += `<span class="effect-warning">${opt.warning}</span>`;
            }
            checkboxLabel.innerHTML = labelHtml;

            checkboxWrapper.appendChild(checkbox);
            checkboxWrapper.appendChild(checkboxLabel);
            checkboxContainer.appendChild(checkboxWrapper);
        }

        container.appendChild(checkboxContainer);
        return container;
    },

    /**
     * Generate Scene tab - loads backend-specific parameters from API.
     * The dropdown selector is rendered once; backend-specific content below it
     * is rebuilt via _renderSceneBackendContent() on dropdown change.
     */
    async generateSceneTab(tabId, backend, currentValues) {
        const container = document.getElementById(tabId);
        if (!container) return;

        try {
            // Backend selector
            const selectorDiv = document.createElement('div');
            selectorDiv.className = 'param-control';
            selectorDiv.dataset.param = 'scene_detection_method';

            const selectorLabel = document.createElement('label');
            selectorLabel.textContent = 'Scene Detection Method';
            selectorDiv.appendChild(selectorLabel);

            const select = document.createElement('select');
            select.className = 'param-select form-select';
            select.id = 'scene-method-select';

            const methodOptions = [
                { value: 'auditok', label: 'Auditok (Energy-based)' },
                { value: 'silero', label: 'Silero (Neural VAD)' },
                { value: 'semantic', label: 'Semantic (Texture Clustering)' },
                { value: 'none', label: 'None (Skip Scene Detection)' }
            ];
            // R-SCN (1.10.1; owner W448-W455): offered only for a pass whose pipeline accepts it (rscnPipelines; MOSS
            // in this build), as the row's dropdown does, because main.py refuses it for any other pipeline (exit 2).
            const customizePass = this.state[this.state.currentCustomize];
            if (customizePass && this.offersRscn(customizePass.pipeline)) {
                methodOptions.splice(3, 0, { value: 'rscn', label: 'R-SCN (changes in the sound, picture breaks)' });
            }

            methodOptions.forEach(opt => {
                const option = document.createElement('option');
                option.value = opt.value;
                option.textContent = opt.label;
                if (opt.value === backend) option.selected = true;
                select.appendChild(option);
            });

            selectorDiv.appendChild(select);
            container.appendChild(selectorDiv);

            // Content container for backend-specific params (rebuilt on change)
            const contentDiv = document.createElement('div');
            contentDiv.id = 'scene-backend-content';
            container.appendChild(contentDiv);

            // Render initial backend content
            await this._renderSceneBackendContent(contentDiv, backend, currentValues);

            // Re-render when user switches backend
            select.addEventListener('change', async () => {
                await this._renderSceneBackendContent(contentDiv, select.value, currentValues);
            });

        } catch (error) {
            container.innerHTML = `<p class="tab-error">Error loading scene detector parameters: ${error}</p>`;
        }
    },

    /**
     * Render backend-specific content for the Scene tab.
     * Called on initial load and when the dropdown changes.
     */
    async _renderSceneBackendContent(contentDiv, backend, currentValues) {
        contentDiv.innerHTML = '';

        // The pass's pipeline chooses the rscn preset the tab shows (api.get_scene_detector_schema, 1.10.1).
        const customizePass = this.state[this.state.currentCustomize];
        const result = await pywebview.api.get_scene_detector_schema(backend, customizePass ? customizePass.pipeline : '');

        if (!result.success) {
            contentDiv.innerHTML = `<p class="tab-error">Failed to load scene detector schema: ${result.error}</p>`;
            return;
        }

        // Backend header (matches segmenter/enhancer tab pattern)
        const header = document.createElement('div');
        header.className = 'backend-header';
        header.innerHTML = `
            <h4>${result.display_name || backend}</h4>
            <p class="backend-desc">${result.description || ''}</p>
        `;
        contentDiv.appendChild(header);

        // Info message for "none" backend
        if (result.info_message) {
            const info = document.createElement('div');
            info.className = 'backend-info';
            info.innerHTML = `<p>${result.info_message}</p>`;
            contentDiv.appendChild(info);
        }

        // Parameters with grouped rendering
        const parameters = result.parameters || {};
        const defaults = result.defaults || {};

        if (Object.keys(parameters).length === 0) {
            if (!result.info_message) {
                contentDiv.innerHTML += '<p class="tab-empty">No configurable parameters for this detector.</p>';
            }
            return;
        }

        // Group parameters if groups are provided (matches segmenter tab pattern)
        const groups = result.groups || { general: Object.keys(parameters) };

        for (const [groupName, paramNames] of Object.entries(groups)) {
            const groupDiv = document.createElement('div');
            groupDiv.className = 'param-group';

            if (groupName !== 'general') {
                const groupHeader = document.createElement('h5');
                groupHeader.className = 'param-group-title';
                groupHeader.textContent = groupName.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
                groupDiv.appendChild(groupHeader);
            }

            for (const paramName of paramNames) {
                const paramSchema = parameters[paramName];
                if (!paramSchema) continue;

                const defaultValue = defaults[paramName];
                const currentValue = currentValues[paramName] !== undefined
                    ? currentValues[paramName]
                    : defaultValue;

                const control = this.generateSchemaControl(paramName, paramSchema, currentValue, defaultValue);
                groupDiv.appendChild(control);
            }

            contentDiv.appendChild(groupDiv);
        }
    },

    /**
     * Generate a control from API schema format.
     */
    generateSchemaControl(paramName, schema, currentValue, defaultValue) {
        const container = document.createElement('div');
        container.className = 'param-control';
        container.dataset.param = paramName;

        // Determine original type: prefer API-provided declaration (from YAML data_type),
        // fall back to runtime inference (has round-float bug but backward-compatible)
        if (schema.original_type) {
            container.dataset.originalType = schema.original_type;
        } else if (defaultValue !== undefined && defaultValue !== null) {
            if (typeof defaultValue === 'number') {
                container.dataset.originalType = Number.isInteger(defaultValue) ? 'int' : 'float';
            } else if (typeof defaultValue === 'boolean') {
                container.dataset.originalType = 'bool';
            } else {
                container.dataset.originalType = 'str';
            }
        }

        const label = document.createElement('label');
        label.textContent = schema.label || paramName.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        container.appendChild(label);

        let input;
        const type = schema.type || 'text';

        switch (type) {
            case 'slider':
                input = document.createElement('input');
                input.type = 'range';
                input.className = 'param-slider';
                input.min = schema.min || 0;
                input.max = schema.max || 1;
                input.step = schema.step || 0.01;
                input.value = currentValue !== undefined ? currentValue : defaultValue;

                // Value display
                const valueDisplay = document.createElement('span');
                valueDisplay.className = 'slider-value';
                valueDisplay.textContent = input.value;
                input.addEventListener('input', () => {
                    valueDisplay.textContent = input.value;
                });

                const sliderWrapper = document.createElement('div');
                sliderWrapper.className = 'slider-wrapper';
                sliderWrapper.appendChild(input);
                sliderWrapper.appendChild(valueDisplay);
                container.appendChild(sliderWrapper);
                break;

            case 'dropdown':
                input = document.createElement('select');
                input.className = 'param-select form-select';

                const options = schema.options || [];
                options.forEach(opt => {
                    const option = document.createElement('option');
                    // M4 fix: handle both string/number and {value, label} object formats
                    const val = (typeof opt === 'object' && opt !== null) ? opt.value : opt;
                    const lbl = (typeof opt === 'object' && opt !== null) ? opt.label : String(opt);
                    option.value = val;
                    option.textContent = lbl;
                    if (String(val) === String(currentValue) || String(val) === String(defaultValue)) {
                        option.selected = true;
                    }
                    input.appendChild(option);
                });
                container.appendChild(input);
                break;

            case 'spinner':
            case 'number':
                input = document.createElement('input');
                input.type = 'number';
                input.className = 'param-number';
                input.min = schema.min || 0;
                input.max = schema.max || 100;
                input.step = schema.step || 1;
                input.value = currentValue !== undefined ? currentValue : defaultValue;
                container.appendChild(input);
                break;

            case 'toggle':
            case 'boolean':
                input = document.createElement('input');
                input.type = 'checkbox';
                input.className = 'param-checkbox';
                input.checked = currentValue !== undefined ? currentValue : defaultValue;
                container.appendChild(input);
                break;

            default:
                input = document.createElement('input');
                input.type = 'text';
                input.className = 'param-text';
                input.value = currentValue !== undefined ? currentValue : (defaultValue || '');
                container.appendChild(input);
        }

        // Description
        if (schema.description) {
            const desc = document.createElement('p');
            desc.className = 'param-description';
            desc.textContent = schema.description;
            container.appendChild(desc);
        }

        return container;
    },

    // ========== Transformers Pipeline Customization ==========

    async openTransformersCustomize(passKey) {
        this.state.currentCustomize = passKey;
        const passState = this.state[passKey];

        try {
            // Get Transformers parameter schema from API
            const result = await pywebview.api.get_transformers_schema();

            if (!result.success) {
                ErrorHandler.show('Error', 'Failed to load Transformers parameters: ' + (result.error || 'Unknown error'));
                return;
            }

            // Set modal title
            const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
            const customStatus = passState.customized ? ' [Custom]' : ' [Default]';
            document.getElementById('customizeModalTitle').textContent =
                `${passLabel} Settings (Transformers / HuggingFace)${customStatus}`;

            // Store schema for reset functionality
            this._transformersSchema = result.schema;

            // Get current values (use stored params or defaults)
            const currentValues = passState.customized && passState.params
                ? { ...passState.params }
                : { ...TransformersManager.defaults };

            // Generate Transformers-specific tabs
            this.generateTransformersTabs(result.schema, currentValues);

            // Populate preset dropdown
            await this.refreshPresetList();

            // Show modal
            document.getElementById('customizeModal').classList.add('active');

        } catch (error) {
            ErrorHandler.show('Error', 'Failed to open Transformers customize dialog: ' + error);
        }
    },

    generateTransformersTabs(schema, currentValues) {
        // Update tab labels for Transformers context
        // New structure: model, quality, segmenter, enhancer, scene
        const tabLabels = {
            'model': 'Model',
            'quality': 'Quality',
            'segmenter': 'Chunking',
            'enhancer': 'Enhancer',
            'scene': 'Scene'
        };

        // Clear all tab panels and update labels
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (panel) panel.innerHTML = '';
            const tabBtn = document.querySelector(`[data-tab="${tab}"]`);
            if (tabBtn) {
                tabBtn.textContent = tabLabels[tab];
                // Show all tabs for Transformers
                tabBtn.style.display = '';
            }
        });

        // Hide Context tab (Qwen-only)
        const contextTab = document.querySelector('[data-tab="context"]');
        if (contextTab) contextTab.style.display = 'none';
        const contextPanel = document.getElementById('tab-context');
        if (contextPanel) contextPanel.innerHTML = '';

        // Generate Model tab
        this.generateTransformersModelTab('tab-model', schema.model, currentValues);

        // Generate Quality tab (beam_size, temperature, etc.)
        this.generateTransformersQualityTab('tab-quality', schema.quality, currentValues);

        // Generate Chunking tab (in Segmenter slot - chunk_length, stride, batch_size)
        this.generateTransformersChunkingTab('tab-segmenter', schema.chunking, currentValues);

        // Enhancer tab - not used for Transformers (speech enhancement happens before)
        document.getElementById('tab-enhancer').innerHTML =
            '<p class="tab-empty">Speech enhancement is configured in the main Ensemble tab.<br>Transformers mode uses audio as-is from the enhancement stage.</p>';

        // Generate Scene tab
        this.generateTransformersSceneTab('tab-scene', schema.scene, currentValues);

        // Reset to first tab
        this.switchModalTab('model');
    },

    generateTransformersModelTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Model ID dropdown
        const modelDef = schemaSection.model_id;
        container.appendChild(this.createTransformersDropdown(
            'model_id', 'Model',
            modelDef.options,
            currentValues.model_id || modelDef.default,
            'HuggingFace model identifier'
        ));

        // Device dropdown
        const deviceDef = schemaSection.device;
        container.appendChild(this.createTransformersDropdown(
            'device', 'Device',
            deviceDef.options,
            currentValues.device || deviceDef.default,
            'Compute device (auto will detect GPU availability)'
        ));

        // Data type dropdown
        const dtypeDef = schemaSection.dtype;
        container.appendChild(this.createTransformersDropdown(
            'dtype', 'Data Type',
            dtypeDef.options,
            currentValues.dtype || dtypeDef.default,
            'Model precision (auto selects based on hardware)'
        ));
    },

    generateTransformersChunkingTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Chunk length slider
        const chunkDef = schemaSection.chunk_length_s;
        container.appendChild(this.createTransformersSlider(
            'chunk_length_s', chunkDef.label,
            chunkDef.min, chunkDef.max, chunkDef.step,
            currentValues.chunk_length_s ?? chunkDef.default,
            'Length of audio chunks for parallel processing'
        ));

        // Stride slider
        const strideDef = schemaSection.stride_length_s;
        container.appendChild(this.createTransformersSlider(
            'stride_length_s', strideDef.label,
            strideDef.min, strideDef.max, strideDef.step,
            currentValues.stride_length_s ?? (currentValues.chunk_length_s ? Math.floor(currentValues.chunk_length_s / 6) : 2),
            'Overlap between chunks (null = auto-calculate as chunk/6)'
        ));

        // Batch size slider
        const batchDef = schemaSection.batch_size;
        container.appendChild(this.createTransformersSlider(
            'batch_size', batchDef.label,
            batchDef.min, batchDef.max, batchDef.step,
            currentValues.batch_size ?? batchDef.default,
            'Number of chunks to process simultaneously (reduce if OOM)'
        ));
    },

    generateTransformersQualityTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Beam size slider
        const beamDef = schemaSection.beam_size;
        container.appendChild(this.createTransformersSlider(
            'beam_size', beamDef.label,
            beamDef.min, beamDef.max, beamDef.step,
            currentValues.beam_size ?? beamDef.default,
            'Beam search width (higher = better quality, slower)'
        ));

        // Temperature slider
        const tempDef = schemaSection.temperature;
        container.appendChild(this.createTransformersSlider(
            'temperature', tempDef.label,
            tempDef.min, tempDef.max, tempDef.step,
            currentValues.temperature ?? tempDef.default,
            'Sampling temperature (0 = greedy decoding)'
        ));

        // Attention implementation dropdown
        const attnDef = schemaSection.attn_implementation;
        container.appendChild(this.createTransformersDropdown(
            'attn_implementation', attnDef.label,
            attnDef.options,
            currentValues.attn_implementation || attnDef.default,
            'Attention mechanism (SDPA is fastest for most GPUs)'
        ));

        // Timestamps dropdown
        const tsDef = schemaSection.timestamps;
        container.appendChild(this.createTransformersDropdown(
            'timestamps', tsDef.label,
            tsDef.options,
            currentValues.timestamps || tsDef.default,
            'Timestamp granularity (word requires batch_size=1)'
        ));
    },

    generateTransformersSceneTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Scene detection dropdown
        const sceneDef = schemaSection.scene;
        container.appendChild(this.createTransformersDropdown(
            'scene', sceneDef.label,
            sceneDef.options,
            currentValues.scene || sceneDef.default,
            'Split audio into scenes before processing (none = process whole file)'
        ));
    },

    createTransformersDropdown(paramName, label, options, currentValue, description) {
        const control = document.createElement('div');
        control.className = 'param-control';
        control.dataset.param = paramName;

        const labelEl = document.createElement('label');
        labelEl.textContent = label;
        control.appendChild(labelEl);

        const select = document.createElement('select');
        select.className = 'param-select form-select';
        select.id = `hf-${paramName}`;

        options.forEach(opt => {
            const option = document.createElement('option');
            option.value = opt.value;
            option.textContent = opt.label;
            if (opt.value === currentValue) option.selected = true;
            select.appendChild(option);
        });

        control.appendChild(select);

        if (description) {
            const desc = document.createElement('p');
            desc.className = 'param-description';
            desc.textContent = description;
            control.appendChild(desc);
        }

        return control;
    },

    createTransformersSlider(paramName, label, min, max, step, currentValue, description) {
        const control = document.createElement('div');
        control.className = 'param-control';
        control.dataset.param = paramName;

        const labelEl = document.createElement('label');
        labelEl.textContent = label;
        control.appendChild(labelEl);

        const sliderContainer = document.createElement('div');
        sliderContainer.className = 'slider-container';

        const slider = document.createElement('input');
        slider.type = 'range';
        slider.className = 'param-slider';
        slider.id = `hf-${paramName}`;
        slider.min = min;
        slider.max = max;
        slider.step = step;
        slider.value = currentValue ?? min;

        const valueDisplay = document.createElement('span');
        valueDisplay.className = 'slider-value';
        valueDisplay.textContent = currentValue ?? min;

        slider.addEventListener('input', () => {
            valueDisplay.textContent = slider.value;
        });

        sliderContainer.appendChild(slider);
        sliderContainer.appendChild(valueDisplay);
        control.appendChild(sliderContainer);

        if (description) {
            const desc = document.createElement('p');
            desc.className = 'param-description';
            desc.textContent = description;
            control.appendChild(desc);
        }

        return control;
    },

    // ========== Qwen3-ASR Pipeline Customization ==========

    async openQwenCustomize(passKey) {
        this.state.currentCustomize = passKey;
        const passState = this.state[passKey];

        try {
            // Get Qwen parameter schema from API. Pass sensitivity, backend AND the
            // pass's speech segmenter: Python resolves the values the run will use
            // (v1.9.4, config/chronosjav_vad.py), so Apply sends back what runs.
            const qwenBackend = passState.isAnimeWhisper ? 'anime-whisper'
                : (passState.isCohere ? 'cohere' : 'qwen3');
            const result = await pywebview.api.get_qwen_schema(
                passState.sensitivity || 'balanced', qwenBackend,
                passState.speechSegmenter || 'whisperseg');

            if (!result.success) {
                ErrorHandler.show('Error', 'Failed to load Qwen3-ASR parameters: ' + (result.error || 'Unknown error'));
                return;
            }

            // Set modal title
            const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
            const customStatus = passState.customized ? ' [Custom]' : ' [Default]';
            const pipelineName = passState.isAnimeWhisper
                ? 'Anime-Whisper'
                : (passState.isCohere ? 'Cohere-Transcribe' : 'Qwen3-ASR');
            document.getElementById('customizeModalTitle').textContent =
                `${passLabel} Settings (${pipelineName})${customStatus}`;

            // Store schema for reset functionality
            this._qwenSchema = result.schema;

            // Get current values (use stored params or defaults)
            const currentValues = passState.customized && passState.params
                ? { ...passState.params }
                : { ...QwenManager.defaults };

            // v1.9.4: when not customized, every segmenter-dependent value comes from
            // the schema, which Python resolved for this pass's model, sensitivity and
            // segmenter (what the run will use). A control the segmenter does not have
            // is absent from the schema and is dropped here, so Apply never sends it.
            if (!passState.customized) {
                QwenManager.applySegmenterDefaults(currentValues, result.schema);
            }

            // Override defaults for anime-whisper when not customized.
            // 1.10.0: anime-whisper takes the aligner and timing model like Qwen3-ASR.
            if (passState.isAnimeWhisper && !passState.customized) {
                currentValues.model_id = 'litagin/anime-whisper';
                currentValues.repetition_penalty = 1.0;
                currentValues.context = '';
                currentValues.assembly_cleaner = 'passthrough';
            }

            // Override defaults for cohere when not customized (v1.8.14 D2/D3/D7).
            // Cohere has no native timestamps -- aligner is ON by default for word
            // timing. Most Qwen-shaped fields (batch_size, repetition_penalty,
            // max_tokens_per_audio_second, attn_implementation) are silently
            // ignored by the cohere generator; we leave them at Qwen defaults
            // so the modal still renders a full schema. v1.9.0 will route Cohere
            // to a tailored modal via get_cohere_schema().
            if (passState.isCohere && !passState.customized) {
                currentValues.model_id = 'CohereLabs/cohere-transcribe-03-2026';
                currentValues.context = '';                          // Cohere ignores context
                currentValues.max_new_tokens = 512;                  // D2
                currentValues.timestamp_mode = 'aligner_vad_fallback'; // D7: aligner ON
                currentValues.assembly_cleaner = 'passthrough';      // D3
                currentValues.stepdown = false;                      // 1.10.0, owner W266 1
                currentValues.chunk_threshold_ms = 1000;
                currentValues.max_group_duration = 6;
                currentValues.aligner_backend = 'crispasr';          // D7; 1.10.0: CrispASR aligner
                currentValues.language = 'Japanese';
            }

            // Get scene detector from main dropdown
            currentValues.scene = passState.sceneDetector || 'semantic';

            // Generate Qwen-specific tabs
            this.generateQwenTabs(result.schema, currentValues);

            // Populate preset dropdown
            await this.refreshPresetList();

            // Show modal
            document.getElementById('customizeModal').classList.add('active');

        } catch (error) {
            const errPipeline = passState.isAnimeWhisper
                ? 'Anime-Whisper'
                : (passState.isCohere ? 'Cohere-Transcribe' : 'Qwen3-ASR');
            ErrorHandler.show('Error', `Failed to open ${errPipeline} customize dialog: ` + error);
        }
    },

    generateQwenTabs(schema, currentValues) {
        // 5-tab pipeline-stage layout: Model, Audio, Generation, Alignment, Output
        // Maps to panel IDs: tab-model, tab-quality, tab-segmenter, tab-enhancer, tab-scene
        // tab-context is hidden (empty)
        const tabLabels = {
            'model': 'Model',
            'quality': 'Audio',
            'segmenter': 'Generation',
            'enhancer': 'Alignment',
            'scene': 'Output',
            'context': 'Context'
        };

        // Clear all tab panels and update labels
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene', 'context'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (panel) panel.innerHTML = '';
            const tabBtn = document.querySelector(`[data-tab="${tab}"]`);
            if (tabBtn) {
                tabBtn.textContent = tabLabels[tab];
                // Hide context tab button (empty)
                tabBtn.style.display = tab === 'context' ? 'none' : '';
            }
        });

        // Generate 5 pipeline-stage tabs
        this.generateQwenModelTab('tab-model', schema.model, currentValues);
        this.generateQwenAudioTab('tab-quality', schema.audio, currentValues);
        this.generateQwenGenerationTab('tab-segmenter', schema.generation, currentValues);
        this.generateQwenAlignmentTab('tab-enhancer', schema.alignment, currentValues);
        this.generateQwenOutputTab('tab-scene', schema.output, currentValues);

        // Reset to first tab
        this.switchModalTab('model');
    },

    // ── Tab 1: Model ─────────────────────────────────────────────────
    generateQwenModelTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Model ID dropdown — override options for anime-whisper / cohere
        const modelDef = schemaSection.model_id;
        const passState = this.state[this.state.currentCustomize];
        let modelOptions = modelDef.options;
        let modelDefault = modelDef.default;
        if (passState && passState.isAnimeWhisper) {
            modelOptions = [
                { value: 'litagin/anime-whisper', label: 'litagin/anime-whisper (default, ~4GB VRAM)' },
                { value: 'efwkjn/whisper-ja-anime-v0.3', label: 'efwkjn/whisper-ja-anime-v0.3 (experimental, community #232)' },
            ];
            modelDefault = 'litagin/anime-whisper';
        } else if (passState && passState.isCohere) {
            // v1.8.14 ships a single Cohere variant; finetunes can be added in v1.9.0.
            modelOptions = [
                { value: 'CohereLabs/cohere-transcribe-03-2026', label: 'CohereLabs/cohere-transcribe-03-2026 (gated, ~4-8GB VRAM, preview)' },
            ];
            modelDefault = 'CohereLabs/cohere-transcribe-03-2026';
        }
        // v1.9.3 (owner, 2026-09-17): the window shows the model the ROW has, so
        // there is one answer and it is the one that runs. Before this the window
        // showed its own value while pass_worker took the row's, so a model chosen
        // here was displayed as accepted and then quietly discarded.
        const rowModel = passState && passState.model;
        if (rowModel && !modelOptions.some(o => o.value === rowModel)) {
            // The row offers a few models this window's list does not. Show it
            // rather than silently substituting one of ours, which is how the two
            // came to disagree in the first place.
            modelOptions = modelOptions.concat([{ value: rowModel, label: rowModel }]);
        }

        container.appendChild(this.createTransformersDropdown(
            'model_id', modelDef.label,
            modelOptions,
            rowModel || currentValues.model_id || modelDefault,
            modelDef.description
        ));

        // Language dropdown
        const langDef = schemaSection.language;
        container.appendChild(this.createTransformersDropdown(
            'language', langDef.label,
            langDef.options,
            currentValues.language || langDef.default,
            langDef.description
        ));

        // Context hints textarea
        const contextDef = schemaSection.context;
        const contextControl = document.createElement('div');
        contextControl.className = 'param-control';
        contextControl.dataset.param = 'context';

        const contextLabel = document.createElement('label');
        contextLabel.textContent = contextDef.label;
        contextControl.appendChild(contextLabel);

        const textarea = document.createElement('textarea');
        textarea.className = 'param-text form-control';
        textarea.id = 'hf-context';
        textarea.rows = 3;
        textarea.placeholder = contextDef.placeholder || '';
        textarea.value = currentValues.context || contextDef.default || '';
        if (passState && passState.isAnimeWhisper) {
            textarea.disabled = true;
            textarea.placeholder = 'Not supported by Anime-Whisper (causes hallucinations)';
            textarea.value = '';
        } else if (passState && passState.isCohere) {
            // Cohere does not accept initial-prompt context the way Whisper does;
            // the cohere generator silently ignores the field with a debug log.
            textarea.disabled = true;
            textarea.placeholder = 'Not supported by Cohere-Transcribe (no initial-prompt mechanism)';
            textarea.value = '';
        }
        contextControl.appendChild(textarea);

        const contextDesc = document.createElement('p');
        contextDesc.className = 'param-description';
        contextDesc.textContent = contextDef.description;
        contextControl.appendChild(contextDesc);

        container.appendChild(contextControl);

        // Hardware section (collapsed <details>)
        const details = document.createElement('details');
        details.className = 'param-group-details';
        const summary = document.createElement('summary');
        summary.textContent = 'Hardware';
        details.appendChild(summary);

        const hwContainer = document.createElement('div');
        hwContainer.className = 'details-content';

        const deviceDef = schemaSection.device;
        hwContainer.appendChild(this.createTransformersDropdown(
            'device', deviceDef.label,
            deviceDef.options,
            currentValues.device || deviceDef.default,
            'Compute device (auto will detect GPU availability)'
        ));

        const dtypeDef = schemaSection.dtype;
        hwContainer.appendChild(this.createTransformersDropdown(
            'dtype', dtypeDef.label,
            dtypeDef.options,
            currentValues.dtype || dtypeDef.default,
            'Model precision (auto selects based on hardware)'
        ));

        const attnDef = schemaSection.attn_implementation;
        hwContainer.appendChild(this.createTransformersDropdown(
            'attn_implementation', attnDef.label,
            attnDef.options,
            currentValues.attn_implementation || attnDef.default,
            'Attention implementation (sdpa is fastest on most GPUs)'
        ));

        details.appendChild(hwContainer);
        container.appendChild(details);
    },

    // ── Tab 2: Audio ─────────────────────────────────────────────────
    generateQwenAudioTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Temporal Framing section (before Scene Detection)
        const framerDef = schemaSection.framer;
        if (framerDef) {
            const framerHeader = document.createElement('div');
            framerHeader.className = 'param-group-header';
            framerHeader.textContent = 'Temporal Framing';
            container.appendChild(framerHeader);

            const framerControl = document.createElement('div');
            framerControl.className = 'param-control';
            framerControl.dataset.param = 'framer';

            const framerLabel = document.createElement('label');
            framerLabel.textContent = framerDef.label;
            framerControl.appendChild(framerLabel);

            const framerSelect = document.createElement('select');
            framerSelect.className = 'param-select';
            framerSelect.id = 'hf-framer';
            const currentFramer = currentValues.framer || framerDef.default || 'vad-grouped';
            framerDef.options.forEach(opt => {
                const option = document.createElement('option');
                option.value = opt.value;
                option.textContent = opt.label;
                if (opt.value === currentFramer) option.selected = true;
                framerSelect.appendChild(option);
            });
            framerControl.appendChild(framerSelect);

            const framerDesc = document.createElement('p');
            framerDesc.className = 'param-description';
            framerDesc.textContent = framerDef.description;
            framerControl.appendChild(framerDesc);
            container.appendChild(framerControl);
        }

        // Scene Detection group header
        const sceneHeader = document.createElement('div');
        sceneHeader.className = 'param-group-header';
        sceneHeader.textContent = 'Scene Detection';
        container.appendChild(sceneHeader);

        // Safe Chunking checkbox
        const scDef = schemaSection.safe_chunking;
        const scControl = document.createElement('div');
        scControl.className = 'param-control';
        scControl.dataset.param = 'safe_chunking';

        const scLabel = document.createElement('label');
        scLabel.className = 'checkbox-label';

        const scCheck = document.createElement('input');
        scCheck.type = 'checkbox';
        scCheck.className = 'param-checkbox';
        scCheck.id = 'hf-safe_chunking';
        scCheck.checked = currentValues.safe_chunking !== false;

        const scSpan = document.createElement('span');
        scSpan.textContent = scDef.label;

        scLabel.appendChild(scCheck);
        scLabel.appendChild(scSpan);
        scControl.appendChild(scLabel);

        const scDesc = document.createElement('p');
        scDesc.className = 'param-description';
        scDesc.textContent = scDef.description;
        scControl.appendChild(scDesc);
        container.appendChild(scControl);

        // Custom Scene Bounds (collapsed <details>)
        const boundsDetails = document.createElement('details');
        boundsDetails.className = 'param-group-details';
        const boundsSummary = document.createElement('summary');
        boundsSummary.textContent = 'Custom Scene Bounds';
        boundsDetails.appendChild(boundsSummary);

        const boundsContainer = document.createElement('div');
        boundsContainer.className = 'details-content';

        const minDef = schemaSection.scene_min_duration;
        boundsContainer.appendChild(this.createTransformersSlider(
            'scene_min_duration', minDef.label,
            minDef.min, minDef.max, minDef.step,
            currentValues.scene_min_duration ?? minDef.default,
            minDef.description
        ));

        const maxDef = schemaSection.scene_max_duration;
        boundsContainer.appendChild(this.createTransformersSlider(
            'scene_max_duration', maxDef.label,
            maxDef.min, maxDef.max, maxDef.step,
            currentValues.scene_max_duration ?? maxDef.default,
            maxDef.description
        ));

        // v1.9.2 (CFF2): semantic clustering threshold (scene-change sensitivity)
        const clusterDef = schemaSection.scene_clustering_threshold;
        if (clusterDef) {
            boundsContainer.appendChild(this.createTransformersSlider(
                'scene_clustering_threshold', clusterDef.label,
                clusterDef.min, clusterDef.max, clusterDef.step,
                currentValues.scene_clustering_threshold ?? clusterDef.default,
                clusterDef.description
            ));
        }

        boundsDetails.appendChild(boundsContainer);
        container.appendChild(boundsDetails);

        // VAD Grouping group header
        const vadHeader = document.createElement('div');
        vadHeader.className = 'param-group-header';
        vadHeader.textContent = 'VAD Grouping';
        container.appendChild(vadHeader);

        // Frame Gap Threshold slider — GUI in ms (chunk_threshold_ms); converted to
        // chunk_threshold (seconds) at pack time in api.py.
        const chunkDef = schemaSection.chunk_threshold_ms;
        if (chunkDef) {
            container.appendChild(this.createTransformersSlider(
                'chunk_threshold_ms', chunkDef.label,
                chunkDef.min, chunkDef.max, chunkDef.step,
                currentValues.chunk_threshold_ms ?? chunkDef.default,
                chunkDef.description
            ));
        }

        // Max Group Duration slider
        const grpDef = schemaSection.max_group_duration;
        container.appendChild(this.createTransformersSlider(
            'max_group_duration', grpDef.label,
            grpDef.min, grpDef.max, grpDef.step,
            currentValues.max_group_duration ?? grpDef.default,
            grpDef.description
        ));

        // VAD Settings (collapsed <details>)
        const vadDetails = document.createElement('details');
        vadDetails.className = 'param-group-details';
        const vadSummary = document.createElement('summary');
        vadSummary.textContent = 'VAD Settings';
        vadDetails.appendChild(vadSummary);

        const vadContainer = document.createElement('div');
        vadContainer.className = 'details-content';

        const thrDef = schemaSection.vad_threshold;
        if (thrDef) {  // absent when the pass has no speech segmenter (None)
            vadContainer.appendChild(this.createTransformersSlider(
                'vad_threshold', thrDef.label,
                thrDef.min, thrDef.max, thrDef.step,
                currentValues.vad_threshold ?? thrDef.default,
                thrDef.description
            ));
        }

        const startPadDef = schemaSection.vad_start_pad;
        if (startPadDef) {
            vadContainer.appendChild(this.createTransformersSlider(
                'vad_start_pad', startPadDef.label,
                startPadDef.min, startPadDef.max, startPadDef.step,
                currentValues.vad_start_pad ?? startPadDef.default,
                startPadDef.description
            ));
        }
        const endPadDef = schemaSection.vad_end_pad;
        if (endPadDef) {
            vadContainer.appendChild(this.createTransformersSlider(
                'vad_end_pad', endPadDef.label,
                endPadDef.min, endPadDef.max, endPadDef.step,
                currentValues.vad_end_pad ?? endPadDef.default,
                endPadDef.description
            ));
        }

        // v1.9.0 offline-decoder levers (code-review fix): these four fields
        // were schema-declared (api.py) and mapped end-to-end in pass_worker,
        // but no controls were ever rendered — the GUI tuning path did not
        // exist. Rendered here inside VAD Settings; collection is generic
        // over .param-control elements, so no collector changes are needed.
        const decDef = schemaSection.vad_decoder;
        if (decDef) {
            const decControl = document.createElement('div');
            decControl.className = 'param-control';
            decControl.dataset.param = 'vad_decoder';

            const decLabel = document.createElement('label');
            decLabel.textContent = decDef.label;
            decControl.appendChild(decLabel);

            const decSelect = document.createElement('select');
            decSelect.className = 'param-select';
            // Fallback = WhisperSeg's own default (hysteresis); the schema normally supplies it.
            const currentDec = currentValues.vad_decoder || decDef.default || 'hysteresis';
            decDef.options.forEach(opt => {
                const option = document.createElement('option');
                option.value = opt.value;
                option.textContent = opt.label;
                if (opt.value === currentDec) option.selected = true;
                decSelect.appendChild(option);
            });
            decControl.appendChild(decSelect);

            const decDesc = document.createElement('p');
            decDesc.className = 'param-description';
            decDesc.textContent = decDef.description;
            decControl.appendChild(decDesc);
            vadContainer.appendChild(decControl);
        }
        for (const leverKey of ['vad_grow_floor', 'vad_gap_merge_ms', 'max_speech_duration']) {
            const leverDef = schemaSection[leverKey];
            if (leverDef) {
                vadContainer.appendChild(this.createTransformersSlider(
                    leverKey, leverDef.label,
                    leverDef.min, leverDef.max, leverDef.step,
                    currentValues[leverKey] ?? leverDef.default,
                    leverDef.description
                ));
            }
        }

        vadDetails.appendChild(vadContainer);
        container.appendChild(vadDetails);

        // ─ Speech Enhancement Mode (enhance-for-vad) ─
        // Only shown when a non-passthrough speech enhancer is selected on the pass card.
        // Only effective for Qwen pipeline (pass_worker.py enforces this).
        const passKey = this.state.currentCustomize;
        const passState = passKey ? this.state[passKey] : null;
        const currentEnhancer = passState ? (passState.speechEnhancer || 'none') : 'none';
        if (currentEnhancer !== 'none' && currentEnhancer !== '') {
            const efvHeader = document.createElement('div');
            efvHeader.className = 'param-group-header';
            efvHeader.textContent = 'Speech Enhancement Mode';
            container.appendChild(efvHeader);

            const efvControl = document.createElement('div');
            efvControl.className = 'efv-control';  // Not .param-control — collected manually

            const efvLabel = document.createElement('label');
            efvLabel.className = 'checkbox-label';

            const efvCheck = document.createElement('input');
            efvCheck.type = 'checkbox';
            efvCheck.className = 'param-checkbox';
            efvCheck.id = 'modal-enhance-for-vad';
            efvCheck.checked = passState ? !!passState.enhanceForVad : false;

            const efvSpan = document.createElement('span');
            efvSpan.textContent = 'Use enhanced audio for VAD framing only';

            efvLabel.appendChild(efvCheck);
            efvLabel.appendChild(efvSpan);
            efvControl.appendChild(efvLabel);

            const efvDesc = document.createElement('p');
            efvDesc.className = 'param-description';
            efvDesc.textContent =
                'Enhanced audio drives VAD segment boundaries; original (non-enhanced) ' +
                'audio is fed to the ASR model. Prevents enhancement artifacts from ' +
                'degrading transcription while still benefiting from cleaner VAD. ' +
                'Requires a non-passthrough speech enhancer (e.g. zipenhancer, htdemucs).';
            efvControl.appendChild(efvDesc);
            container.appendChild(efvControl);
        }
    },

    // ── Tab 3: Generation ────────────────────────────────────────────
    generateQwenGenerationTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Text Generation group header
        const genHeader = document.createElement('div');
        genHeader.className = 'param-group-header';
        genHeader.textContent = 'Text Generation';
        container.appendChild(genHeader);

        // Batch size slider
        const batchDef = schemaSection.batch_size;
        container.appendChild(this.createTransformersSlider(
            'batch_size', batchDef.label,
            batchDef.min, batchDef.max, batchDef.step,
            currentValues.batch_size ?? batchDef.default,
            batchDef.description
        ));

        // Max new tokens slider
        const tokensDef = schemaSection.max_new_tokens;
        container.appendChild(this.createTransformersSlider(
            'max_new_tokens', tokensDef.label,
            tokensDef.min, tokensDef.max, tokensDef.step,
            currentValues.max_new_tokens ?? tokensDef.default,
            tokensDef.description
        ));

        // v1.9.4: anime-whisper only (the schema carries it only for that backend)
        const lsDef = schemaSection.leading_silence_ms;
        if (lsDef) {
            container.appendChild(this.createTransformersSlider(
                'leading_silence_ms', lsDef.label,
                lsDef.min, lsDef.max, lsDef.step,
                currentValues.leading_silence_ms ?? lsDef.default,
                lsDef.description
            ));
        }

        // Generation Safety (collapsed <details>)
        const safetyDetails = document.createElement('details');
        safetyDetails.className = 'param-group-details';
        const safetySummary = document.createElement('summary');
        safetySummary.textContent = 'Generation Safety';
        safetyDetails.appendChild(safetySummary);

        const safetyContainer = document.createElement('div');
        safetyContainer.className = 'details-content';

        const rpDef = schemaSection.repetition_penalty;
        safetyContainer.appendChild(this.createTransformersSlider(
            'repetition_penalty', rpDef.label,
            rpDef.min, rpDef.max, rpDef.step,
            currentValues.repetition_penalty ?? rpDef.default,
            rpDef.description
        ));

        const mtDef = schemaSection.max_tokens_per_audio_second;
        safetyContainer.appendChild(this.createTransformersSlider(
            'max_tokens_per_audio_second', mtDef.label,
            mtDef.min, mtDef.max, mtDef.step,
            currentValues.max_tokens_per_audio_second ?? mtDef.default,
            mtDef.description
        ));

        safetyDetails.appendChild(safetyContainer);
        container.appendChild(safetyDetails);
    },

    // ── Tab 4: Alignment ─────────────────────────────────────────────
    generateQwenAlignmentTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // ─ Forced Aligner section ─
        const alignerHeader = document.createElement('div');
        alignerHeader.className = 'param-group-header';
        alignerHeader.textContent = 'Forced Aligner';
        container.appendChild(alignerHeader);

        // Aligner backend dropdown
        const abDef = schemaSection.aligner_backend;
        container.appendChild(this.createTransformersDropdown(
            'aligner_backend', abDef.label,
            abDef.options,
            currentValues.aligner_backend || abDef.default,
            abDef.description
        ));

        // Aligner model dropdown: the models of the chosen backend (1.10.0: each option
        // names its backend, "crispasr" or "qwen3"; the list is rebuilt when the backend changes).
        const aiDef = schemaSection.aligner_id;
        const backendOf = (value) => {
            const opt = aiDef.options.find(o => o.value === value);
            return opt ? opt.backend : null;
        };
        const startBackend = currentValues.aligner_backend || abDef.default;
        let startAligner = currentValues.aligner_id || aiDef.default;
        if (backendOf(startAligner) !== startBackend) {
            const first = aiDef.options.find(o => o.backend === startBackend);
            startAligner = first ? first.value : aiDef.default;
        }
        container.appendChild(this.createTransformersDropdown(
            'aligner_id', aiDef.label,
            aiDef.options,
            startAligner,
            'Aligner model for word-level timestamps'
        ));

        // 3-minute limit note (the PyTorch Qwen3 ForcedAligner only)
        const noteDiv = document.createElement('div');
        noteDiv.className = 'param-note';
        noteDiv.innerHTML = 'ForcedAligner has a <strong>3-minute segment limit</strong>. ' +
            'Enable Safe Chunking (Audio tab) to enforce scene boundaries.';
        container.appendChild(noteDiv);

        const abSelect = container.querySelector('[data-param="aligner_backend"] .param-select');
        const aiSelect = container.querySelector('[data-param="aligner_id"] .param-select');
        const fillAlignerModels = () => {
            if (!abSelect || !aiSelect) return;
            const backend = abSelect.value;
            const keep = aiSelect.value;
            const options = aiDef.options.filter(o => o.backend === backend);
            aiSelect.replaceChildren(...options.map(o => {
                const option = document.createElement('option');
                option.value = o.value;
                option.textContent = o.label;
                return option;
            }));
            if (options.some(o => o.value === keep)) aiSelect.value = keep;
        };
        fillAlignerModels();

        // ─ Text Cleaner section ─
        const cleanerHeader = document.createElement('div');
        cleanerHeader.className = 'param-group-header';
        cleanerHeader.textContent = 'Text Cleaner';
        container.appendChild(cleanerHeader);

        const acDef = schemaSection.assembly_cleaner;
        container.appendChild(this.createTransformersDropdown(
            'assembly_cleaner', acDef.label,
            acDef.options,
            currentValues.assembly_cleaner || acDef.default,
            acDef.description
        ));

        // ─ Timestamp Resolution section ─
        const tsHeader = document.createElement('div');
        tsHeader.className = 'param-group-header';
        tsHeader.textContent = 'Timestamp Resolution';
        container.appendChild(tsHeader);

        const tsDef = schemaSection.timestamp_mode;
        container.appendChild(this.createTransformersDropdown(
            'timestamp_mode', tsDef.label,
            tsDef.options,
            currentValues.timestamp_mode || tsDef.default,
            tsDef.description
        ));

        // ─ Timing Model section (1.10.0, item 12) ─ shown in every timestamp mode: without
        // an aligner it still moves each subtitle's start to where the speech starts.
        const tmDef = schemaSection.timing_model;
        if (tmDef) {
            const tmHeader = document.createElement('div');
            tmHeader.className = 'param-group-header';
            tmHeader.textContent = 'Timing Model';
            container.appendChild(tmHeader);
            container.appendChild(this.createTransformersDropdown(
                'timing_model', tmDef.label,
                tmDef.options,
                currentValues.timing_model || tmDef.default,
                tmDef.description
            ));
        }

        // ─ Step-Down Retry section ─
        const sdHeader = document.createElement('div');
        sdHeader.className = 'param-group-header';
        sdHeader.textContent = 'Step-Down Retry';
        container.appendChild(sdHeader);

        // Step-down checkbox
        const sdDef = schemaSection.stepdown;
        const sdControl = document.createElement('div');
        sdControl.className = 'param-control';
        sdControl.dataset.param = 'stepdown';

        const sdLabel = document.createElement('label');
        sdLabel.className = 'checkbox-label';

        const sdCheck = document.createElement('input');
        sdCheck.type = 'checkbox';
        sdCheck.className = 'param-checkbox';
        sdCheck.id = 'hf-stepdown';
        sdCheck.checked = currentValues.stepdown !== false;

        const sdSpan = document.createElement('span');
        sdSpan.textContent = sdDef.label;

        sdLabel.appendChild(sdCheck);
        sdLabel.appendChild(sdSpan);
        sdControl.appendChild(sdLabel);

        const sdDesc = document.createElement('p');
        sdDesc.className = 'param-description';
        sdDesc.textContent = sdDef.description;
        sdControl.appendChild(sdDesc);
        container.appendChild(sdControl);

        // Tier 1 slider
        const t1Def = schemaSection.stepdown_initial_group;
        container.appendChild(this.createTransformersSlider(
            'stepdown_initial_group', t1Def.label,
            t1Def.min, t1Def.max, t1Def.step,
            currentValues.stepdown_initial_group ?? t1Def.default,
            t1Def.description
        ));

        // Tier 2 slider
        const t2Def = schemaSection.stepdown_fallback_group;
        container.appendChild(this.createTransformersSlider(
            'stepdown_fallback_group', t2Def.label,
            t2Def.min, t2Def.max, t2Def.step,
            currentValues.stepdown_fallback_group ?? t2Def.default,
            t2Def.description
        ));

        // Mode-awareness: hide irrelevant sections based on framer and timestamp mode
        const passKey = this.state.currentCustomize;

        // Helper: hide/show aligner + step-down based on timestamp_mode
        const alignerElements = [
            alignerHeader,
            container.querySelector('[data-param="aligner_backend"]'),
            container.querySelector('[data-param="aligner_id"]'),
            noteDiv,
        ];
        const stepdownElements = [
            sdHeader, sdControl,
            container.querySelector('[data-param="stepdown_initial_group"]'),
            container.querySelector('[data-param="stepdown_fallback_group"]'),
        ];

        const updateVisibility = () => {
            const tsSelect = container.querySelector('[data-param="timestamp_mode"] .param-select');
            const tsVal = tsSelect ? tsSelect.value : '';

            // vad_only: aligner is not loaded (G1), step-down is N/A
            const hideAligner = (tsVal === 'vad_only');
            const hideStepdown = (tsVal === 'vad_only');

            alignerElements.forEach(el => { if (el) el.style.display = hideAligner ? 'none' : ''; });
            stepdownElements.forEach(el => { if (el) el.style.display = hideStepdown ? 'none' : ''; });
            // No model list for "None"; the 3-minute note is the PyTorch ForcedAligner's.
            const backendVal = abSelect ? abSelect.value : '';
            const aiControl = container.querySelector('[data-param="aligner_id"]');
            if (!hideAligner && aiControl) aiControl.style.display = backendVal === 'none' ? 'none' : '';
            if (!hideAligner) noteDiv.style.display = backendVal === 'qwen3' ? '' : 'none';

            // Also hide step-down for fixed-boundary framers (srt-source, manual)
            if (!hideStepdown && passKey) {
                const framerSelect = document.getElementById(`${passKey}-framer`);
                const framerVal = framerSelect ? framerSelect.value : '';
                if (framerVal === 'srt-source' || framerVal === 'manual') {
                    stepdownElements.forEach(el => { if (el) el.style.display = 'none'; });
                }
            }
        };

        // Listen for timestamp_mode changes
        const tsDropdown = container.querySelector('[data-param="timestamp_mode"] .param-select');
        if (tsDropdown) {
            tsDropdown.addEventListener('change', updateVisibility);
        }
        // And for the aligner backend: its model list, then what is shown
        if (abSelect) {
            abSelect.addEventListener('change', () => { fillAlignerModels(); updateVisibility(); });
        }

        // Initial visibility
        updateVisibility();
    },

    // ── Tab 5: Output ────────────────────────────────────────────────
    generateQwenOutputTab(tabId, schemaSection, currentValues) {
        const container = document.getElementById(tabId);

        // Subtitle Formatting group header
        const fmtHeader = document.createElement('div');
        fmtHeader.className = 'param-group-header';
        fmtHeader.textContent = 'Subtitle Formatting';
        container.appendChild(fmtHeader);

        // Regroup mode dropdown (O1)
        const regroupDef = schemaSection.regroup_mode;
        if (regroupDef) {
            container.appendChild(this.createTransformersDropdown(
                'regroup_mode', regroupDef.label,
                regroupDef.options,
                currentValues.regroup_mode || regroupDef.default,
                regroupDef.description
            ));
        }

        // Post-processing preset dropdown
        const presetDef = schemaSection.postprocess_preset;
        container.appendChild(this.createTransformersDropdown(
            'postprocess_preset', presetDef.label,
            presetDef.options,
            currentValues.postprocess_preset || presetDef.default,
            presetDef.description
        ));
    },

    generateModelTab(tabId, currentModel, currentDevice, pipeline) {
        const container = document.getElementById(tabId);

        // Get allowed models for this pipeline
        const allowedModels = this.pipelineModelCompatibility[pipeline] || ['large-v2', 'large-v3'];

        // Model selection
        const modelControl = document.createElement('div');
        modelControl.className = 'param-control';
        modelControl.dataset.param = 'model_name';

        const modelLabel = document.createElement('label');
        modelLabel.textContent = 'Model';
        modelControl.appendChild(modelLabel);

        const modelSelect = document.createElement('select');
        modelSelect.className = 'param-select form-select';
        modelSelect.id = 'model-select';

        // Must contain every value any pipeline's pipelineModelCompatibility list can
        // name. This table is filtered by that list a few lines below, so a model present
        // in the compatibility list but missing HERE cannot be shown -- and because
        // generateModelTab then falls back to allowedModels[0], the dialog would silently
        // offer large-v2 in its place and applyCustomization would sync that back over the
        // row. That is exactly what happened to whisper-ja-1.5B-ct2 when it was added to
        // pipelineModelCompatibility.balanced without being added here.
        const allModelOptions = [
            { value: 'turbo', label: 'Turbo (Fastest)' },
            { value: 'large-v2', label: 'Large-v2 (Balanced)' },
            { value: 'large-v3', label: 'Large-v3 (Latest)' },
            { value: 'TransWithAI/whisper-ja-1.5B-ct2', label: 'whisper-ja-1.5B (CT2, JA)' },
            { value: 'kotoba-tech/kotoba-whisper-v2.0-faster', label: 'Kotoba-faster-2.0 (Japanese)' },
            { value: 'RoachLin/kotoba-whisper-v2.2-faster', label: 'Kotoba-faster-2.2 (Japanese)' }
        ];

        // Filter to only allowed models for this pipeline
        const modelOptions = allModelOptions.filter(opt => allowedModels.includes(opt.value));

        // Validate current model - if not allowed, use first allowed
        let selectedModel = currentModel;
        if (!allowedModels.includes(currentModel)) {
            selectedModel = allowedModels[0];
        }

        modelOptions.forEach(opt => {
            const option = document.createElement('option');
            option.value = opt.value;
            option.textContent = opt.label;
            if (opt.value === selectedModel) option.selected = true;
            modelSelect.appendChild(option);
        });

        modelControl.appendChild(modelSelect);

        const modelDesc = document.createElement('p');
        modelDesc.className = 'param-description';
        if (pipeline === 'fidelity') {
            modelDesc.textContent = 'Whisper model for transcription. Turbo is fastest, Large-v3 is most accurate.';
        } else {
            modelDesc.textContent = 'Whisper model for transcription. Large-v3 is most accurate. (Turbo not supported with faster-whisper)';
        }
        modelControl.appendChild(modelDesc);

        container.appendChild(modelControl);

        // Device selection
        const deviceControl = document.createElement('div');
        deviceControl.className = 'param-control';
        deviceControl.dataset.param = 'device';

        const deviceLabel = document.createElement('label');
        deviceLabel.textContent = 'Device';
        deviceControl.appendChild(deviceLabel);

        const deviceSelect = document.createElement('select');
        deviceSelect.className = 'param-select form-select';
        deviceSelect.id = 'device-select';

        const deviceOptions = [
            { value: 'auto', label: 'Auto (the GPU when one can be used, else the CPU)' },
            { value: 'cuda', label: 'NVIDIA GPU (CUDA)' },
            { value: 'cpu', label: 'CPU (not accelerated)' }
        ];

        deviceOptions.forEach(opt => {
            const option = document.createElement('option');
            option.value = opt.value;
            option.textContent = opt.label;
            if (opt.value === currentDevice) option.selected = true;
            deviceSelect.appendChild(option);
        });

        deviceControl.appendChild(deviceSelect);

        const deviceDesc = document.createElement('p');
        deviceDesc.className = 'param-description';
        deviceDesc.textContent = 'Where this runs. An NVIDIA GPU (CUDA) is much faster than the CPU (not accelerated).';
        deviceControl.appendChild(deviceDesc);

        container.appendChild(deviceControl);
    },

    switchModalTab(tabName) {
        // Update tab buttons
        document.querySelectorAll('.modal-tab').forEach(tab => {
            tab.classList.toggle('active', tab.dataset.tab === tabName);
        });

        // Update tab panels
        document.querySelectorAll('.modal-tab-panel').forEach(panel => {
            panel.classList.toggle('active', panel.id === `tab-${tabName}`);
        });
    },

    // AUDIT FIX: Enhanced type inference that checks metadata first
    inferType(value, paramName = null) {
        // Check metadata for explicit type first (most reliable)
        if (paramName && this.parameterMetadata[paramName]) {
            const metadata = this.parameterMetadata[paramName];
            if (metadata.type) {
                return metadata.type === 'boolean' ? 'bool' : metadata.type;
            }
        }

        // Fall back to runtime type inference
        if (typeof value === 'boolean') return 'bool';
        if (typeof value === 'number') {
            return Number.isInteger(value) ? 'int' : 'float';
        }
        if (typeof value === 'string') return 'str';
        if (Array.isArray(value)) return 'array';
        return 'str';
    },

    generateParamControl(param, value, defaultValue) {
        const container = document.createElement('div');
        container.className = 'param-control';
        container.dataset.param = param.name;
        container.dataset.originalType = param.type;  // Store original type for conversion

        const label = document.createElement('label');
        label.textContent = param.name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        container.appendChild(label);

        let input;
        const type = param.type;
        const constraints = param.constraints || {};

        // AUDIT FIX: Special handling for array-capable parameters (temperature, suppress_tokens)
        const arrayCapableParams = ['temperature', 'suppress_tokens'];
        if (arrayCapableParams.includes(param.name)) {
            // Create text input with format hint for array values
            input = document.createElement('input');
            input.type = 'text';
            input.className = 'param-text param-array-input';

            // Display value
            const displayValue = value !== undefined ? value : defaultValue;
            if (Array.isArray(displayValue)) {
                input.value = JSON.stringify(displayValue);
            } else if (displayValue !== null && displayValue !== undefined) {
                // Single value - show as-is, will be parsed appropriately
                input.value = String(displayValue);
            } else {
                input.value = '';
            }

            // Set placeholder with format hint
            if (param.name === 'temperature') {
                input.placeholder = 'e.g., [0.0, 0.2, 0.4] or 0.0';
                input.title = 'Temperature for sampling. Use array for fallback temperatures: [0.0, 0.2, 0.4]';
            } else if (param.name === 'suppress_tokens') {
                input.placeholder = 'e.g., [1, 2, 3] or leave empty';
                input.title = 'Token IDs to suppress. Use array format: [1, 2, 3]. Leave empty for default.';
            }

            // Mark as array type for proper parsing
            container.dataset.originalType = 'array';

            container.appendChild(input);

            // Add format hint description
            const hint = document.createElement('p');
            hint.className = 'param-description param-format-hint';
            hint.textContent = param.name === 'temperature'
                ? 'Single value or array of fallback temperatures (e.g., [0.0, 0.2, 0.4])'
                : 'Array of token IDs to suppress (e.g., [1, 2, 3]). Empty for defaults.';
            container.appendChild(hint);

            return container;
        }

        if (type === 'bool' || type === 'boolean') {
            // Checkbox for boolean
            input = document.createElement('input');
            input.type = 'checkbox';
            input.checked = value !== undefined ? value : defaultValue;
            input.className = 'param-checkbox';
        } else if (type === 'float' || type === 'number') {
            // Slider + number input for float
            const wrapper = document.createElement('div');
            wrapper.className = 'param-slider-wrapper';

            const slider = document.createElement('input');
            slider.type = 'range';
            slider.className = 'param-slider';
            slider.min = constraints.ge !== undefined ? constraints.ge : 0;
            slider.max = constraints.le !== undefined ? constraints.le : 1;
            slider.step = constraints.step !== undefined ? constraints.step : (type === 'float' ? 0.01 : 1);
            slider.value = value !== undefined ? value : defaultValue;

            const numberInput = document.createElement('input');
            numberInput.type = 'number';
            numberInput.className = 'param-number';
            numberInput.min = slider.min;
            numberInput.max = slider.max;
            numberInput.step = slider.step;
            numberInput.value = slider.value;

            // Sync slider and number
            slider.addEventListener('input', () => {
                numberInput.value = slider.value;
            });
            numberInput.addEventListener('input', () => {
                slider.value = numberInput.value;
            });

            wrapper.appendChild(slider);
            wrapper.appendChild(numberInput);
            input = wrapper;
            input._getValue = () => parseFloat(numberInput.value);
        } else if (type === 'int' || type === 'integer') {
            // Number input for int
            input = document.createElement('input');
            input.type = 'number';
            input.className = 'param-number';
            input.min = constraints.ge !== undefined ? constraints.ge : 0;
            input.max = constraints.le !== undefined ? constraints.le : 9999;
            input.step = constraints.step !== undefined ? constraints.step : 1;
            input.value = value !== undefined ? value : defaultValue;
        } else if (type === 'str' || type === 'string') {
            // Text input for string
            input = document.createElement('input');
            input.type = 'text';
            input.className = 'param-text';
            input.value = value !== undefined ? value : (defaultValue || '');
        } else if (Array.isArray(param.enum)) {
            // Dropdown for enum
            input = document.createElement('select');
            input.className = 'param-select';
            param.enum.forEach(opt => {
                const option = document.createElement('option');
                option.value = opt;
                option.textContent = opt;
                if (opt === value || opt === defaultValue) option.selected = true;
                input.appendChild(option);
            });
        } else {
            // Default to text
            input = document.createElement('input');
            input.type = 'text';
            input.className = 'param-text';
            // Use JSON.stringify for arrays to preserve brackets, String for others
            const displayValue = value !== undefined ? value : (defaultValue || '');
            if (Array.isArray(displayValue)) {
                input.value = JSON.stringify(displayValue);
            } else {
                input.value = String(displayValue);
            }
        }

        if (input.tagName) {
            input.dataset.default = defaultValue;
            container.appendChild(input);
        } else {
            // For wrapper elements
            input.dataset = { default: defaultValue };
            container.appendChild(input);
        }

        // Description
        if (param.description) {
            const desc = document.createElement('p');
            desc.className = 'param-description';
            desc.textContent = param.description;
            container.appendChild(desc);
        }

        return container;
    },

    // AUDIT FIX: Validate and clamp parameter values against metadata constraints
    validateAndClampValue(paramName, value, originalType) {
        const metadata = this.parameterMetadata[paramName];
        if (!metadata) return value;  // No metadata, pass through

        // Skip validation for arrays (temperature can be array)
        if (Array.isArray(value)) {
            // Validate each element in array if it's numeric
            if (metadata.ge !== undefined || metadata.le !== undefined) {
                return value.map(v => {
                    if (typeof v === 'number') {
                        let clamped = v;
                        if (metadata.ge !== undefined && v < metadata.ge) clamped = metadata.ge;
                        if (metadata.le !== undefined && v > metadata.le) clamped = metadata.le;
                        return clamped;
                    }
                    return v;
                });
            }
            return value;
        }

        // Validate numeric values
        if (typeof value === 'number' && !isNaN(value)) {
            let clamped = value;
            let wasClamped = false;

            if (metadata.ge !== undefined && value < metadata.ge) {
                clamped = metadata.ge;
                wasClamped = true;
            }
            if (metadata.le !== undefined && value > metadata.le) {
                clamped = metadata.le;
                wasClamped = true;
            }

            if (wasClamped) {
                console.warn(`Parameter '${paramName}': value ${value} clamped to ${clamped} (range: ${metadata.ge}-${metadata.le})`);
            }

            // Ensure integer types stay as integers
            if (originalType === 'int' || originalType === 'integer') {
                return Math.round(clamped);
            }
            return clamped;
        }

        // Convert empty strings to null for optional string params
        if (typeof value === 'string' && value.trim() === '') {
            const optionalStringParams = ['initial_prompt', 'prefix', 'hotwords', 'prompt', 'prepend_punctuations', 'append_punctuations', 'clip_timestamps'];
            if (optionalStringParams.includes(paramName)) {
                return null;
            }
        }

        return value;
    },

    applyCustomization(closeAfter = false) {
        try {
            const passKey = this.state.currentCustomize;
            if (!passKey) {
                ConsoleManager.log('Apply failed: No pass selected for customization', 'error');
                return false;
            }

            const passState = this.state[passKey];
            if (!passState) {
                ConsoleManager.log(`Apply failed: Invalid pass key "${passKey}"`, 'error');
                return false;
            }

            // Handle Transformers separately
            if (passState.isTransformers) {
                return this.applyTransformersCustomization(passKey, closeAfter);
            }

        // Non-Transformers pipeline customization (new tab structure)
        const fullParams = {};
        const enhancerParams = {};  // Separate namespace — enhancer params (device, model)
                                    // must NOT leak into ASR params (key name collision)
        const validationWarnings = [];

        // Collect values from all tab panels (includes context tab for Qwen).
        // Enhancer tab params are routed to a separate dict because neural
        // enhancer backends (zipenhancer and the others) expose
        // "device" and "model" keys that collide with the ASR model tab's
        // identically-named keys. The enhancer backend receives its config
        // via --passN-speech-enhancer, not via --passN-params.
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene', 'context'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (!panel) return;

            // A ChronosJAV (Qwen-family) window puts its Alignment tab in the 'enhancer' panel
            // (generateQwenTabs): those are pass settings, not enhancer settings, so they go
            // with the rest. Before 1.10.0 they were set aside here and never reached the run.
            const target = (tab === 'enhancer' && !passState.isQwen) ? enhancerParams : fullParams;

            // Collect standard param-control values
            panel.querySelectorAll('.param-control').forEach(control => {
                const paramName = control.dataset.param;
                const originalType = control.dataset.originalType;
                let value;

                // Find the input element
                const checkbox = control.querySelector('.param-checkbox');
                const slider = control.querySelector('.param-slider');
                const number = control.querySelector('.param-number');
                const text = control.querySelector('.param-text');
                const select = control.querySelector('.param-select');

                if (checkbox) {
                    value = checkbox.checked;
                } else if (slider && number) {
                    // Slider with linked number input — branch on declared type
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(number.value, 10);
                    } else {
                        value = parseFloat(number.value);
                    }
                } else if (slider) {
                    // Slider without number input (fallback)
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(slider.value, 10);
                    } else {
                        value = parseFloat(slider.value);
                    }
                } else if (number) {
                    // Use original type for proper conversion
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(number.value);
                    } else {
                        value = parseFloat(number.value);
                    }
                } else if (text) {
                    // Convert back to original type
                    const rawValue = text.value;
                    if (originalType === 'array') {
                        // Parse array from string representation
                        try {
                            // Try JSON parse first (handles "[0, 0.2, 0.4]")
                            const parsed = JSON.parse(rawValue);
                            // Ensure result is actually an array
                            if (Array.isArray(parsed)) {
                                value = parsed;
                            } else {
                                // Single value parsed - wrap in array
                                value = [parsed];
                            }
                        } catch {
                            // Fallback: split by comma and convert to numbers
                            if (rawValue.trim()) {
                                value = rawValue.split(',').map(s => {
                                    const trimmed = s.trim();
                                    const num = parseFloat(trimmed);
                                    return isNaN(num) ? trimmed : num;
                                });
                            } else {
                                // Empty string for array - use default or empty array
                                value = [];
                            }
                        }
                    } else if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(rawValue) || 0;
                    } else if (originalType === 'float' || originalType === 'number') {
                        value = parseFloat(rawValue) || 0;
                    } else {
                        value = rawValue;
                    }
                } else if (select) {
                    // Convert select values based on original type
                    const rawValue = select.value;
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(rawValue);
                    } else if (originalType === 'float' || originalType === 'number') {
                        value = parseFloat(rawValue);
                    } else {
                        value = rawValue;
                    }
                }

                // AUDIT FIX: Validate and clamp value against metadata constraints
                if (value !== undefined) {
                    const originalValue = value;
                    value = this.validateAndClampValue(paramName, value, originalType);

                    // Track if value was modified
                    if (value !== originalValue && typeof originalValue === 'number') {
                        validationWarnings.push(`${paramName}: ${originalValue} -> ${value}`);
                    }

                    // Store validated value (skip null for optional params that were empty)
                    if (value !== null) {
                        target[paramName] = value;
                    }
                }
            });

            // Collect backend selector values (used in segmenter, enhancer, scene tabs)
            panel.querySelectorAll('.backend-selector').forEach(select => {
                const paramName = select.dataset.param;
                if (paramName && select.value) {
                    target[paramName] = select.value;
                }
            });

            // Collect checkbox-list values (used for FFmpeg DSP effects)
            panel.querySelectorAll('.checkbox-list').forEach(list => {
                const paramName = list.dataset.param;
                if (paramName) {
                    const selectedValues = [];
                    list.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => {
                        selectedValues.push(cb.value);
                    });
                    target[paramName] = selectedValues;
                }
            });
        });

        // Log validation warnings if any
        if (validationWarnings.length > 0) {
            ConsoleManager.log(`Clamped ${validationWarnings.length} out-of-range values`, 'warn');
            console.log('Validation adjustments:', validationWarnings);
        }

        // Store full params in pass state and mark as customized
        this.state[passKey].params = fullParams;
        this.state[passKey].customized = true;

        // Sync scene_detection_method to state and dropdown (bidirectional sync)
        if (fullParams.scene_detection_method) {
            this.state[passKey].sceneDetector = fullParams.scene_detection_method;
            // Also update the Ensemble tab dropdown UI
            const dropdownId = passKey === 'pass1' ? 'pass1-scene' : 'pass2-scene';
            const dropdown = document.getElementById(dropdownId);
            if (dropdown) dropdown.value = fullParams.scene_detection_method;
        }

        // v1.9.3: sync model_name to the row, the same bidirectional sync the scene
        // detector gets above. For the legacy pipelines the MODAL wins at run time --
        // pass_worker applies the row's --passN-model via _apply_gui_overrides and THEN
        // the modal's params via apply_custom_params, whose MODEL_PARAMS includes
        // model_name -- so without this the row displayed a model the run would not use.
        //
        // Only for legacy, because those modals use the param name 'model_name'.
        // The Transformers and Qwen modals use 'model_id' and so never reach this
        // branch. For them pass_worker sets hf_model_id / qwen_model_id from
        // pass_config["model"] -- the ROW -- so the row is what runs. The Qwen
        // family is handled in its own branch below (v1.9.3), which writes the
        // window's choice onto the row so the two cannot disagree. Transformers
        // still has the older behaviour: its window shows its own model while the
        // row is what runs. Same shape, not yet done.
        //
        // The guard matters. Both sides filter by pipelineModelCompatibility, but the
        // modal filters a SECOND table (allModelOptions in generateModelTab) that the row
        // does not, so the two can still diverge if a model is added to one and not the
        // other. When they diverge the modal shows allowedModels[0] instead, and without
        // this guard that substitute would be written silently over the user's row choice.
        // Assigning an absent value to a <select> is ignored, so syncing unconditionally
        // would also leave the row and the state disagreeing.
        if (fullParams.model_name && !passState.isTransformers && !passState.isQwen) {
            const modelDropdown = document.getElementById(`${passKey}-model`);
            if (modelDropdown) {
                const offered = Array.from(modelDropdown.options)
                    .some(o => o.value === fullParams.model_name);
                if (offered) {
                    modelDropdown.value = fullParams.model_name;
                    this.state[passKey].model = fullParams.model_name;
                } else {
                    ConsoleManager.log(
                        `Pass ${passKey === 'pass1' ? '1' : '2'}: the settings window chose ` +
                        `the model "${fullParams.model_name}", which is not in the list for ` +
                        `${this.pipelineLabel(passKey)}. The list still shows ` +
                        `"${modelDropdown.value}", but the run will use ` +
                        `"${fullParams.model_name}".`, 'warn');
                }
            }
        }

        // v1.9.3 (owner, 2026-09-17): the Qwen family's window uses the param name
        // 'model_id', so it never reached the branch above and a model chosen there
        // was shown as accepted and then discarded -- pass_worker sets qwen_model_id
        // from the ROW. Now the window writes back to the row, so the row stays the
        // single answer and the user's choice is the one that runs. Same guard as
        // above: a value the row does not offer is reported rather than lost, since
        // assigning an absent value to a <select> does nothing.
        if (fullParams.model_id && passState.isQwen) {
            const modelDropdown = document.getElementById(`${passKey}-model`);
            if (modelDropdown) {
                const offered = Array.from(modelDropdown.options)
                    .some(o => o.value === fullParams.model_id);
                if (offered) {
                    modelDropdown.value = fullParams.model_id;
                    this.state[passKey].model = fullParams.model_id;
                } else {
                    ConsoleManager.log(
                        `Pass ${passKey === 'pass1' ? '1' : '2'}: the settings window chose ` +
                        `the model "${fullParams.model_id}", which is not in the list for ` +
                        `${this.pipelineLabel(passKey)}, so the list still shows ` +
                        `"${modelDropdown.value}" and that is what will run. Pick the ` +
                        `model in the row instead.`, 'warn');
                }
            }
        }

        // Sync framer from modal to state (Qwen only)
        if (fullParams.framer && this.state[passKey].isQwen) {
            this.state[passKey].framer = fullParams.framer;
        }

        // Sync enhance-for-vad from modal checkbox to state (Qwen only, not a qwen-param)
        const efvCheck = document.getElementById('modal-enhance-for-vad');
        if (efvCheck !== null) {
            this.state[passKey].enhanceForVad = efvCheck.checked;
        }

        // Repaint the row so its tick box shows what was just applied. Writing
        // the state is not enough: the row is only redrawn when something asks
        // it to, so without this the window said "on", the row said "off", and
        // the run used the value from the window (owner's GUI test A4).
        this.updateEnhanceForVadCheckbox(passKey);

        // A ChronosJAV pass's aligner and timing model may have changed (1.10.0).
        if (passState.isQwen) this.updateCrispasrStatus(passKey);

        // A CrispASR pass's Timing tab (1.10.1; owner W413 2): kept apart from the params (it is sent as
        // --passN-word-timestamps); null when it names the pipeline's default. The status panel then shows
        // the aligner line when the aligner is chosen.
        if (passState.isCrispasr) {
            const wordTimestamps = document.getElementById('crispasrWordTimestamps');
            if (wordTimestamps) {
                passState.wordTimestamps =
                    wordTimestamps.value === this.crispasrDefaultWordTimestamps(passState.pipeline)
                        ? null : wordTimestamps.value;
            }
            this.updateCrispasrStatus(passKey);
        }

        const paramCount = Object.keys(fullParams).length;
        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        ConsoleManager.log(`Saved ${paramCount} parameters for ${passLabel} (Custom)`, 'info');

        this.updateBadges();
        this.showApplyFeedback();

        if (closeAfter) {
            this.closeModal();
        }
        return true;

        } catch (error) {
            ConsoleManager.log(`Apply failed: ${error.message}`, 'error');
            console.error('applyCustomization error:', error);
            return false;
        }
    },

    applyTransformersCustomization(passKey, closeAfter = false) {
        try {
            // Collect Transformers-specific parameters from the new tab structure
            const hfParams = {};
            const enhancerParams = {};  // Separate namespace — same isolation as applyCustomization()
            const passState = this.state[passKey];

        // Collect values from tab panels. Enhancer tab params are isolated
        // to prevent key collision (enhancer "device"/"model" vs ASR "device"/"model").
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (!panel) return;

            const target = (tab === 'enhancer') ? enhancerParams : hfParams;

            // Collect standard param-control values
            panel.querySelectorAll('.param-control').forEach(control => {
                const paramName = control.dataset.param;
                const originalType = control.dataset.originalType;
                let value;

                const checkbox = control.querySelector('.param-checkbox');
                const slider = control.querySelector('.param-slider');
                const number = control.querySelector('.param-number');
                const text = control.querySelector('.param-text');
                const select = control.querySelector('.param-select');

                if (checkbox) {
                    value = checkbox.checked;
                } else if (slider && number) {
                    // Slider with linked number input — branch on declared type
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(number.value, 10);
                    } else {
                        value = parseFloat(number.value);
                    }
                } else if (slider) {
                    // Slider without number input (fallback)
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(slider.value, 10);
                    } else {
                        value = parseFloat(slider.value);
                    }
                } else if (number) {
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(number.value);
                    } else {
                        value = parseFloat(number.value);
                    }
                } else if (text) {
                    value = text.value;
                } else if (select) {
                    const rawValue = select.value;
                    if (originalType === 'int' || originalType === 'integer') {
                        value = parseInt(rawValue);
                    } else if (originalType === 'float' || originalType === 'number') {
                        value = parseFloat(rawValue);
                    } else {
                        value = rawValue;
                    }
                }

                if (value !== undefined && value !== null) {
                    target[paramName] = value;
                }
            });

            // Collect backend selector values
            panel.querySelectorAll('.backend-selector').forEach(select => {
                const paramName = select.dataset.param;
                if (paramName && select.value) {
                    target[paramName] = select.value;
                }
            });

            // Collect checkbox-list values (for FFmpeg DSP effects)
            panel.querySelectorAll('.checkbox-list').forEach(list => {
                const paramName = list.dataset.param;
                if (paramName) {
                    const selectedValues = [];
                    list.querySelectorAll('input[type="checkbox"]:checked').forEach(cb => {
                        selectedValues.push(cb.value);
                    });
                    target[paramName] = selectedValues;
                }
            });
        });

        // Store params
        this.state[passKey].params = hfParams;
        this.state[passKey].customized = true;

        const paramCount = Object.keys(hfParams).length;
        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        ConsoleManager.log(`Saved ${paramCount} Transformers parameters for ${passLabel} (Custom)`, 'info');

        this.updateBadges();
        this.showApplyFeedback();

        if (closeAfter) {
            this.closeModal();
        }
        return true;

        } catch (error) {
            ConsoleManager.log(`Apply Transformers failed: ${error.message}`, 'error');
            console.error('applyTransformersCustomization error:', error);
            return false;
        }
    },

    showApplyFeedback() {
        // Show visual feedback on Apply button to indicate success
        const applyBtn = document.getElementById('customizeModalApply');
        if (!applyBtn) return;

        // Store original state
        const originalText = I18n.englishText(applyBtn);  // put back in whatever language is on then
        const originalClass = applyBtn.className;

        // Show success state
        applyBtn.textContent = 'Applied';
        applyBtn.className = 'btn btn-success';

        // Revert after 1.5 seconds
        setTimeout(() => {
            applyBtn.textContent = originalText;
            applyBtn.className = originalClass;
        }, 1500);
    },

    async resetToDefaults() {
        if (!this.state.currentCustomize) return;
        const passKey = this.state.currentCustomize;
        const passState = this.state[passKey];

        // Handle Transformers separately
        if (passState.isTransformers) {
            this.resetTransformersToDefaults(passKey);
            return;
        }

        // Handle Qwen separately
        if (passState.isQwen) {
            this.resetQwenToDefaults(passKey);
            return;
        }

        // Use stored defaults from openCustomize
        if (!this._currentDefaults) {
            ErrorHandler.show('Error', 'No defaults available');
            return;
        }

        // Flatten all defaults including model
        const defaults = {
            model_name: this._currentDefaults.model || 'large-v2',
            device: 'auto',
            ...this._currentDefaults.transcriber,
            ...this._currentDefaults.decoder,
            ...this._currentDefaults.engine,
            ...this._currentDefaults.vad,
            ...this._currentDefaults.scene
        };

        // Reset all controls in all tabs (new structure: model, quality, segmenter, enhancer, scene; context holds
        // a MOSS-CrispASR pass's MOSS tab, 1.10.1)
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene', 'context'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (!panel) return;

            // Reset standard param-control values
            panel.querySelectorAll('.param-control').forEach(control => {
                const paramName = control.dataset.param;
                const defaultValue = defaults[paramName];

                const checkbox = control.querySelector('.param-checkbox');
                const slider = control.querySelector('.param-slider');
                const number = control.querySelector('.param-number');
                const text = control.querySelector('.param-text');
                const select = control.querySelector('.param-select');

                if (checkbox) {
                    checkbox.checked = defaultValue;
                } else if (slider) {
                    // A schema slider (Segmenter, Scene) has no number box beside it, only its value label.
                    slider.value = defaultValue;
                    if (number) number.value = defaultValue;
                    const valueDisplay = control.querySelector('.slider-value');
                    if (valueDisplay) valueDisplay.textContent = slider.value;
                } else if (number) {
                    number.value = defaultValue;
                } else if (text) {
                    text.value = defaultValue || '';
                } else if (select) {
                    select.value = defaultValue;
                }
            });

            // Reset backend selectors to default values
            panel.querySelectorAll('.backend-selector').forEach(select => {
                const paramName = select.dataset.param;
                if (paramName && defaults[paramName]) {
                    select.value = defaults[paramName];
                }
            });

            // Reset checkbox lists (e.g., DSP effects) - we'll use the passState default
            panel.querySelectorAll('.checkbox-list').forEach(list => {
                const paramName = list.dataset.param;
                const defaultEffects = paramName === 'dspEffects' ? ['loudnorm'] : [];
                list.querySelectorAll('input[type="checkbox"]').forEach(cb => {
                    cb.checked = defaultEffects.includes(cb.value);
                });
            });
        });

        // Clear customized state - will use defaults
        passState.params = null;
        passState.customized = false;
        passState.presetName = null;

        // A CrispASR pass's Timing tab (1.10.1): back to the pipeline's own word timestamps.
        if (passState.isCrispasr) {
            passState.wordTimestamps = null;
            this.generateCrispasrTimingTab(passKey);
            this.updateCrispasrStatus(passKey);
        }

        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        ConsoleManager.log(`Reset ${passLabel} to defaults`, 'info');

        this.updateBadges();
    },

    resetTransformersToDefaults(passKey) {
        // Reset Transformers controls using the new tab structure
        const defaults = TransformersManager.defaults || {};

        // Reset all controls in all tabs (new structure)
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (!panel) return;

            // Reset standard param-control values
            panel.querySelectorAll('.param-control').forEach(control => {
                const paramName = control.dataset.param;
                const defaultValue = defaults[paramName];

                const checkbox = control.querySelector('.param-checkbox');
                const slider = control.querySelector('.param-slider');
                const number = control.querySelector('.param-number');
                const text = control.querySelector('.param-text');
                const select = control.querySelector('.param-select');

                if (checkbox && defaultValue !== undefined) {
                    checkbox.checked = defaultValue;
                } else if (slider && defaultValue !== undefined) {
                    slider.value = defaultValue;
                    const numInput = control.querySelector('.param-number');
                    if (numInput) numInput.value = defaultValue;
                    const valueDisplay = slider.parentElement?.querySelector('.slider-value');
                    if (valueDisplay) valueDisplay.textContent = defaultValue;
                } else if (number && defaultValue !== undefined) {
                    number.value = defaultValue;
                } else if (text) {
                    text.value = defaultValue || '';
                } else if (select && defaultValue !== undefined) {
                    select.value = defaultValue;
                }
            });

            // Reset backend selectors
            panel.querySelectorAll('.backend-selector').forEach(select => {
                const paramName = select.dataset.param;
                if (paramName && defaults[paramName]) {
                    select.value = defaults[paramName];
                }
            });

            // Reset checkbox lists
            panel.querySelectorAll('.checkbox-list').forEach(list => {
                const paramName = list.dataset.param;
                const defaultEffects = paramName === 'dspEffects' ? ['loudnorm'] : [];
                list.querySelectorAll('input[type="checkbox"]').forEach(cb => {
                    cb.checked = defaultEffects.includes(cb.value);
                });
            });
        });

        // Clear customized state
        this.state[passKey].params = null;
        this.state[passKey].customized = false;
        this.state[passKey].presetName = null;

        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        ConsoleManager.log(`Reset ${passLabel} Transformers parameters to defaults`, 'info');

        this.updateBadges();
    },

    resetQwenToDefaults(passKey) {
        // Reset Qwen controls using QwenManager defaults
        const passState = this.state[passKey];
        const defaults = { ...(QwenManager.defaults || {}) };
        // v1.9.4: the segmenter-dependent values come from the schema the dialog
        // was opened with (resolved in Python for this pass), not from the fixed
        // list above, which was wrong for anime-whisper and for non-WhisperSeg passes.
        if (this._qwenSchema) {
            QwenManager.applySegmenterDefaults(defaults, this._qwenSchema);
            const ls = this._qwenSchema.generation && this._qwenSchema.generation.leading_silence_ms;
            if (ls) defaults.leading_silence_ms = ls.default;   // v1.9.4 anime-whisper lead-in
        }
        if (passState.isAnimeWhisper) {
            defaults.model_id = 'litagin/anime-whisper';
            defaults.repetition_penalty = 1.0;
            defaults.context = '';
            defaults.assembly_cleaner = 'passthrough';
        } else if (passState.isCohere) {
            // Cohere defaults — mirror the openCustomize override (D2/D3/D7).
            defaults.model_id = 'CohereLabs/cohere-transcribe-03-2026';
            defaults.context = '';
            defaults.max_new_tokens = 512;
            defaults.timestamp_mode = 'aligner_vad_fallback';
            defaults.assembly_cleaner = 'passthrough';
            defaults.stepdown = false;   // 1.10.0, owner W266 1
            defaults.chunk_threshold_ms = 1000;
            defaults.max_group_duration = 6;
            defaults.aligner_backend = 'crispasr';
            defaults.language = 'Japanese';
        }

        // Reset all controls in all tabs (includes context tab)
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene', 'context'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (!panel) return;

            panel.querySelectorAll('.param-control').forEach(control => {
                const paramName = control.dataset.param;
                const defaultValue = defaults[paramName];

                const checkbox = control.querySelector('.param-checkbox');
                const slider = control.querySelector('.param-slider');
                const number = control.querySelector('.param-number');
                const text = control.querySelector('.param-text');
                const select = control.querySelector('.param-select');

                if (checkbox && defaultValue !== undefined) {
                    checkbox.checked = defaultValue;
                } else if (slider && defaultValue !== undefined) {
                    slider.value = defaultValue;
                    const numInput = control.querySelector('.param-number');
                    if (numInput) numInput.value = defaultValue;
                    const valueDisplay = slider.parentElement?.querySelector('.slider-value');
                    if (valueDisplay) valueDisplay.textContent = defaultValue;
                } else if (number && defaultValue !== undefined) {
                    number.value = defaultValue;
                } else if (text) {
                    text.value = defaultValue || '';
                } else if (select && defaultValue !== undefined) {
                    select.value = defaultValue;
                }
            });
        });

        // Alignment tab (1.10.0): the aligner model list follows the backend, so rebuild it for the
        // default backend, then pick the default model, then refresh what is shown.
        const alignTab = document.getElementById('tab-enhancer');
        const abReset = alignTab && alignTab.querySelector('[data-param="aligner_backend"] .param-select');
        const aiReset = alignTab && alignTab.querySelector('[data-param="aligner_id"] .param-select');
        if (abReset) abReset.dispatchEvent(new Event('change'));
        if (aiReset && defaults.aligner_id !== undefined) aiReset.value = defaults.aligner_id;
        const tsReset = alignTab && alignTab.querySelector('[data-param="timestamp_mode"] .param-select');
        if (tsReset) tsReset.dispatchEvent(new Event('change'));

        // Clear customized state
        this.state[passKey].params = null;
        this.state[passKey].customized = false;
        this.state[passKey].presetName = null;
        this.updateCrispasrStatus(passKey);

        const passLabel = passKey === 'pass1' ? 'Pass 1' : 'Pass 2';
        const pipelineName = passState.isAnimeWhisper
            ? 'Anime-Whisper'
            : (passState.isCohere ? 'Cohere-Transcribe' : 'Qwen3-ASR');
        ConsoleManager.log(`Reset ${passLabel} ${pipelineName} parameters to defaults`, 'info');

        this.updateBadges();
    },

    closeModal() {
        try {
            const modal = document.getElementById('customizeModal');
            if (modal) {
                modal.classList.remove('active');
            }
            this.showTimingTab(false);
            this.state.currentCustomize = null;
        } catch (error) {
            ConsoleManager.log(`Close modal failed: ${error.message}`, 'error');
            console.error('closeModal error:', error);
        }
    },

    okAndClose() {
        // OK button: Apply changes and close modal
        const success = this.applyCustomization(true);  // true = close after apply
        // If apply failed, still try to close modal to avoid trapping user
        if (!success) {
            this.closeModal();
        }
    },

    // ------------------------------------------------------------------
    // Ensemble Parameter Presets
    // ------------------------------------------------------------------

    /** Refresh the preset selector dropdown from the backend. */
    async refreshPresetList() {
        const selector = document.getElementById('presetSelector');
        if (!selector || !window.pywebview || !pywebview.api) return;

        try {
            const result = await pywebview.api.list_presets();
            // Clear existing options (keep the placeholder)
            while (selector.options.length > 1) selector.remove(1);

            if (result.success && result.presets && result.presets.length > 0) {
                for (const p of result.presets) {
                    const opt = document.createElement('option');
                    opt.value = p.name;
                    let pipelineCap = null;
                    if (p.pipeline === 'anime-whisper') {
                        pipelineCap = 'Anime-Whisper';
                    } else if (p.pipeline === 'cohere') {
                        pipelineCap = 'Cohere-Transcribe';
                    } else if (p.pipeline) {
                        pipelineCap = p.pipeline.charAt(0).toUpperCase() + p.pipeline.slice(1);
                    }
                    const label = pipelineCap ? `${p.name}  (${pipelineCap})` : p.name;
                    opt.textContent = label;
                    selector.appendChild(opt);
                }
            }
        } catch (e) {
            console.warn('Failed to load preset list:', e);
        }

        // Reset selection and hide delete button
        selector.value = '';
        document.getElementById('presetDeleteBtn').style.display = 'none';
    },

    /** Collect current modal state into a preset-shaped object. */
    _collectPresetData() {
        const passKey = this.state.currentCustomize;
        if (!passKey) return null;

        const passState = this.state[passKey];

        // Collect custom params from the modal form (same logic as applyCustomization).
        // Enhancer tab is excluded — its params (device, model) collide with ASR keys
        // and the enhancer backend receives config via --passN-speech-enhancer, not params.
        // A ChronosJAV window's 'enhancer' panel is its Alignment tab: kept (1.10.0).
        const params = {};
        const tabs = ['model', 'quality', 'segmenter', 'enhancer', 'scene', 'context'];
        tabs.forEach(tab => {
            const panel = document.getElementById(`tab-${tab}`);
            if (!panel) return;
            if (tab === 'enhancer' && !passState.isQwen) return;  // same isolation as applyCustomization()
            panel.querySelectorAll('.param-control').forEach(control => {
                const paramName = control.dataset.param;
                if (!paramName) return;
                const checkbox = control.querySelector('.param-checkbox');
                const slider = control.querySelector('.param-slider');
                const number = control.querySelector('.param-number');
                const text = control.querySelector('.param-text');
                const select = control.querySelector('.param-select');

                let value;
                if (checkbox) value = checkbox.checked;
                else if (number) value = parseFloat(number.value);
                else if (slider) value = parseFloat(slider.value);
                else if (text) value = text.value;
                else if (select) value = select.value;
                if (paramName && value !== undefined) params[paramName] = value;
            });
        });

        return {
            pipeline: passState.pipeline,
            sensitivity: passState.sensitivity,
            sceneDetector: passState.sceneDetector,
            speechEnhancer: passState.speechEnhancer,
            speechSegmenter: passState.speechSegmenter,
            vadVersion: passState.vadVersion || this.defaultVadVersion,
            model: passState.model,
            customized: true,
            params: params,
            isTransformers: passState.isTransformers,
            isQwen: passState.isQwen,
            isAnimeWhisper: passState.isAnimeWhisper || false,
            isCohere: passState.isCohere || false,
            framer: passState.isQwen ? (passState.framer || 'vad-grouped') : null,
            dspEffects: passState.dspEffects || null,
            enhanceForVad: passState.enhanceForVad || false,
            // A CrispASR pass's Timing tab as the window shows it (1.10.1; owner W418 3); null = the pipeline's default.
            wordTimestamps: this._timingForPreset(passState),
        };
    },

    _timingForPreset(passState) {
        if (!passState.isCrispasr) return null;
        const select = document.getElementById('crispasrWordTimestamps');
        const value = select ? select.value : passState.wordTimestamps;
        return (value && value !== this.crispasrDefaultWordTimestamps(passState.pipeline)) ? value : null;
    },

    /** Prompt user for a name and save current modal params as a preset. */
    async saveCurrentAsPreset() {
        if (!window.pywebview || !pywebview.api) return;

        const passKey = this.state.currentCustomize;
        const passState = passKey ? this.state[passKey] : null;
        const pipelineLabel = passState
            ? (passState.isAnimeWhisper ? 'Anime-Whisper'
                : (passState.isCohere ? 'Cohere-Transcribe'
                    : (passState.isQwen ? 'Qwen' : (passState.isTransformers ? 'Transformers'
                        : passState.pipeline.charAt(0).toUpperCase() + passState.pipeline.slice(1)))))
            : 'Unknown';
        const name = prompt(I18n.t(`Save preset for ${pipelineLabel} pipeline.\nPreset name:`));
        if (!name || !name.trim()) return;

        const data = this._collectPresetData();
        if (!data) {
            ConsoleManager.log('No active pass to save preset from', 'error');
            return;
        }

        try {
            const result = await pywebview.api.save_preset(name.trim(), data);
            if (result.success) {
                ConsoleManager.log(`Preset saved: ${name.trim()}`, 'success');
                await this.refreshPresetList();
                // Select the just-saved preset
                document.getElementById('presetSelector').value = name.trim();
                // Associate preset name with pass state
                if (passKey && this.state[passKey]) {
                    this.state[passKey].presetName = name.trim();
                    this.updateBadges();
                }
            } else {
                ConsoleManager.log(`Failed to save preset: ${result.error || 'unknown error'}`, 'error');
            }
        } catch (e) {
            ConsoleManager.log(`Failed to save preset: ${e.message}`, 'error');
        }
    },

    /** Load a preset by name and apply its values to the modal controls.
     *  If the preset's pipeline type differs from the current pass, the modal
     *  is closed and reopened so the correct pipeline-specific controls appear. */
    async loadPresetIntoModal(name) {
        if (!window.pywebview || !pywebview.api) return;

        try {
            const result = await pywebview.api.load_preset(name);
            if (!result.success || !result.preset) {
                ConsoleManager.log(`Failed to load preset: ${result.error || 'not found'}`, 'error');
                return;
            }

            const preset = result.preset;
            const passKey = this.state.currentCustomize;
            if (!passKey) return;

            const passState = this.state[passKey];
            const prefix = passKey;

            // Detect pipeline type change.
            // getPipelineType signature mirrors handlePipelineChange's local helper —
            // 4-arg form (isT, isQ, isAW, isC) so cohere preset round-trips correctly.
            const getPipelineType = (isT, isQ, isAW, isC) =>
                isT ? 'transformers' : (isAW ? 'anime-whisper' : (isC ? 'cohere' : (isQ ? 'qwen' : 'legacy')));
            const oldType = getPipelineType(passState.isTransformers, passState.isQwen, passState.isAnimeWhisper, passState.isCohere);
            const presetIsTransformers = !!preset.isTransformers;
            const presetIsQwen = !!preset.isQwen;
            const presetIsAnimeWhisper = !!preset.isAnimeWhisper;
            const presetIsCohere = !!preset.isCohere;
            const newType = getPipelineType(presetIsTransformers, presetIsQwen, presetIsAnimeWhisper, presetIsCohere);

            // Apply ALL preset fields to state
            if (preset.pipeline) passState.pipeline = preset.pipeline;
            if (preset.sensitivity) passState.sensitivity = preset.sensitivity;
            if (preset.sceneDetector) passState.sceneDetector = preset.sceneDetector;
            // 1.10.2 (owner W603): a speech enhancer the menu no longer offers is not taken into
            // the state; the pass is marked below instead.
            const presetEnhancerRemoved = this.isRemovedEnhancer(preset.speechEnhancer);
            if (preset.speechEnhancer !== undefined && !presetEnhancerRemoved) {
                passState.speechEnhancer = preset.speechEnhancer;
            }
            if (preset.speechSegmenter) passState.speechSegmenter = preset.speechSegmenter;
            if (preset.vadVersion) passState.vadVersion = preset.vadVersion;
            if (preset.model) passState.model = preset.model;
            if (preset.framer) passState.framer = preset.framer;
            if (preset.dspEffects) passState.dspEffects = preset.dspEffects;
            // 1.10.2 default (owner W596 3). A preset saved before 1.10.2 (schema 1.0.0, or none) holds the old default,
            // false, which cannot be told from a deliberate untick: it is read as not set (owner W602 2).
            // (api.py _PRESET_MAP hands the file's schema_version over as schemaVersion.)
            const savedBefore1102 = !preset.schemaVersion || preset.schemaVersion === '1.0.0';
            passState.enhanceForVad = (savedBefore1102 ? undefined : preset.enhanceForVad) ?? true;
            passState.isTransformers = presetIsTransformers;
            passState.isQwen = presetIsQwen;
            passState.isAnimeWhisper = presetIsAnimeWhisper;
            passState.isCohere = presetIsCohere;
            passState.customized = true;
            passState.params = preset.params || null;
            passState.presetName = name;
            // 1.10.1: the CrispASR mark and the Timing tab follow the preset's pipeline. A CrispASR preset brings its
            // Timing value (owner W418 3); any other preset, or one saved without the value, starts on the
            // pipeline's own word timestamps.
            passState.isCrispasr = this.isCrispasrPipeline(passState.pipeline);
            const savedTiming = preset.wordTimestamps;
            passState.wordTimestamps = (passState.isCrispasr && (savedTiming === 'model' || savedTiming === 'aligner'))
                ? savedTiming : null;
            if (passState.isCrispasr) {
                this.generateCrispasrTimingTab(passKey);
                this.showTimingTab(true);
            } else {
                this.showTimingTab(false);
            }
            this.updateCrispasrStatus(passKey);   // the aligner line follows the loaded value

            // Update pass row dropdowns silently (no dispatchEvent to avoid confirm dialogs)
            // v1.9.3: verify the assignment took. Assigning a value a <select> does not
            // offer sets selectedIndex to -1 and value to '', leaving the control BLANK
            // while passState still holds the preset's value -- the row and the state then
            // disagree and collectConfig sends the state. A preset saved on one pipeline
            // and loaded onto another can carry exactly such a value.
            const setSilent = (id, val) => {
                const el = document.getElementById(id);
                if (!el || val === undefined || val === null) return;
                const before = el.value;
                el.value = val;
                if (el.tagName === 'SELECT' && el.value !== String(val)) {
                    // The assignment already blanked the control -- put back what was
                    // there. Without this the dropdown is left empty while passState
                    // still holds the preset's value, collectConfig sends the state, and
                    // collectAll later writes the blank to the settings file.
                    el.value = before;
                    ConsoleManager.log(
                        `Preset "${name}": "${val}" is not available for ` +
                        `${EnsembleManager.pipelineLabel(passKey)}, so ` +
                        `"${el.value || 'nothing'}" has been kept instead.`, 'warn');
                }
            };
            setSilent(`${prefix}-pipeline`, preset.pipeline);
            setSilent(`${prefix}-sensitivity`, preset.sensitivity);
            setSilent(`${prefix}-scene`, preset.sceneDetector);
            this.updateRscnOption(passKey);   // a preset's rscn is kept only where the pipeline offers it (1.10.1)
            // The list no longer offers a removed enhancer, so setSilent keeps the
            // current entry and logs its warning naming the preset's value; the pass is
            // then marked. A preset that sets an enhancer the list offers is a choice,
            // so it clears an earlier mark.
            setSilent(`${prefix}-enhancer`, preset.speechEnhancer);
            if (presetEnhancerRemoved) {
                this.markRemovedEnhancer(passKey, preset.speechEnhancer);
            } else if (preset.speechEnhancer !== undefined && preset.speechEnhancer !== null
                    && document.getElementById(`${prefix}-enhancer`)?.value === String(preset.speechEnhancer)) {
                this.clearRemovedEnhancer(passKey);
            }
            // v1.9.2: a preset saved before this release can hold an external
            // segmenter for a balanced pass. That combination no longer exists, so
            // rebuild the dropdown for the preset's pipeline and show the VAD
            // version instead of writing a value the list no longer contains.
            this.populateSegmenterOptions(passKey);
            if (passState.pipeline === 'balanced') {
                setSilent(`${prefix}-segmenter`, passState.vadVersion || this.defaultVadVersion);
            } else {
                setSilent(`${prefix}-segmenter`, preset.speechSegmenter);
            }

            if (oldType !== newType) {
                // Pipeline type changed — swap model options first, then set model
                this.swapModelOptions(passKey, newType);
                this.applyPipelinePresets(passKey, newType);
                setSilent(`${prefix}-model`, preset.model);

                // Close and reopen modal so correct pipeline-specific controls appear
                this.updateBadges();
                this.updateRowGreyingState(passKey);
                this.closeModal();
                ConsoleManager.log(`Preset loaded: ${name} (switching to ${newType} pipeline)`, 'success');
                // openCustomize reads passState.customized && passState.params to populate
                await this.openCustomize(passKey);
            } else {
                // v1.9.3: rebuild the model list first for a legacy->legacy change. All
                // four legacy pipelines share the type 'legacy', so oldType === newType
                // here even when the preset moves the pass from (say) Fidelity to
                // Balanced, and the row would keep the previous pipeline's model list.
                if (newType === 'legacy') {
                    this.swapModelOptions(passKey, newType);
                }
                // Same pipeline type — set model and apply params inline
                setSilent(`${prefix}-model`, preset.model);

                // Apply custom params to current modal form controls
                if (preset.params && typeof preset.params === 'object') {
                    for (const [paramName, value] of Object.entries(preset.params)) {
                        const control = document.querySelector(`.param-control[data-param="${paramName}"]`);
                        if (!control) continue;

                        const checkbox = control.querySelector('.param-checkbox');
                        const slider = control.querySelector('.param-slider');
                        const number = control.querySelector('.param-number');
                        const text = control.querySelector('.param-text');
                        const select = control.querySelector('.param-select');

                        if (checkbox && typeof value === 'boolean') {
                            checkbox.checked = value;
                        } else if (number) {
                            number.value = value;
                            if (slider) slider.value = value;
                        } else if (slider) {
                            slider.value = value;
                        } else if (text) {
                            text.value = value;
                        } else if (select) {
                            select.value = value;
                        }
                    }
                }

                this.updateBadges();
                this.updateRowGreyingState(passKey);
                ConsoleManager.log(`Preset loaded: ${name}`, 'success');
            }
        } catch (e) {
            ConsoleManager.log(`Failed to load preset: ${e.message}`, 'error');
        }
    },

    /** Delete the currently selected preset. */
    async deleteSelectedPreset() {
        if (!window.pywebview || !pywebview.api) return;

        const selector = document.getElementById('presetSelector');
        const name = selector ? selector.value : '';
        if (!name) return;

        if (!confirm(I18n.t(`Delete preset "${name}"?`))) return;

        try {
            const result = await pywebview.api.delete_preset(name);
            if (result.success) {
                ConsoleManager.log(`Preset deleted: ${name}`, 'success');
                await this.refreshPresetList();
            } else {
                ConsoleManager.log(`Failed to delete preset: ${result.error || 'unknown error'}`, 'error');
            }
        } catch (e) {
            ConsoleManager.log(`Failed to delete preset: ${e.message}`, 'error');
        }
    },

    collectConfig() {
        // Build two-pass ensemble configuration for API
        // Uses Full Configuration Snapshot approach:
        // - If customized: send full params (backend uses as-is)
        // - If not customized: send pipeline+sensitivity (backend resolves defaults)

        // Helpers for pipeline-specific null handling:
        // - Sensitivity: null only for Transformers (Qwen now uses sensitivity presets)
        // - Segmenter: null for Transformers only (Qwen uses segmenter as post-ASR VAD filter)
        // The CrispASR pipelines send both: they use the speech segmenter and its sensitivity.
        const disableSensitivity = (passState) => passState.isTransformers;
        const disableSegmenter = (passState) => passState.isTransformers;  // NOT Qwen!

        const config = {
            inputs: AppState.selectedFiles,
            output_dir: document.getElementById('outputDir').value,
            pass1: {
                pipeline: this.state.pass1.pipeline,
                sensitivity: disableSensitivity(this.state.pass1) ? null : this.state.pass1.sensitivity,
                sceneDetector: this.state.pass1.sceneDetector,
                speechEnhancer: this.state.pass1.speechEnhancer,
                dspEffects: this.state.pass1.speechEnhancer === 'ffmpeg-dsp' ? this.state.pass1.dspEffects : null,
                // v1.9.2 (S2): a balanced pass sends NO segmenter -- the CLI rejects
                // --pass1-speech-segmenter there -- and sends the VAD version instead.
                speechSegmenter: (disableSegmenter(this.state.pass1) || this.state.pass1.pipeline === 'balanced') ? null : this.state.pass1.speechSegmenter,
                vadVersion: this.state.pass1.pipeline === 'balanced' ? (this.state.pass1.vadVersion || this.defaultVadVersion) : null,
                model: this.state.pass1.model,
                customized: this.state.pass1.customized,
                params: this.state.pass1.customized ? this.state.pass1.params : null,
                isTransformers: this.state.pass1.isTransformers,
                isQwen: this.state.pass1.isQwen,
                isAnimeWhisper: this.state.pass1.isAnimeWhisper,
                isCohere: this.state.pass1.isCohere || false,
                isCrispasr: this.state.pass1.isCrispasr || false,
                isXxl: this.state.pass1.isXxl || false,
                framer: this.state.pass1.isQwen ? this.state.pass1.framer : null,
                enhanceForVad: this.state.pass1.enhanceForVad || false,
                // A CrispASR pass's word timestamps (1.10.1); null = the pipeline's default, nothing sent
                wordTimestamps: this.state.pass1.isCrispasr ? (this.state.pass1.wordTimestamps || null) : null,
                // BYOP fields (only meaningful when pipeline is 'xxl'; pass 1 since 1.10.0, item 5)
                xxlExe: this.state.pass1.isXxl ? this.state.xxl.exePath : null,
                xxlArgs: this.state.pass1.isXxl ? this.state.xxl.extraArgs : null
            },
            pass2: {
                enabled: this.state.pass2.enabled,
                pipeline: this.state.pass2.pipeline,
                sensitivity: disableSensitivity(this.state.pass2) ? null : this.state.pass2.sensitivity,
                sceneDetector: this.state.pass2.sceneDetector,
                speechEnhancer: this.state.pass2.speechEnhancer,
                dspEffects: this.state.pass2.speechEnhancer === 'ffmpeg-dsp' ? this.state.pass2.dspEffects : null,
                // v1.9.2 (S2): a balanced pass sends NO segmenter -- the CLI rejects
                // --pass2-speech-segmenter there -- and sends the VAD version instead.
                speechSegmenter: (disableSegmenter(this.state.pass2) || this.state.pass2.pipeline === 'balanced') ? null : this.state.pass2.speechSegmenter,
                vadVersion: this.state.pass2.pipeline === 'balanced' ? (this.state.pass2.vadVersion || this.defaultVadVersion) : null,
                model: this.state.pass2.model,
                customized: this.state.pass2.customized,
                params: this.state.pass2.customized ? this.state.pass2.params : null,
                isTransformers: this.state.pass2.isTransformers,
                isQwen: this.state.pass2.isQwen,
                isAnimeWhisper: this.state.pass2.isAnimeWhisper,
                isCohere: this.state.pass2.isCohere || false,
                isCrispasr: this.state.pass2.isCrispasr || false,
                isXxl: this.state.pass2.isXxl,
                framer: this.state.pass2.isQwen ? this.state.pass2.framer : null,
                enhanceForVad: this.state.pass2.enhanceForVad || false,
                // A CrispASR pass's word timestamps (1.10.1); null = the pipeline's default, nothing sent
                wordTimestamps: this.state.pass2.isCrispasr ? (this.state.pass2.wordTimestamps || null) : null,
                // BYOP fields (only meaningful when pipeline is 'xxl')
                xxlExe: this.state.pass2.isXxl ? this.state.xxl.exePath : null,
                xxlArgs: this.state.pass2.isXxl ? this.state.xxl.extraArgs : null
            },
            merge_strategy: this.state.mergeStrategy,
            serial_mode: this.state.serialMode,
            source_language: document.getElementById('source-language').value,
            subs_language: document.getElementById('language').value,
            debug: document.getElementById('debugLogging').checked,
            // 1.10.4 (owner W842 INPUT2, W843 D6): Advanced Options' "Save metadata", sent with Ensemble runs only.
            save_metadata: document.getElementById('saveMetadata')?.checked || false,
            keep_temp: document.getElementById('keepTemp').checked,
            skip_existing: document.getElementById('skipExisting').checked,
            fail_on_empty: document.getElementById('failOnEmpty').checked,
            fail_on_suspect: document.getElementById('failOnSuspect').checked,
            // 1.10.3 (owner W753 CL2, W754): Advanced Options' subtitle sanitization gate, strict by default
            subs_sanitization_gate: document.getElementById('subsSanitizationGate')?.value || 'strict',
            asr_telemetry: document.getElementById('asrTelemetry').checked,
            // #415: shared Advanced-options checkbox (Transcription tab), like asrTelemetry
            offline_mode: document.getElementById('offlineMode').checked,
            // v1.9.2 (CFF1): shared Advanced-options field (Transcription tab), like source-language
            model_refresh_audio_minutes: document.getElementById('modelRefreshAudioMinutes').value,
            temp_dir: document.getElementById('tempDir').value.trim(),
            output_format: document.getElementById('outputFormat').value,
        };

        // Add translation settings if enabled (single CLI command approach)
        if (TranslateIntegrationManager.isEnabled()) {
            const translateSettings = TranslateIntegrationManager.getSettings();
            config.translate = true;
            config.translate_provider = translateSettings.provider || 'ollama';
            config.translate_target = translateSettings.target || 'english';
            config.translate_tone = translateSettings.tone || 'standard';
            // Use model override if provided, otherwise use selected model
            config.translate_model = translateSettings.modelOverride || translateSettings.model || null;
            // A custom endpoint may need an API key (#420: a local proxy answered 401
            // "Missing API key" because the key was dropped here, while the AI SRT
            // Translate tab sends it), so it is sent when entered.
            config.translate_api_key = translateSettings.apiKey || null;
            config.translate_title = translateSettings.movieTitle || null;
            config.translate_actress = translateSettings.actress || null;
            config.translate_plot = translateSettings.plot || null;
            config.translate_endpoint = translateSettings.customEndpoint || null;
        }

        return config;
    },

    async startProcessing() {
        // A run is already starting or running: this click starts nothing (1.10.2, owner W647 1).
        if (AppState.isStarting || AppState.isRunning) return;

        // Validate
        if (AppState.selectedFiles.length === 0) {
            ErrorHandler.show('No Files Selected', 'Please add at least one file or folder before starting.');
            return;
        }

        // 1.10.2 (owner W603, rule (ii)): a pass still marked with a speech enhancer the menu no
        // longer offers does not start. Text approved, owner W603; each message whole, so it has one
        // Chinese text (1.10.0, item 6).
        const marked = this.passesWithRemovedEnhancer();
        if (marked.length) {
            const which = marked[0] === 'pass1' ? 'Pass 1' : 'Pass 2';
            const shown = [...new Set(marked.map(k => String(this.removedEnhancer[k]).split(':')[0].trim()))]
                .join('", "');
            ErrorHandler.show('Speech enhancer no longer offered', marked.length === 2
                ? `Pass 1 and Pass 2 use a speech enhancer that WhisperJAV no longer offers ("${shown}") in your ` +
                  `saved settings. Choose another speech enhancer for Pass 1 and Pass 2, then press Start again.`
                : `${which} uses a speech enhancer that WhisperJAV no longer offers ("${shown}") in your saved ` +
                  `settings. Choose another speech enhancer for ${which}, then press Start again.`);
            return;
        }

        // From here to the end of the start call the Start button is greyed and shows "Starting...": the call
        // launches the run and can take many seconds, and every click in that time used to start one more run.
        if (!ProcessManager.beginStart()) return;
        let started = false;
        try {
            const config = this.collectConfig();

            // Persist BYOP preferences so the XXL path is remembered across sessions
            // (either pass may be XXL since 1.10.0, item 5)
            const xxlUsed = this.state.pass1.isXxl || (this.state.pass2.enabled && this.state.pass2.isXxl);
            if (xxlUsed && this.state.xxl.exePath) {
                pywebview.api.save_byop_preferences({
                    xxl_exe_path: this.state.xxl.exePath,
                    xxl_extra_args: this.state.xxl.extraArgs || ''
                });
            }

            // Capture translation settings before starting (in case user switches tabs)
            TranslateIntegrationManager.captureSettingsOnStart();

            const result = await pywebview.api.start_ensemble_twopass(config);

            if (result.success) {
                // Update UI state
                started = true;
                AppState.isRunning = true;
                ProcessManager.updateButtonStates();

                // Start progress indication
                ProgressManager.setIndeterminate(true);
                ProgressManager.setStatus('Running...');

                // Log command
                if (result.command) {
                    // The command line is echoed by the API (api.py) into the run's output; not twice (owner W509).
                }

                // Start polling
                ProcessManager.startLogPolling();
                ProcessManager.startStatusMonitoring();

            } else {
                ErrorHandler.show('Start Failed', result.message);
            }
        } catch (error) {
            ErrorHandler.show('Start Error', error.toString());
        } finally {
            ProcessManager.endStart(started);
        }
    },

    /**
     * Update segmenter dropdown options based on backend availability.
     * Called on pywebviewready when API becomes available.
     */
    async updateSegmenterAvailability() {
        if (!window.pywebview || !pywebview.api) {
            console.warn('PyWebView API not available for segmenter check');
            return;
        }

        try {
            const result = await pywebview.api.get_speech_segmenter_backends();
            if (!result.success) {
                console.error('Failed to get segmenter backends:', result.error);
                return;
            }

            const backends = result.backends;
            const availabilityMap = {};
            backends.forEach(b => {
                availabilityMap[b.name] = {
                    available: b.available,
                    hint: b.install_hint || ''
                };
            });
            // Update both pass1 and pass2 segmenter dropdowns
            ['pass1-segmenter', 'pass2-segmenter'].forEach(selectId => {
                const select = document.getElementById(selectId);
                if (!select) return;
                // v1.9.2: when the dropdown is showing Silero VAD versions it is not
                // listing segmenter backends, so backend availability does not apply.
                if (select.dataset.mode === 'vad-version') return;

                Array.from(select.options).forEach(option => {
                    const backend = option.value;
                    // Skip 'none' - always available
                    if (backend === 'none' || backend === '') return;

                    // Normalize backend name for lookup (silero-v4.0 -> silero)
                    const lookupName = backend === 'silero-v4.0' ? 'silero' : backend;
                    const info = availabilityMap[lookupName];

                    // 1.10.2 (step 7 review): the install hint replaces the page's own hover text only while the
                    // backend is missing; an available one keeps its text (it used to be blanked here, so the
                    // page's descriptions never showed).
                    if (info && !info.available) {
                        if (option.dataset.pageTitle === undefined) option.dataset.pageTitle = option.title || '';
                        option.disabled = true;
                        option.title = info.hint || 'Not available';
                        option.textContent = I18n.englishText(option).replace(/ \(N\/A\)$/, '') + ' (N/A)';
                    } else {
                        option.disabled = false;
                        if (option.dataset.pageTitle !== undefined) {
                            option.title = option.dataset.pageTitle;
                            delete option.dataset.pageTitle;
                        }
                        option.textContent = I18n.englishText(option).replace(/ \(N\/A\)$/, '');
                    }
                });
            });

            console.log('Segmenter availability updated');
        } catch (error) {
            console.error('Error updating segmenter availability:', error);
        }
    },

    /**
     * Update enhancer dropdown options based on backend availability.
     * Called on pywebviewready when API becomes available.
     * Handles both plain format ("zipenhancer") and backend:model format ("zipenhancer:onnx").
     */
    async updateEnhancerAvailability() {
        if (!window.pywebview || !pywebview.api) {
            console.warn('PyWebView API not available for enhancer check');
            return;
        }

        try {
            const result = await pywebview.api.get_speech_enhancer_backends();
            if (!result.success) {
                console.error('Failed to get enhancer backends:', result.error);
                return;
            }

            const backends = result.backends;
            const availabilityMap = {};
            backends.forEach(b => {
                availabilityMap[b.name] = {
                    available: b.available,
                    hint: b.install_hint || ''
                };
            });

            // Update both pass1 and pass2 enhancer dropdowns
            ['pass1-enhancer', 'pass2-enhancer'].forEach(selectId => {
                const select = document.getElementById(selectId);
                if (!select) return;

                Array.from(select.options).forEach(option => {
                    const value = option.value;
                    // Skip 'none' - always available
                    if (value === 'none' || value === '') return;

                    // Extract backend name from "backend:model" format
                    const backend = value.includes(':') ? value.split(':')[0] : value;
                    const info = availabilityMap[backend];

                    // 1.10.2 (step 7 review): the install hint replaces the page's own hover text only while the
                    // backend is missing; an available one keeps its text (it used to be blanked here, so the
                    // page's descriptions never showed).
                    if (info && !info.available) {
                        if (option.dataset.pageTitle === undefined) option.dataset.pageTitle = option.title || '';
                        option.disabled = true;
                        option.title = info.hint || 'Not available';
                        option.textContent = I18n.englishText(option).replace(/ \(N\/A\)$/, '') + ' (N/A)';
                    } else {
                        option.disabled = false;
                        if (option.dataset.pageTitle !== undefined) {
                            option.title = option.dataset.pageTitle;
                            delete option.dataset.pageTitle;
                        }
                        option.textContent = I18n.englishText(option).replace(/ \(N\/A\)$/, '');
                    }
                });
            });

            console.log('Enhancer availability updated');
        } catch (error) {
            console.error('Error updating enhancer availability:', error);
        }
    }
};

// ============================================================
// Run Controls Integration
// ============================================================
const RunControls = {
    init() {
        document.getElementById('startBtn').addEventListener('click', () => {
            if (AppState.activeTab === 'tab4') {
                TranslatorManager.startTranslation();
            } else if (AppState.activeTab === 'tab3') {
                EnsembleManager.startProcessing();
            } else {
                ProcessManager.start();
            }
        });
        document.getElementById('cancelBtn').addEventListener('click', () => {
            if (AppState.activeTab === 'tab4') {
                TranslatorManager.cancelTranslation();
            } else {
                ProcessManager.cancel();
            }
        });
    }
};

// ============================================================
// About Dialog
// ============================================================
async function showAbout() {
    const modal = document.getElementById('aboutModal');
    const versionEl = document.getElementById('aboutVersion');

    // Fetch version from API and update display
    try {
        const result = await pywebview.api.get_version();
        if (result.success) {
            versionEl.textContent = `Version ${result.version}`;
        }
    } catch (e) {
        // Keep existing text on error (fallback to HTML default)
        console.warn('Could not fetch version:', e);
    }

    modal.classList.add('active');

    // Close on overlay click
    modal.addEventListener('click', (e) => {
        if (e.target === modal) {
            closeAbout();
        }
    });
}

function closeAbout() {
    const modal = document.getElementById('aboutModal');
    modal.classList.remove('active');
}

// ============================================================
// Keyboard Shortcuts
// ============================================================
const KeyboardShortcuts = {
    init() {
        document.addEventListener('keydown', (e) => {
            // Ctrl+O: Add files
            if (e.ctrlKey && e.key === 'o') {
                e.preventDefault();
                FileListManager.addFiles();
            }

            // Ctrl+R: Start processing
            if (e.ctrlKey && e.key === 'r') {
                e.preventDefault();
                if (!AppState.isRunning && AppState.selectedFiles.length > 0) {
                    ProcessManager.start();
                }
            }

            // Escape: Cancel process or close modal
            if (e.key === 'Escape') {
                const modal = document.getElementById('aboutModal');
                if (modal.classList.contains('active')) {
                    closeAbout();
                } else if (AppState.isRunning) {
                    ProcessManager.cancel();
                }
            }

            // F1: Show About dialog
            if (e.key === 'F1') {
                e.preventDefault();
                showAbout();
            }

            // F5: Refresh with warning
            if (e.key === 'F5') {
                if (AppState.isRunning) {
                    e.preventDefault();
                    if (confirm(I18n.t('Process is running. Refresh anyway? This will terminate the process.'))) {
                        location.reload();
                    }
                }
            }

            // Ctrl+Shift+T: Toggle theme
            if (e.ctrlKey && e.shiftKey && (e.key === 'T' || e.key === 't')) {
                e.preventDefault();
                ThemeManager.toggleTheme();
            }
        });
    }
};

// ============================================================
// Theme Manager (runtime stylesheet switching with persistence)
// ============================================================
const ThemeManager = {
    storageKey: 'wj_theme',
    themes: {
        'default': 'style.css',
        'google': 'style.google.css',
        'carbon': 'style.carbon.css',
        'primer': 'style.primer.css'
    },

    init() {
        // Ensure link element exists
        this.linkEl = document.getElementById('themeStylesheet');
        if (!this.linkEl) {
            console.warn('ThemeManager: #themeStylesheet not found; falling back to style.css');
            return;
        }

        // Apply persisted theme
        const saved = this.getSavedTheme();
        this.applyTheme(saved);

        // Wire UI
        const btn = document.getElementById('themeBtn');
        const menu = document.getElementById('themeMenu');
        if (btn && menu) {
            btn.addEventListener('click', (e) => {
                e.stopPropagation();
                menu.classList.toggle('active');
                if (menu.classList.contains('active')) {
                    // Focus first option for accessibility
                    const first = menu.querySelector('.theme-option');
                    if (first) first.focus();
                }
            });

            // Close on outside click
            document.addEventListener('click', (e) => {
                if (menu.classList.contains('active')) {
                    menu.classList.remove('active');
                }
            });

            // Close on Escape
            document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape') {
                    menu.classList.remove('active');
                }
            });

            // Menu item clicks
            menu.querySelectorAll('.theme-option').forEach(opt => {
                opt.addEventListener('click', (e) => {
                    const theme = opt.dataset.theme;
                    this.applyTheme(theme);
                    menu.classList.remove('active');
                });
            });
        }
    },

    getSavedTheme() {
        try {
            const key = localStorage.getItem(this.storageKey) || 'default';
            return this.themes[key] ? key : 'default';
        } catch (e) {
            return 'default';
        }
    },

    saveTheme(key) {
        try {
            localStorage.setItem(this.storageKey, key);
        } catch (e) {
            // ignore
        }
    },

    applyTheme(key) {
        if (!this.linkEl) return;
        const href = this.themes[key] || this.themes['default'];
        // Apply href and persist
        this.linkEl.setAttribute('href', href);
        this.saveTheme(key in this.themes ? key : 'default');
        ConsoleManager.log(`Theme: ${key}`, 'info');
    },

    toggleTheme() {
        const keys = Object.keys(this.themes);
        const currentHref = this.linkEl ? this.linkEl.getAttribute('href') : 'style.css';
        const currentKey = keys.find(k => this.themes[k] === currentHref) || 'default';
        const idx = keys.indexOf(currentKey);
        const next = keys[(idx + 1) % keys.length];
        this.applyTheme(next);
    }
};

// ============================================================
// Changelog Manager (release notes display)
// ============================================================
const ChangelogManager = {
    releaseUrl: null,
    cachedNotes: null,

    async show(version = null) {
        const modal = document.getElementById('changelogModal');
        const loading = document.getElementById('changelogLoading');
        const content = document.getElementById('changelogContent');
        const error = document.getElementById('changelogError');

        // Show modal with loading state
        modal.classList.add('active');
        loading.style.display = 'block';
        content.style.display = 'none';
        error.style.display = 'none';

        try {
            // Get release notes from update check result or fetch fresh
            let notes = null;
            let releaseVersion = version;
            let releaseDate = '';
            let releaseUrl = 'https://github.com/meizhong986/WhisperJAV/releases';

            if (UpdateManager.updateInfo && UpdateManager.updateInfo.version_info) {
                notes = UpdateManager.updateInfo.release_notes;
                releaseVersion = UpdateManager.updateInfo.latest_version;
                releaseUrl = UpdateManager.updateInfo.release_url || releaseUrl;
            } else if (window.pywebview && pywebview.api) {
                // Fetch fresh
                const result = await pywebview.api.check_for_updates(false);
                if (result.success && result.release_notes) {
                    notes = result.release_notes;
                    releaseVersion = result.latest_version;
                    releaseUrl = result.release_url || releaseUrl;
                }
            }

            this.releaseUrl = releaseUrl;

            if (notes) {
                // Parse and display notes
                document.getElementById('changelogVersion').textContent = `v${releaseVersion}`;
                document.getElementById('changelogDate').textContent = releaseDate;
                document.getElementById('changelogNotes').innerHTML = this.parseMarkdown(notes);

                loading.style.display = 'none';
                content.style.display = 'block';
            } else {
                // Show error state
                loading.style.display = 'none';
                error.style.display = 'block';
            }
        } catch (err) {
            console.error('Failed to load changelog:', err);
            loading.style.display = 'none';
            error.style.display = 'block';
        }
    },

    close() {
        const modal = document.getElementById('changelogModal');
        modal.classList.remove('active');
    },

    openGitHub() {
        const url = this.releaseUrl || 'https://github.com/meizhong986/WhisperJAV/releases';
        window.open(url, '_blank');
    },

    // Simple markdown to HTML converter for release notes
    parseMarkdown(text) {
        if (!text) return '';

        // Escape HTML
        let html = text
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');

        // Headers
        html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
        html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
        html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');

        // Bold and italic
        html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
        html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');

        // Code blocks
        html = html.replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>');

        // Inline code
        html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Links
        html = html.replace(/\[([^\]]+)\]\(([^)]+)\)/g, '<a href="$2" target="_blank">$1</a>');

        // Lists
        html = html.replace(/^\s*[-*]\s+(.+)$/gm, '<li>$1</li>');
        html = html.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');

        // Paragraphs (lines not already wrapped)
        html = html.replace(/^(?!<[hulo]|<li|<pre)(.+)$/gm, '<p>$1</p>');

        // Clean up empty paragraphs
        html = html.replace(/<p><\/p>/g, '');

        return html;
    }
};

// ============================================================
// Update Manager (version checking and update notifications)
// ============================================================
const UpdateManager = {
    updateInfo: null,
    releaseUrl: null,

    async init() {
        // Bind event handlers
        // v1.8.14: critical-update "Update Now" no longer triggers in-GUI pip install.
        // Users are sent to the GitHub releases page for installer + upgrade instructions.
        document.getElementById('updateNowBtn')?.addEventListener('click', () => this.openReleasePage());
        document.getElementById('updateDismissBtn')?.addEventListener('click', () => this.dismiss());
        document.getElementById('updateReleaseNotesBtn')?.addEventListener('click', () => this.openReleaseNotes());

        // Check for updates after a short delay (don't block startup)
        setTimeout(() => this.checkForUpdates(), 3000);
    },

    async checkForUpdates(force = false) {
        if (!window.pywebview || !pywebview.api) {
            console.log('PyWebView API not ready for update check');
            return;
        }

        try {
            const result = await pywebview.api.check_for_updates(force);

            if (!result.success) {
                console.warn('Update check failed:', result.error);
                return;
            }

            this.updateInfo = result;

            if (result.update_available) {
                // Check if user dismissed this version
                const dismissed = await this.getDismissedVersion();
                if (dismissed && dismissed.version === result.latest_version) {
                    // Check notification level - always show critical
                    if (result.notification_level !== 'critical') {
                        console.log(`Update ${result.latest_version} was dismissed`);
                        return;
                    }
                }

                this.showBanner(result);
            }
        } catch (error) {
            console.error('Update check error:', error);
        }
    },

    async getDismissedVersion() {
        try {
            const result = await pywebview.api.get_dismissed_update();
            return result.success ? result.dismissed : null;
        } catch (error) {
            return null;
        }
    },

    showBanner(info) {
        const level = info.notification_level || 'minor';

        // Store release URL
        this.releaseUrl = info.release_url;

        // Critical updates: show the full banner (rare, important)
        if (level === 'critical') {
            const banner = document.getElementById('updateBanner');
            const title = document.getElementById('updateTitle');
            const version = document.getElementById('updateVersion');
            if (banner && title && version) {
                title.textContent = 'Critical Update Available';
                version.textContent = `v${info.latest_version} is now available (you have v${info.current_version})`;
                banner.className = 'update-banner visible critical';
            }
            console.log(`Showing critical update banner: ${info.current_version} -> ${info.latest_version}`);
            return;
        }

        // Non-critical: subtle inline indicator in header
        const indicator = document.getElementById('updateIndicator');
        const indicatorText = document.getElementById('updateIndicatorText');
        if (indicator && indicatorText) {
            indicatorText.textContent = `v${info.latest_version} available`;
            indicator.style.display = 'inline-flex';
            indicator.onclick = (e) => {
                e.preventDefault();
                ChangelogManager.show();
            };
        }

        console.log(`Showing update indicator: ${info.current_version} -> ${info.latest_version} (${level})`);
    },

    hideBanner() {
        const banner = document.getElementById('updateBanner');
        if (banner) {
            banner.classList.remove('visible');
        }
        const indicator = document.getElementById('updateIndicator');
        if (indicator) {
            indicator.style.display = 'none';
        }
    },

    async dismiss() {
        if (!this.updateInfo) return;

        // Record dismissal
        try {
            await pywebview.api.dismiss_update_notification(this.updateInfo.latest_version);
        } catch (error) {
            console.error('Failed to record dismissal:', error);
        }

        this.hideBanner();
        ConsoleManager.log('Update notification dismissed', 'info');
    },

    openReleaseNotes() {
        // Show the changelog modal instead of opening browser
        ChangelogManager.show();
    },

    async openReleasePage() {
        // v1.8.14: replaces the legacy in-GUI pip-install update path.
        // Opens the GitHub releases page where users follow the documented
        // installer/upgrade instructions for their platform.
        const url = this.releaseUrl || 'https://github.com/meizhong986/WhisperJAV/releases';
        try {
            await pywebview.api.open_url(url);
        } catch (err) {
            // Fallback: open in new window if pywebview API unavailable
            window.open(url, '_blank');
        }
        this.hideBanner();
    },

    async startUpdate() {
        // Confirm with user
        if (!confirm(I18n.t('WhisperJAV will close and update. The application will restart automatically after the update completes.\n\nContinue?'))) {
            return;
        }

        // Show progress overlay
        const overlay = document.getElementById('updateProgressOverlay');
        const stepEl = document.getElementById('updateProgressStep');

        if (overlay) {
            overlay.classList.add('visible');
        }

        if (stepEl) {
            stepEl.textContent = 'Starting update process...';
        }

        try {
            // Hide the banner
            this.hideBanner();

            // Start update via API
            const result = await pywebview.api.start_update(false);

            if (result.success) {
                if (stepEl) {
                    stepEl.textContent = 'Closing application for update...';
                }

                ConsoleManager.log('Update started, GUI will close...', 'info');

                // Give user a moment to see the message, then close
                setTimeout(() => {
                    // Close the window - the update wrapper will handle the rest
                    if (window.pywebview && window.pywebview.api) {
                        // Use window close if available
                        window.close();
                    }
                }, 1500);
            } else {
                // Update failed to start
                if (overlay) {
                    overlay.classList.remove('visible');
                }
                ErrorHandler.show('Update Failed', result.error || 'Failed to start update process');
            }
        } catch (error) {
            // Hide overlay on error
            if (overlay) {
                overlay.classList.remove('visible');
            }
            ErrorHandler.show('Update Error', error.toString());
        }
    }
};

// ============================================================
// Update Check Manager (manual update check from menu)
// ============================================================
const UpdateCheckManager = {
    modal: null,

    init() {
        this.modal = document.getElementById('updateCheckModal');
        if (!this.modal) {
            console.warn('UpdateCheckManager: modal not found');
            return;
        }

        // Menu item click
        const checkBtn = document.getElementById('checkUpdatesBtn');
        if (checkBtn) {
            checkBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                document.getElementById('themeMenu')?.classList.remove('active');
                this.show();
            });
        }

        // Modal close handlers
        document.getElementById('updateCheckModalClose')?.addEventListener('click', () => this.close());
        document.getElementById('updateCheckLater')?.addEventListener('click', () => this.close());
        document.getElementById('updateCheckNow')?.addEventListener('click', () => this.startUpdate());
        document.getElementById('updateCheckDownload')?.addEventListener('click', () => this.openDownloadPage());

        // Close on overlay click
        this.modal.addEventListener('click', (e) => {
            if (e.target === this.modal) this.close();
        });

        // Close on Escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && this.modal.classList.contains('active')) {
                this.close();
            }
        });
    },

    async show() {
        // Reset and show loading state
        this.showLoading();
        this.modal.classList.add('active');

        try {
            // Force fresh check (bypass cache)
            const result = await pywebview.api.check_for_updates(true);
            this.showResult(result);
        } catch (err) {
            console.error('Update check error:', err);
            this.showError(err);
        }
    },

    // Store the last result for update actions
    lastResult: null,

    showLoading() {
        document.getElementById('updateCheckLoading').style.display = 'block';
        document.getElementById('updateCheckResult').style.display = 'none';
        document.getElementById('updateCheckError').style.display = 'none';
    },

    showResult(result) {
        this.lastResult = result;
        document.getElementById('updateCheckLoading').style.display = 'none';
        document.getElementById('updateCheckResult').style.display = 'block';

        // Set current version info
        document.getElementById('updateCurrentVersion').textContent = 'v' + result.current_version;

        // Show commit hash if available
        const commitEl = document.getElementById('updateCurrentCommit');
        if (commitEl && result.current_commit) {
            commitEl.textContent = '(' + result.current_commit.substring(0, 7) + ')';
            commitEl.style.display = 'inline';
        } else if (commitEl) {
            commitEl.style.display = 'none';
        }

        // === Stable Release Track ===
        this.updateStableTrack(result);

        // === Development Track ===
        this.updateDevTrack(result);
    },

    updateStableTrack(result) {
        const stableUpToDate = document.getElementById('stableUpToDate');
        const stableUpdateAvailable = document.getElementById('stableUpdateAvailable');
        const stableReleaseNotes = document.getElementById('stableReleaseNotes');
        const stableActions = document.getElementById('stableActions');
        const stableLatestVersion = document.getElementById('stableLatestVersion');
        const stableNewVersion = document.getElementById('stableNewVersion');
        const stableBadge = document.getElementById('stableUpdateBadge');

        if (result.update_available && result.latest_version) {
            // Stable update available
            stableUpToDate.style.display = 'none';
            stableUpdateAvailable.style.display = 'flex';
            stableNewVersion.textContent = result.latest_version;

            // Set badge color based on notification level
            const level = result.notification_level || 'patch';
            stableBadge.textContent = level.toUpperCase();
            stableBadge.className = 'update-badge ' + level;

            // Show release notes if available
            if (result.release_notes) {
                const notesContent = document.getElementById('stableReleaseNotesContent');
                notesContent.innerHTML = this.parseMarkdown(result.release_notes);
                stableReleaseNotes.style.display = 'block';
            } else {
                stableReleaseNotes.style.display = 'none';
            }

            // v1.8.14: in-GUI pip-install path retired. All update paths
            // (major, minor, patch) now send users to the GitHub releases page
            // for installer + upgrade instructions. Single button for all levels.
            stableActions.innerHTML = '<button id="updateToStable" class="btn btn-primary btn-sm">Open Release Page</button>';
            document.getElementById('updateToStable').addEventListener('click', () => this.openDownloadPage());
            stableActions.style.display = 'block';
        } else {
            // Up to date with stable
            stableUpToDate.style.display = 'flex';
            stableLatestVersion.textContent = result.current_version;
            stableUpdateAvailable.style.display = 'none';
            stableReleaseNotes.style.display = 'none';
            stableActions.style.display = 'none';
        }
    },

    updateDevTrack(result) {
        const devUpToDate = document.getElementById('devUpToDate');
        const devUpdateAvailable = document.getElementById('devUpdateAvailable');
        const devCommitsList = document.getElementById('devCommitsList');
        const devActions = document.getElementById('devActions');
        const devCommitsAhead = document.getElementById('devCommitsAhead');
        const devRecentCommits = document.getElementById('devRecentCommits');

        if (result.dev_update_available && result.dev_commits_ahead > 0) {
            // Dev updates available
            devUpToDate.style.display = 'none';
            devUpdateAvailable.style.display = 'flex';
            devCommitsAhead.textContent = result.dev_commits_ahead;

            // Show recent commits list
            if (result.dev_recent_commits && result.dev_recent_commits.length > 0) {
                devRecentCommits.innerHTML = result.dev_recent_commits
                    .slice(0, 5) // Show max 5 recent commits
                    .map(commit => {
                        const shortSha = commit.short_sha || commit.sha.substring(0, 7);
                        const message = this.escapeHtml(commit.message.split('\n')[0]); // First line only
                        return `<li><code>${shortSha}</code> ${message}</li>`;
                    })
                    .join('');
                devCommitsList.style.display = 'block';
            } else {
                devCommitsList.style.display = 'none';
            }

            // v1.8.14: in-GUI pip-install path retired. Dev users are sent to
            // the same GitHub releases page; instructions for getting dev builds
            // are documented in the repo / release notes.
            devActions.innerHTML = '<button id="updateToDev" class="btn btn-secondary btn-sm">Open Release Page</button>';
            document.getElementById('updateToDev').addEventListener('click', () => this.openDownloadPage());
            devActions.style.display = 'block';
        } else {
            // Up to date with dev
            devUpToDate.style.display = 'flex';
            devUpdateAvailable.style.display = 'none';
            devCommitsList.style.display = 'none';
            devActions.style.display = 'none';
        }
    },

    showError(error) {
        document.getElementById('updateCheckLoading').style.display = 'none';
        document.getElementById('updateCheckResult').style.display = 'none';
        document.getElementById('updateCheckError').style.display = 'block';
    },

    async startUpdate(track = 'stable') {
        // Close modal
        this.close();

        // Use existing UpdateManager to show progress and start update
        // Both tracks use the same update mechanism (pip install from GitHub)
        // The difference is just which version was chosen
        console.log('Starting update from track:', track);
        UpdateManager.startUpdate();
    },

    async openDownloadPage() {
        // Open GitHub releases in browser
        try {
            await pywebview.api.open_url('https://github.com/meizhong986/WhisperJAV/releases');
        } catch (err) {
            // Fallback: open in new window
            window.open('https://github.com/meizhong986/WhisperJAV/releases', '_blank');
        }
        this.close();
    },

    close() {
        this.modal.classList.remove('active');
    },

    escapeHtml(text) {
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    },

    parseMarkdown(text) {
        // Simple markdown to HTML conversion
        if (!text) return '';
        return text
            .replace(/^### (.+)$/gm, '<h4>$1</h4>')
            .replace(/^## (.+)$/gm, '<h3>$1</h3>')
            .replace(/^# (.+)$/gm, '<h2>$1</h2>')
            .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
            .replace(/`([^`]+)`/g, '<code>$1</code>')
            .replace(/^\* (.+)$/gm, '<li>$1</li>')
            .replace(/^- (.+)$/gm, '<li>$1</li>')
            .replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>')
            .replace(/\n\n/g, '<br><br>');
    }
};

// ============================================================
// Ollama State Manager — centralized Ollama readiness state
// ============================================================
const OllamaStateManager = {
    // States: CHECKING, NOT_INSTALLED, NO_MODEL, READY
    currentState: null,
    localModels: [],
    recommendation: { model: 'gemma3:4b', size: '2.5 GB', quality: 'Good' },

    // Curated models config loaded from backend JSON
    // Each entry: { model: 'gemma3:4b', size: '2.5 GB' }
    curatedModelsConfig: [],

    // DOM element mapping per tab
    elements: {
        ensemble: {
            panel: 'ensembleOllamaPanel',
            checking: 'ensembleOllamaChecking',
            notInstalled: 'ensembleOllamaNotInstalled',
            noModel: 'ensembleOllamaNoModel',
            ready: 'ensembleOllamaReady',
            recModel: 'ensembleRecModel',
            recSize: 'ensembleRecSize',
            cmd: 'ensembleOllamaCmd'
        },
        srt: {
            panel: 'srtOllamaPanel',
            checking: 'srtOllamaChecking',
            notInstalled: 'srtOllamaNotInstalled',
            noModel: 'srtOllamaNoModel',
            ready: 'srtOllamaReady',
            recModel: 'srtRecModel',
            recSize: 'srtRecSize',
            cmd: 'srtOllamaCmd'
        }
    },

    // Derived curated model names (for READY detection)
    get curatedModels() {
        return this.curatedModelsConfig.map(c => c.model);
    },

    // Build a size lookup from curatedModelsConfig
    getSizeLabel(modelName) {
        const entry = this.curatedModelsConfig.find(c => c.model === modelName);
        return entry ? entry.size : null;
    },

    // Get display label for a model (short label if available, else model name)
    getDisplayLabel(modelName) {
        const entry = this.curatedModelsConfig.find(c => c.model === modelName);
        return entry && entry.label ? entry.label : modelName;
    },

    // Check if a local model matches a given model name (prefix matching for tags)
    modelMatches(localModel, targetModel) {
        return localModel === targetModel ||
               localModel.startsWith(targetModel + ':') ||
               targetModel.startsWith(localModel);
    },

    // Check if a model is installed locally
    isInstalled(modelName) {
        return this.localModels.some(lm => this.modelMatches(lm, modelName));
    },

    async loadCuratedModels() {
        if (this.curatedModelsConfig.length > 0) return; // already loaded
        try {
            const result = await pywebview.api.get_ollama_curated_models();
            if (result.success && result.models) {
                this.curatedModelsConfig = result.models;
            }
        } catch (e) {
            // Fallback — top 3 from curated list so GUI doesn't break
            this.curatedModelsConfig = [
                { model: 'hf.co/mradermacher/shisa-v2.1-qwen3-8b-GGUF:Q8_0', size: '8.7 GB', label: 'Shisa-v2.1-Qwen3-8B Q8' },
                { model: 'huihui_ai/qwen2.5-abliterate:7b-instruct-q4_K_M', size: '4.7 GB', label: 'Qwen2.5-7B-Abliterated Q4' },
                { model: 'dolphin-llama3:8b-256k-v2.9-q4_K_M', size: '4.8 GB', label: 'Dolphin-Llama3-8B-256K Q4' },
            ];
        }
    },

    async checkStatus() {
        this.currentState = 'CHECKING';
        await this.loadCuratedModels();
        try {
            const status = await pywebview.api.detect_ollama();
            if (!status.installed) {
                this.currentState = 'NOT_INSTALLED';
                this.localModels = [];
                return;
            }
            if (!status.running) {
                // Try auto-start (Marco's expectation)
                try {
                    await pywebview.api.start_ollama_server();
                    // Re-check after start attempt
                    const recheck = await pywebview.api.detect_ollama();
                    if (!recheck.running) {
                        this.currentState = 'NOT_INSTALLED';
                        this.localModels = [];
                        return;
                    }
                } catch (e) {
                    this.currentState = 'NOT_INSTALLED';
                    this.localModels = [];
                    return;
                }
            }
            // Server is running — check for models
            try {
                const result = await pywebview.api.list_ollama_models();
                if (result.success && result.models) {
                    this.localModels = result.models.map(m => m.name || m);
                } else {
                    this.localModels = [];
                }
            } catch (e) {
                this.localModels = [];
            }
            // Check if any curated translation model is available locally
            const hasCurated = this.localModels.some(lm =>
                this.curatedModels.some(cm => lm === cm || lm.startsWith(cm + ':') || cm.startsWith(lm))
            );
            if (hasCurated || this.localModels.length > 0) {
                this.currentState = 'READY';
            } else {
                this.currentState = 'NO_MODEL';
                // Try to get recommendation
                try {
                    const rec = await pywebview.api.recommend_ollama_model();
                    if (rec.success && rec.model) {
                        this.recommendation = {
                            model: rec.model,
                            size: rec.size || '2.5 GB',
                            quality: rec.quality || 'Good'
                        };
                    }
                } catch (e) {
                    // Keep default recommendation
                }
            }
        } catch (e) {
            this.currentState = 'NOT_INSTALLED';
            this.localModels = [];
        }
    },

    updateUI(tabPrefix) {
        const els = this.elements[tabPrefix];
        if (!els) return;

        const panel = document.getElementById(els.panel);
        if (!panel) return;

        panel.style.display = 'block';

        // Hide all state divs
        const checking = document.getElementById(els.checking);
        const notInstalled = document.getElementById(els.notInstalled);
        const noModel = document.getElementById(els.noModel);
        const ready = document.getElementById(els.ready);

        if (checking) checking.style.display = 'none';
        if (notInstalled) notInstalled.style.display = 'none';
        if (noModel) noModel.style.display = 'none';
        if (ready) ready.style.display = 'none';

        switch (this.currentState) {
            case 'CHECKING':
                if (checking) checking.style.display = 'inline-flex';
                break;
            case 'NOT_INSTALLED':
                if (notInstalled) notInstalled.style.display = 'block';
                break;
            case 'NO_MODEL':
                if (noModel) noModel.style.display = 'block';
                // Populate recommendation
                const recModel = document.getElementById(els.recModel);
                const recSize = document.getElementById(els.recSize);
                const cmd = document.getElementById(els.cmd);
                if (recModel) recModel.textContent = this.recommendation.model;
                if (recSize) recSize.textContent = `(${this.recommendation.size})`;
                if (cmd) cmd.textContent = `ollama pull ${this.recommendation.model}`;
                break;
            case 'READY':
                if (ready) ready.style.display = 'flex';
                break;
        }
    },

    updateAllPanels() {
        this.updateUI('ensemble');
        this.updateUI('srt');
    },

    copyCommand(text) {
        if (navigator.clipboard) {
            navigator.clipboard.writeText(text).then(() => {
                ConsoleManager.log('Command copied to clipboard', 'info');
            }).catch(() => {});
        }
    },

    isReady() {
        return this.currentState === 'READY';
    }
};

// ============================================================
// Ollama Pull Modal — download confirmation + progress
// ============================================================
const OllamaPullModal = {
    _modelName: null,
    _modelSize: null,
    _tabContext: null,
    _selectEl: null,

    open(modelName, modelSize, tabContext, selectEl) {
        this._modelName = modelName;
        this._modelSize = modelSize;
        this._tabContext = tabContext;
        this._selectEl = selectEl;

        // Populate confirm state
        document.getElementById('ollamaPullModelName').textContent = modelName;
        document.getElementById('ollamaPullModelSize').textContent = modelSize;

        // Show confirm, hide others
        document.getElementById('ollamaPullConfirm').style.display = '';
        document.getElementById('ollamaPullProgress').style.display = 'none';
        document.getElementById('ollamaPullSuccess').style.display = 'none';
        document.getElementById('ollamaPullError').style.display = 'none';

        // Show buttons
        const footer = document.getElementById('ollamaPullModalFooter');
        footer.style.display = '';
        document.getElementById('ollamaPullCancelBtn').style.display = '';
        document.getElementById('ollamaPullDownloadBtn').style.display = '';

        // Show modal
        const modal = document.getElementById('ollamaPullModal');
        modal.style.display = 'flex';

        // Bind buttons
        document.getElementById('ollamaPullCancelBtn').onclick = () => this.cancel();
        document.getElementById('ollamaPullDownloadBtn').onclick = () => this.startDownload();
        document.getElementById('ollamaPullCloseBtn').onclick = () => this.cancel();
    },

    cancel() {
        // Revert dropdown to previous value
        if (this._selectEl) {
            this._selectEl.value = ProviderUIManager._previousOllamaValue[this._tabContext] || '';
        }
        this.close();
    },

    close() {
        document.getElementById('ollamaPullModal').style.display = 'none';
    },

    async startDownload() {
        const modelName = this._modelName;

        // Switch to progress state
        document.getElementById('ollamaPullConfirm').style.display = 'none';
        document.getElementById('ollamaPullProgress').style.display = '';
        document.getElementById('ollamaPullProgressModel').textContent = modelName;
        document.getElementById('ollamaPullDownloadBtn').style.display = 'none';

        // Show indeterminate progress (API doesn't support streaming progress)
        const progressBar = document.getElementById('ollamaPullProgressBar');
        progressBar.style.width = '0%';
        progressBar.classList.add('indeterminate');
        document.getElementById('ollamaPullProgressText').textContent = 'Downloading... check the terminal for progress. This may take a few minutes.';

        // Disable cancel during download (pull_ollama_model is blocking)
        document.getElementById('ollamaPullCancelBtn').textContent = 'Please wait...';
        document.getElementById('ollamaPullCancelBtn').disabled = true;

        try {
            const result = await pywebview.api.pull_ollama_model(modelName);

            progressBar.classList.remove('indeterminate');

            if (result.success) {
                // Success state
                document.getElementById('ollamaPullProgress').style.display = 'none';
                document.getElementById('ollamaPullSuccess').style.display = '';
                document.getElementById('ollamaPullModalFooter').style.display = 'none';

                // Refresh local models and rebuild dropdown
                await OllamaStateManager.checkStatus();
                OllamaStateManager.updateAllPanels();

                // Auto-close after 1.5s and select the model
                setTimeout(() => {
                    this.close();
                    // Rebuild dropdown in both tabs if needed
                    ProviderUIManager.updateModelDropdown('ollama', this._tabContext);

                    // Auto-select the newly installed model
                    const els = ProviderUIManager.tabElements[this._tabContext];
                    const modelSelect = document.getElementById(els.model);
                    if (modelSelect) {
                        modelSelect.value = modelName;
                        ProviderUIManager._previousOllamaValue[this._tabContext] = modelName;
                    }

                    ConsoleManager.log(`Model ${modelName} downloaded successfully`, 'success');
                }, 1500);
            } else {
                // Error state
                this._showError(result.error || 'Download failed. Please try again.');
            }
        } catch (e) {
            progressBar.classList.remove('indeterminate');
            this._showError(e.message || 'Download failed. Please check your connection.');
        }
    },

    _showError(message) {
        document.getElementById('ollamaPullProgress').style.display = 'none';
        document.getElementById('ollamaPullError').style.display = '';
        document.getElementById('ollamaPullErrorText').textContent = message;

        // Re-enable cancel
        const cancelBtn = document.getElementById('ollamaPullCancelBtn');
        cancelBtn.textContent = 'Cancel';
        cancelBtn.disabled = false;
        cancelBtn.style.display = '';
        document.getElementById('ollamaPullDownloadBtn').style.display = 'none';
    }
};

// ============================================================
// Provider UI Manager — centralized provider-change handler
// ============================================================
// v1.10.0 (REQ2, owner W22 (1)): llama-cpp ('local') was removed; Ollama is the only
// local translator. A saved 'local' choice -- in browser storage or in the translate
// settings file -- is read as 'ollama'. The backend prints the owner's one line (W43)
// once; it is shown in this console once as well.
function migrateRemovedProvider(provider) {
    if (provider !== 'local') return provider;
    if (!migrateRemovedProvider._noted) {
        migrateRemovedProvider._noted = true;
        reportSavedLocalProvider(true);
    }
    return 'ollama';
}

async function reportSavedLocalProvider(seenInBrowser) {
    try {
        const r = await pywebview.api.saved_local_provider_notice(!!seenInBrowser);
        if (r && r.text && !reportSavedLocalProvider._shown) {
            reportSavedLocalProvider._shown = true;
            ConsoleManager.log(r.text, 'warning');
        }
    } catch (e) {
        console.warn('Could not report the saved llama-cpp choice:', e);
    }
}

const ProviderUIManager = {
    // Tab context element mapping
    tabElements: {
        ensemble: {
            provider: 'ensembleTranslateProvider',
            model: 'ensembleTranslateModel',
            modelOverride: 'ensembleTranslateModelOverride',
            apiKeyRow: null,
            ollamaPanel: 'ensembleOllamaPanel'
        },
        srt: {
            provider: 'translatorProvider',
            model: 'translatorModel',
            modelOverride: 'translatorCustomModel',
            apiKeyRow: 'translatorApiKeyRow',
            ollamaPanel: 'srtOllamaPanel'
        }
    },

    async onProviderChange(provider, tabContext) {
        const els = this.tabElements[tabContext];
        if (!els) return;

        // v1.10.0: a saved llama-cpp ('local') choice is read as Ollama.
        if (provider === 'local') {
            provider = migrateRemovedProvider(provider);
            const dd = document.getElementById(els.provider);
            if (dd) dd.value = provider;
        }

        const ollamaPanel = document.getElementById(els.ollamaPanel);
        const apiKeyRow = els.apiKeyRow ? document.getElementById(els.apiKeyRow) : null;
        const modelEl = document.getElementById(els.model);
        const modelOverrideEl = document.getElementById(els.modelOverride);

        // Persist provider selection
        try {
            localStorage.setItem(`whisperjav_${tabContext}_provider`, provider);
        } catch (e) {}

        if (!provider || provider === '') {
            // Blank placeholder — hide everything
            if (ollamaPanel) ollamaPanel.style.display = 'none';
            if (apiKeyRow) apiKeyRow.style.display = 'none';
            return;
        }

        TranslatorManager.setOverridePlaceholder(modelOverrideEl, provider);

        if (provider === 'ollama') {
            if (apiKeyRow) apiKeyRow.style.display = 'none';
            if (ollamaPanel) ollamaPanel.style.display = 'block';

            // Show "Looking for Ollama server..." immediately
            OllamaStateManager.currentState = 'CHECKING';
            OllamaStateManager.updateUI(tabContext);

            await OllamaStateManager.checkStatus();
            OllamaStateManager.updateUI(tabContext);

            if (OllamaStateManager.currentState === 'NOT_INSTALLED') {
                // No server — hide model dropdown entirely
                if (modelEl) modelEl.style.display = 'none';
                if (modelOverrideEl) modelOverrideEl.style.display = 'none';
            } else {
                // READY or NO_MODEL — show dropdown (pull flow handles uninstalled)
                if (modelEl) modelEl.style.display = '';
                if (modelOverrideEl) modelOverrideEl.style.display = '';
                this.updateModelDropdown('ollama', tabContext);
            }
        } else {
            // Cloud / custom provider
            if (apiKeyRow) apiKeyRow.style.display = '';
            if (ollamaPanel) ollamaPanel.style.display = 'none';
            if (modelEl) modelEl.style.display = '';
            if (modelOverrideEl) modelOverrideEl.style.display = '';
            this.updateModelDropdown(provider, tabContext);
        }
    },

    // Track previous dropdown value for revert on cancel
    _previousOllamaValue: { ensemble: '', srt: '' },

    updateModelDropdown(provider, tabContext) {
        const els = this.tabElements[tabContext];
        if (!els) return;

        const modelSelect = document.getElementById(els.model);
        if (!modelSelect) return;


        const currentValue = modelSelect.value;

        if (provider === 'ollama') {
            // Build optgroup-based dropdown
            this._buildOllamaDropdown(modelSelect, currentValue, tabContext);
            return;
        }

        // Non-Ollama providers — flat list
        modelSelect.innerHTML = TranslatorManager.modelOptionsHtml(provider);

        // A value the list no longer offers falls back to "Default"
        if (currentValue && Array.from(modelSelect.options).some(o => o.value === currentValue)) {
            modelSelect.value = currentValue;
        }

    },

    _buildOllamaDropdown(modelSelect, currentValue, tabContext) {
        const installed = OllamaStateManager.localModels;
        const curated = OllamaStateManager.curatedModelsConfig;

        // "Installed Models" group — use short label if curated, else raw model name
        const installedOptions = installed.map(m => {
            const label = OllamaStateManager.getDisplayLabel(m);
            const size = OllamaStateManager.getSizeLabel(m);
            const sizeStr = size ? ` (${size})` : '';
            return `<option value="${m}">${label}${sizeStr}</option>`;
        });

        // "Top Recommendations" group — curated models NOT already installed
        const uninstalled = curated.filter(c =>
            !installed.some(lm => OllamaStateManager.modelMatches(lm, c.model))
        );
        const recOptions = uninstalled.map(c => {
            const label = c.label || c.model;
            return `<option value="${c.model}">${label} (${c.size})</option>`;
        });

        let html = '<option value="" disabled selected>\u2014 Select a model \u2014</option>';

        // Installed group
        html += '<optgroup label="Installed Models">';
        if (installedOptions.length > 0) {
            html += installedOptions.join('');
        } else {
            html += '<option value="" disabled>(none installed)</option>';
        }
        html += '</optgroup>';

        // Recommendations group
        html += '<optgroup label="Top Recommendations">';
        if (recOptions.length > 0) {
            html += recOptions.join('');
        } else {
            html += '<option value="" disabled>(all installed)</option>';
        }
        html += '</optgroup>';

        modelSelect.innerHTML = html;

        // Restore previous selection if it exists
        if (currentValue && installed.some(lm => OllamaStateManager.modelMatches(lm, currentValue))) {
            modelSelect.value = currentValue;
        }

        // Store current value for revert on cancel
        this._previousOllamaValue[tabContext] = modelSelect.value;

        // Bind change handler for uninstalled model detection
        // Remove old handler, add new one
        const newSelect = modelSelect.cloneNode(true);
        modelSelect.parentNode.replaceChild(newSelect, modelSelect);
        newSelect.addEventListener('change', (e) => {
            this._onOllamaModelChange(e.target, tabContext);
        });
    },

    _onOllamaModelChange(selectEl, tabContext) {
        const selectedModel = selectEl.value;
        if (!selectedModel) return;

        // Check if model is installed
        if (OllamaStateManager.isInstalled(selectedModel)) {
            // Installed — normal selection
            this._previousOllamaValue[tabContext] = selectedModel;
            return;
        }

        // Uninstalled — open pull confirmation
        const size = OllamaStateManager.getSizeLabel(selectedModel) || 'unknown size';
        OllamaPullModal.open(selectedModel, size, tabContext, selectEl);
    }
};

// ============================================================
// Translator Manager (Tab 4 - Standalone Translation)
// ============================================================
const TranslatorManager = {
    // State — file input uses shared AppState.selectedFiles via the SOURCE section
    state: {
        isRunning: false,
        progress: 0,
        currentFile: null
    },

    // Provider model options (Ollama models are now driven by OllamaStateManager).
    // The first entry is the default in providers.py. The "Default" option names it.
    providerModels: {
        // #325: deepseek-chat/-reasoner deprecate 2026-07-24; v4 names per
        // https://api-docs.deepseek.com/ (pro = thinking; flash is sent with thinking off).
        // v1.9.5 (PR #457): flash is now 'deepseek-flash'; 'deepseek-v4-flash' still accepted.
        deepseek: ['deepseek-flash', 'deepseek-v4-pro'],
        // WP-002: 2.0 / 1.5 are retired. 3.1 Pro (preview) added for harder material.
        gemini: ['gemini-3.6-flash', 'gemini-3.8-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview'],
        // 1.10.2 (owner W624 A): the current three, Haiku 5.5 (the default) first; the 3.x names had left Anthropic's list.
        claude: ['claude-haiku-5-5', 'claude-sonnet-5-5', 'claude-opus-5-5'],
        gpt: ['gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.1-sol'],
        // #325: the routed DeepSeek model was deprecated 2026-07-24 alongside the
        // direct one; v4-flash is now published on OpenRouter, so both agree again.
        // Claude and GPT slugs checked against openrouter.ai/api/v1/models.
        openrouter: ['deepseek/deepseek-v4-flash', 'deepseek/deepseek-v4-pro', 'anthropic/claude-haiku-5.5',
                     'anthropic/claude-sonnet-5.5', 'openai/gpt-6-luna'],
        // Names checked against api.trustedrouter.com/v1/models; Test Connection adds the whole list.
        trustedrouter: ['deepseek/deepseek-v4-flash', 'deepseek/deepseek-v4-pro', 'anthropic/claude-haiku-5.5',
                        'anthropic/claude-sonnet-5.5', 'openai/gpt-6-luna'],
        // The bare glm-4 names are gone from Zhipu's list. glm-4.7-flash is free.
        glm: ['glm-4.7-flash', 'glm-5.3-flash', 'glm-5.3'],
        // Groq shut down the Llama 3 and Mixtral models.
        groq: ['openai/gpt-oss-120b', 'openai/gpt-oss-20b'],
        // 1.10.4 (#529): OpenCode's default only; Test Connection adds the models the key can use.
        opencode: ['deepseek-v4.1-flash'],
        custom: []
    },

    /**
     * Build the model drop-down options of a cloud provider.
     * The blank option names the default model and follows a later change of the default.
     * Every model, the default too, is also listed under its own name.
     * So a remembered pick of the default by name is restored exactly.
     * @param {string} provider - Provider key, such as 'claude'.
     * @returns {string} The option elements as HTML.
     */
    modelOptionsHtml(provider) {
        const models = this.providerModels[provider] || [];
        const label = models.length ? `Default (${models[0]})` : 'No default - type a model';
        return `<option value="">${label}</option>` +
            models.map(m => `<option value="${m}">${m}</option>`).join('');
    },

    /**
     * Make the model override box say which default it replaces.
     * Ollama keeps the box's original placeholder.
     * @param {HTMLInputElement|null} input - The override box.
     * @param {string} provider - Provider key, such as 'claude'.
     * @returns {void}
     */
    /**
     * 1.10.3 (owner W624 A): after a successful Test Connection, the model menu also offers every
     * chat model the provider lists for this key (api.py test_provider_connection "models"), in a
     * group of its own below the fixed entries. The chosen entry stays chosen.
     * @param {HTMLSelectElement|null} select - The model menu.
     * @param {string} provider - Provider key, such as 'claude'.
     * @param {string[]} ids - The models the provider lists.
     * @param {string} [name] - The provider's name as the menu shows it (api.py "provider_name"; 1.10.3, owner W772).
     * @returns {number} How many models were added.
     */
    addListedModels(select, provider, ids, name) {
        if (!select || !Array.isArray(ids) || !ids.length) return 0;
        const chosen = select.value;
        const fixed = this.providerModels[provider] || [];
        const extra = ids.filter(id => typeof id === 'string' && id && !fixed.includes(id));
        select.innerHTML = this.modelOptionsHtml(provider);
        if (extra.length) {
            const group = document.createElement('optgroup');
            group.label = `Listed by ${name || provider} for this key`;
            for (const id of extra) {
                const option = document.createElement('option');
                option.value = id;
                option.textContent = id;
                group.appendChild(option);
            }
            select.appendChild(group);
        }
        if (Array.from(select.options).some(o => o.value === chosen)) select.value = chosen;
        return extra.length;
    },

    setOverridePlaceholder(input, provider) {
        if (!input) return;
        if (!('placeholder' in input.dataset)) input.dataset.placeholder = input.placeholder;
        const defaultModel = (this.providerModels[provider] || [])[0];
        if (provider === 'ollama') input.placeholder = input.dataset.placeholder;
        else input.placeholder = defaultModel ? `Optional - replaces ${defaultModel}` : 'Model name (required)';
    },

    init() {
        // Bind provider change — route through ProviderUIManager
        document.getElementById('translatorProvider')?.addEventListener('change', (e) => {
            ProviderUIManager.onProviderChange(e.target.value, 'srt');
            this.updateApiKeyStatus(e.target.value);
        });

        // Bind test connection
        document.getElementById('translatorTestConnection')?.addEventListener('click', () => this.testConnection());

        // Bind control buttons
        document.getElementById('translatorStartBtn')?.addEventListener('click', () => this.startTranslation());
        document.getElementById('translatorCancelBtn')?.addEventListener('click', () => this.cancelTranslation());

        // No default provider initialization — dropdown starts blank

        console.log('TranslatorManager initialized');
    },

    /**
     * Update Start/Cancel button states.
     * Called by FormManager.validateForm() when shared file list changes.
     */
    updateButtons() {
        const hasFiles = AppState.selectedFiles.length > 0;
        const startBtn = document.getElementById('translatorStartBtn');
        const cancelBtn = document.getElementById('translatorCancelBtn');

        if (startBtn) startBtn.disabled = !hasFiles || this.state.isRunning;
        if (cancelBtn) cancelBtn.disabled = !this.state.isRunning;
    },

    // ---- Provider & model ----

    updateModelOptions(provider) {
        // Ollama models are handled by ProviderUIManager with optgroups
        if (provider === 'ollama') {
            ProviderUIManager.updateModelDropdown('ollama', 'srt');
            return;
        }

        const modelSelect = document.getElementById('translatorModel');
        if (!modelSelect) return;

        modelSelect.innerHTML = this.modelOptionsHtml(provider);
    },

    async updateApiKeyStatus(provider) {
        const statusEl = document.getElementById('translatorApiStatus');
        if (!statusEl) return;

        // Ollama/custom providers don't need API key
        if (provider === 'ollama' || provider === 'custom') {
            if (provider === 'ollama') statusEl.textContent = 'Ollama (No API Key)';
            else statusEl.textContent = 'Custom (No API)';
            statusEl.className = 'api-status configured';
            return;
        }

        try {
            const result = await pywebview.api.get_translation_providers();
            if (result.success) {
                // FIX: compare against .id (lowercase), not .name (capitalized)
                const providerInfo = result.providers.find(p => p.id === provider);
                if (providerInfo) {
                    if (providerInfo.has_api_key) {
                        statusEl.textContent = 'Configured';
                        statusEl.className = 'api-status configured';
                    } else {
                        statusEl.textContent = 'Not Set';
                        statusEl.className = 'api-status missing';
                    }
                }
            }
        } catch (error) {
            statusEl.textContent = 'Unknown';
            statusEl.className = 'api-status';
        }
    },

    async testConnection() {
        const provider = document.getElementById('translatorProvider')?.value;
        const apiKey = document.getElementById('translatorApiKey')?.value || null;

        const testBtn = document.getElementById('translatorTestConnection');
        const originalText = I18n.englishText(testBtn);  // put back in whatever language is on then
        testBtn.textContent = 'Testing...';
        testBtn.disabled = true;

        try {
            const result = await pywebview.api.test_provider_connection(provider, apiKey);
            const statusEl = document.getElementById('translatorApiStatus');

            if (result.success) {
                ConsoleManager.log(`Connection to ${provider} successful`, 'success');
                if (statusEl) {
                    statusEl.textContent = 'Connected';
                    statusEl.className = 'api-status configured';
                }
                const listedBy = result.provider_name || provider;
                const added = this.addListedModels(document.getElementById('translatorModel'), provider, result.models, listedBy);
                if (added) ConsoleManager.log(`Model menu: ${added} more model(s) listed by ${listedBy} for this key`, 'info');
            } else {
                ConsoleManager.log(`Connection to ${provider} failed: ${result.error}`, 'error');
                if (statusEl) {
                    statusEl.textContent = 'Failed';
                    statusEl.className = 'api-status error';
                }
            }
        } catch (error) {
            ConsoleManager.log(`Connection test error: ${error.message}`, 'error');
        } finally {
            testBtn.textContent = originalText;
            testBtn.disabled = false;
        }
    },

    // ---- Translation options & execution ----

    collectOptions() {
        return {
            // Uses shared file list from SOURCE section (AppState.selectedFiles)
            inputs: AppState.selectedFiles,
            // Shared Destination section — same as transcription/ensemble tabs
            output_dir: document.getElementById('outputDir')?.value || '',
            provider: document.getElementById('translatorProvider')?.value || 'deepseek',
            model: document.getElementById('translatorCustomModel')?.value ||
                   document.getElementById('translatorModel')?.value || null,
            source_language: document.getElementById('translatorSourceLang')?.value || 'japanese',
            target_language: document.getElementById('translatorTargetLang')?.value || 'english',
            tone: document.getElementById('translatorTone')?.value || 'standard',
            movie_title: document.getElementById('translatorMovieTitle')?.value || null,
            // Renamed: actress → names (multi-line textarea)
            names: document.getElementById('translatorNames')?.value || null,
            plot: document.getElementById('translatorPlot')?.value || null,
            scene_threshold: parseFloat(document.getElementById('translatorSceneThreshold')?.value) || 60,
            max_batch_size: parseInt(document.getElementById('translatorMaxBatchSize')?.value) || 30,
            rate_limit: document.getElementById('translatorRateLimit')?.value ?
                       parseInt(document.getElementById('translatorRateLimit').value) : null,
            max_retries: parseInt(document.getElementById('translatorMaxRetries')?.value) || 3,
            endpoint: document.getElementById('translatorCustomEndpoint')?.value || null,
            api_key: document.getElementById('translatorApiKey')?.value || null,
            // Debug checkbox lives in Transcription Adv. Options but is global
            debug: document.getElementById('debugLogging')?.checked || false
        };
    },

    async startTranslation() {
        // A translation is already starting or running: this click starts nothing (1.10.2, owner W647 1).
        if (this.state.isRunning) return;

        if (AppState.selectedFiles.length === 0) {
            ErrorHandler.show('No Files', 'Add SRT files in the Source section above, then start translation.');
            return;
        }

        const options = this.collectOptions();

        try {
            this.state.isRunning = true;
            this.updateButtons();
            this.setProgress(0);
            this.setStatus('Starting...');

            const result = await pywebview.api.start_translation(options);

            if (result.success) {
                ConsoleManager.log('Translation started', 'info');
                this.startStatusPolling();
            } else {
                throw new Error(result.error || 'Failed to start translation');
            }
        } catch (error) {
            ConsoleManager.log(`Translation error: ${error.message}`, 'error');
            ErrorHandler.show('Translation Error', error.message);
            this.state.isRunning = false;
            this.updateButtons();
            this.setStatus('Error');
        }
    },

    async cancelTranslation() {
        try {
            await pywebview.api.cancel_translation();
            ConsoleManager.log('Translation cancelled', 'warning');
            this.stopStatusPolling();
            this.state.isRunning = false;
            this.updateButtons();
            this.setStatus('Cancelled');
        } catch (error) {
            console.error('Error cancelling translation:', error);
        }
    },

    // ---- Status polling ----

    startStatusPolling() {
        this.statusInterval = setInterval(async () => {
            try {
                const status = await pywebview.api.get_translation_status();

                // Update progress from backend
                if (status.progress !== undefined) {
                    this.setProgress(status.progress);
                }

                // Update current file display
                if (status.current_file) {
                    const count = status.files_total
                        ? ` (${status.files_current}/${status.files_total})`
                        : '';
                    this.setStatus(`Translating: ${status.current_file}${count}`);
                }

                // Fetch logs
                this.fetchLogs();

                if (status.status === 'completed') {
                    this.stopStatusPolling();
                    this.state.isRunning = false;
                    this.updateButtons();
                    this.setProgress(100);
                    this.setStatus('Completed');
                    ConsoleManager.log('Translation completed successfully', 'success');
                    ErrorHandler.showSuccess('Translation Complete', 'All files have been translated.');
                } else if (status.status === 'error') {
                    this.stopStatusPolling();
                    this.state.isRunning = false;
                    this.updateButtons();
                    this.setStatus(`Error: ${status.error || 'Unknown'}`);
                    ConsoleManager.log(`Translation error: ${status.error}`, 'error');
                } else if (status.status === 'cancelled') {
                    this.stopStatusPolling();
                    this.state.isRunning = false;
                    this.updateButtons();
                    this.setStatus('Cancelled');
                }
            } catch (error) {
                console.error('Status poll error:', error);
            }
        }, 1000);
    },

    stopStatusPolling() {
        if (this.statusInterval) {
            clearInterval(this.statusInterval);
            this.statusInterval = null;
        }
    },

    async fetchLogs() {
        try {
            const logs = await pywebview.api.get_translation_logs();
            if (logs && logs.length > 0) {
                logs.forEach(line => {
                    const cleanLine = line.replace(/\n$/, '');
                    if (cleanLine) {
                        ConsoleManager.appendRaw(cleanLine);
                    }
                });
            }
        } catch (error) {
            console.error('Error fetching logs:', error);
        }
    },

    setProgress(percent) {
        this.state.progress = percent;
        const fill = document.getElementById('translatorProgressFill');
        if (fill) {
            fill.style.width = `${percent}%`;
        }
    },

    setStatus(text) {
        const label = document.getElementById('translatorStatusLabel');
        if (label) {
            label.textContent = text;
        }
    }
};

// ============================================================
// Translate Integration Manager
// ============================================================
const TranslateIntegrationManager = {
    // State
    state: {
        enabled: false,
        provider: 'deepseek',
        target: 'english',
        sourceLanguage: 'japanese',
        isTranslating: false,
        outputFiles: [],  // SRT files generated by transcription
        // Captured at process start time
        capturedSettings: null
    },

    init() {
        // v1.9.3: the Transcription Mode enable checkbox used to be bound here, to
        // 'translateAfterTranscription', with 'translateQuickSettings' as its panel.
        // Neither id exists in index.html, so this never bound anything. Translation is
        // available from the Ensemble tab only; giving the Transcription tab its own
        // controls is a GUI design job parked for the 1.10.x release (owner, 2026-09-16).

        // Bind checkbox handlers for Ensemble Mode
        const ensembleCheckbox = document.getElementById('ensembleTranslateAfter');
        const ensembleSettings = document.getElementById('ensembleTranslateSettings');

        if (ensembleCheckbox && ensembleSettings) {
            ensembleCheckbox.addEventListener('change', () => {
                ensembleSettings.style.display = ensembleCheckbox.checked ? 'flex' : 'none';
            });
        }

        // v1.9.3: the Transcription Mode provider/target selects used to be bound here, to
        // 'quickTranslateProvider' and 'quickTranslateTarget'. Neither id exists in
        // index.html, so both bindings were silent no-ops and the state they wrote was
        // never set. Removed rather than left to look wired. See isEnabled() below.

        // Bind provider/target select for Ensemble Mode
        const ensembleProvider = document.getElementById('ensembleTranslateProvider');

        if (ensembleProvider) {
            ensembleProvider.addEventListener('change', () => {
                // Sync with transcription mode if needed
            });
        }
        // ('ensembleTranslateTarget' was bound here with an empty handler; no such id exists
        //  and the Ensemble target is read from TranslationSettingsModal, so it is gone.)

        console.log('TranslateIntegrationManager initialized');
    },

    /**
     * Capture translation settings at process start time.
     * Should be called when transcription/ensemble process starts.
     */
    captureSettingsOnStart() {
        const enabled = this.isEnabled();
        if (enabled) {
            this.state.capturedSettings = {
                enabled: true,
                ...this.getSettings(),
                sourceLanguage: document.getElementById('source-language')?.value || 'japanese'
            };
            console.log('Translation settings captured:', this.state.capturedSettings);
        } else {
            this.state.capturedSettings = null;
        }
    },

    /**
     * Check if translation was enabled when process started
     */
    wasEnabledOnStart() {
        return this.state.capturedSettings?.enabled || false;
    },

    /**
     * Check if translation is enabled for the current mode
     */
    isEnabled() {
        const activeTab = document.querySelector('.tab-button.active');
        if (!activeTab) return false;

        const tabId = activeTab.dataset.tab;

        if (tabId === 'tab1' || tabId === 'tab2') {
            // Translation is not offered on the Transcription tab or Advanced Options.
            // This used to read a 'translateAfterTranscription' checkbox that does not
            // exist in index.html, so it already always evaluated false -- this states it
            // instead of arriving at it by accident. Giving these tabs real translation
            // controls is parked for the 1.10.x release (owner, 2026-09-16).
            return false;
        } else if (tabId === 'tab3') {
            // Ensemble Mode
            const checkbox = document.getElementById('ensembleTranslateAfter');
            return checkbox && checkbox.checked;
        }
        return false;
    },

    /**
     * Get translation settings for the current mode
     */
    getSettings() {
        const activeTab = document.querySelector('.tab-button.active');
        const tabId = activeTab ? activeTab.dataset.tab : 'tab1';

        if (tabId === 'tab3') {
            // Ensemble Mode settings - use TranslationSettingsModal
            const fullSettings = TranslationSettingsModal.getFullSettings();
            return {
                provider: fullSettings.provider,
                model: fullSettings.model,
                modelOverride: fullSettings.modelOverride,  // Custom model path/name override
                target: fullSettings.targetLang,
                tone: fullSettings.tone,
                apiKey: fullSettings.apiKey,
                movieTitle: fullSettings.movieTitle,
                actress: fullSettings.actress,
                plot: fullSettings.plot,
                sceneThreshold: fullSettings.sceneThreshold,
                maxBatchSize: fullSettings.maxBatchSize,
                temperature: fullSettings.temperature,
                topP: fullSettings.topP,
                customEndpoint: fullSettings.customEndpoint
            };
        } else {
            // Not reachable: isEnabled() returns false on tab1/tab2, so nothing asks for
            // these settings. Kept as a defensive default rather than reading
            // 'quickTranslateProvider'/'quickTranslateTarget', two ids that do not exist --
            // reading them returned these same values while looking as though the user's
            // choice had been honoured. Parked for 1.10.x with the controls themselves.
            return { provider: 'ollama', target: 'english' };
        }
    },

    /**
     * Called when transcription completes successfully
     * @param {Array<string>} outputFiles - List of generated SRT file paths
     */
    async onTranscriptionComplete(outputFiles) {
        // Use captured settings from when process started
        const settings = this.state.capturedSettings;

        if (!settings || !settings.enabled || !outputFiles || outputFiles.length === 0) {
            this.state.capturedSettings = null;
            return;
        }

        ConsoleManager.log('Starting post-transcription translation...', 'info');
        ConsoleManager.log(`Provider: ${settings.provider}, Target: ${settings.target}`, 'info');

        this.state.isTranslating = true;
        this.state.outputFiles = outputFiles;

        try {
            // Start translation via API - use correct key names matching api.py
            const result = await pywebview.api.start_translation({
                inputs: outputFiles,              // API expects 'inputs' not 'input_files'
                provider: settings.provider,
                target: settings.target,          // API expects 'target' not 'target_language'
                model: settings.model || '',
                api_key: settings.apiKey || '',
                tone: settings.tone || 'standard',
                movie_title: settings.movieTitle || '',
                actress: settings.actress || '',
                movie_plot: settings.plot || '',
                endpoint: settings.customEndpoint || ''
            });

            if (result.success) {
                ConsoleManager.log('Translation started', 'success');
                // Start polling for translation status
                this.startStatusPolling();
            } else {
                ConsoleManager.log(`Translation failed to start: ${result.error}`, 'error');
                this.state.isTranslating = false;
            }
        } catch (error) {
            ConsoleManager.log(`Translation error: ${error.message}`, 'error');
            this.state.isTranslating = false;
        }

        // Clear captured settings
        this.state.capturedSettings = null;
    },

    /**
     * Poll translation status
     */
    startStatusPolling() {
        this.statusInterval = setInterval(async () => {
            try {
                const status = await pywebview.api.get_translation_status();

                // Fetch and display translation logs
                this.fetchLogs();

                if (status.status === 'completed') {
                    this.stopStatusPolling();
                    ConsoleManager.log('Translation completed successfully', 'success');
                    ErrorHandler.showSuccess('Translation Complete', 'Subtitles have been translated.');
                    this.state.isTranslating = false;
                } else if (status.status === 'error') {
                    this.stopStatusPolling();
                    ConsoleManager.log(`Translation error: ${status.error || 'Unknown error'}`, 'error');
                    this.state.isTranslating = false;
                } else if (status.status === 'cancelled') {
                    this.stopStatusPolling();
                    ConsoleManager.log('Translation cancelled', 'warning');
                    this.state.isTranslating = false;
                }
                // Continue polling if still running
            } catch (error) {
                console.error('Translation status poll error:', error);
            }
        }, 1000);
    },

    /**
     * Stop polling for translation status
     */
    stopStatusPolling() {
        if (this.statusInterval) {
            clearInterval(this.statusInterval);
            this.statusInterval = null;
        }
    },

    /**
     * Fetch translation logs
     */
    async fetchLogs() {
        try {
            const logs = await pywebview.api.get_translation_logs();
            if (logs && logs.length > 0) {
                logs.forEach(line => {
                    ConsoleManager.appendRaw(line);
                });
            }
        } catch (error) {
            console.error('Error fetching translation logs:', error);
        }
    }
};

// ============================================================
// Translation Settings Modal Manager
// ============================================================
const TranslationSettingsModal = {
    // Shares TranslatorManager's table so the two cannot drift apart.
    providerModels: TranslatorManager.providerModels,

    // Settings state
    settings: {
        apiKey: '',
        targetLang: 'english',
        tone: 'standard',
        movieTitle: '',
        actress: '',
        plot: '',
        sceneThreshold: 60,
        maxBatchSize: 30,
        temperature: 0.5,
        topP: 0.9,
        customEndpoint: '',
        ollamaUrl: ''
    },

    init() {
        // Modal open/close handlers
        document.getElementById('ensembleTranslateSettingsBtn')?.addEventListener('click', () => this.open());
        document.getElementById('translationSettingsClose')?.addEventListener('click', () => this.close());
        document.getElementById('translationSettingsCancel')?.addEventListener('click', () => this.close());
        document.getElementById('translationSettingsSave')?.addEventListener('click', () => this.save());

        // Close on overlay click
        document.getElementById('translationSettingsModal')?.addEventListener('click', (e) => {
            if (e.target.id === 'translationSettingsModal') this.close();
        });

        // Close on Escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && this.isOpen()) this.close();
        });

        // Test connection button
        document.getElementById('translationTestConnection')?.addEventListener('click', () => this.testConnection());

        // Tone change reflects the tone's default temperature in the modal's
        // Temperature field. That field is always forwarded to the backend,
        // so without this the tone-aware defaults in translate/service.py
        // (_build_provider_options) never applied — the stale field value
        // silently won. User edits after the tone switch still stick.
        // Keep this map in sync with _build_provider_options.
        const toneTemperatureDefaults = { standard: 0.5, contextual: 0.8, pornify: 1.2 };
        document.getElementById('translationTone')?.addEventListener('change', (e) => {
            const temp = toneTemperatureDefaults[e.target.value];
            const tempInput = document.getElementById('translationTemperature');
            if (temp !== undefined && tempInput) {
                tempInput.value = temp;
            }
        });

        // Provider change handler for inline dropdown — route through ProviderUIManager
        document.getElementById('ensembleTranslateProvider')?.addEventListener('change', (e) => {
            ProviderUIManager.onProviderChange(e.target.value, 'ensemble');
            this.updateModelOptions(e.target.value);
            // Show/hide Ollama URL field in settings modal
            document.querySelectorAll('.ollama-settings-row').forEach(el => {
                el.style.display = (e.target.value === 'ollama') ? 'block' : 'none';
            });
            this.updateTemperatureHint(e.target.value);
        });

        // No default provider initialization — dropdown starts blank

        // Load saved settings
        this.loadSettings();

        console.log('TranslationSettingsModal initialized');
    },

    isOpen() {
        const modal = document.getElementById('translationSettingsModal');
        return modal && modal.classList.contains('active');
    },

    open() {
        const modal = document.getElementById('translationSettingsModal');
        if (modal) {
            // Populate form with current settings
            this.populateForm();

            // Show multi-file warning if applicable
            this.updateMultiFileWarning();

            modal.classList.add('active');
        }
    },

    close() {
        const modal = document.getElementById('translationSettingsModal');
        if (modal) {
            modal.classList.remove('active');
        }
    },

    async save() {
        // Save settings from form
        this.settings.apiKey = document.getElementById('translationApiKey')?.value || '';
        this.settings.targetLang = document.getElementById('translationTargetLang')?.value || 'english';
        this.settings.tone = document.getElementById('translationTone')?.value || 'standard';
        this.settings.movieTitle = document.getElementById('translationMovieTitle')?.value || '';
        this.settings.actress = document.getElementById('translationActress')?.value || '';
        this.settings.plot = document.getElementById('translationPlot')?.value || '';
        this.settings.sceneThreshold = parseInt(document.getElementById('translationSceneThreshold')?.value) || 60;
        this.settings.maxBatchSize = parseInt(document.getElementById('translationMaxBatchSize')?.value) || 30;
        this.settings.temperature = parseFloat(document.getElementById('translationTemperature')?.value) || 0.5;
        this.settings.topP = parseFloat(document.getElementById('translationTopP')?.value) || 0.9;
        this.settings.customEndpoint = document.getElementById('translationCustomEndpoint')?.value || '';
        this.settings.ollamaUrl = document.getElementById('translationOllamaUrl')?.value || '';

        // Persist to localStorage (fast cache / fallback)
        try {
            localStorage.setItem('whisperjav_translation_settings', JSON.stringify(this.settings));
        } catch (e) {
            console.warn('Could not save translation settings to localStorage:', e);
        }

        // Persist to backend file (authoritative, survives app restarts)
        try {
            if (window.pywebview?.api) {
                const result = await pywebview.api.save_translation_settings(this.settings);
                if (!result.success) {
                    console.warn('Backend settings save failed:', result.error);
                }
            }
        } catch (e) {
            console.warn('Could not save translation settings to backend:', e);
        }

        this.close();
        ConsoleManager.log('Translation settings saved', 'success');
    },

    loadSettings() {
        // Sync load from localStorage (fast, available before pywebview.api)
        try {
            const saved = localStorage.getItem('whisperjav_translation_settings');
            if (saved) {
                const parsed = JSON.parse(saved);
                this.settings = { ...this.settings, ...parsed };
                if (this.settings.provider) this.settings.provider = migrateRemovedProvider(this.settings.provider);
            }
        } catch (e) {
            console.warn('Could not load translation settings from localStorage:', e);
        }
    },

    async loadSettingsFromBackend() {
        // Load from backend file (authoritative, called when pywebview.api is ready)
        try {
            const result = await pywebview.api.get_translation_settings();
            if (result.success && result.settings) {
                this.settings = { ...this.settings, ...result.settings };
                console.log('Translation settings loaded from backend file');
            }
        } catch (e) {
            console.warn('Could not load translation settings from backend:', e);
        }
    },

    // #444: for the custom provider the temperature is left to the server, so the
    // Temperature field is labelled as not sent.
    updateTemperatureHint(provider) {
        const hint = document.getElementById('translationTemperatureHint');
        if (hint) hint.style.display = (provider === 'custom') ? 'block' : 'none';
    },

    populateForm() {
        this.updateTemperatureHint(document.getElementById('ensembleTranslateProvider')?.value || '');
        document.getElementById('translationApiKey').value = this.settings.apiKey;
        document.getElementById('translationTargetLang').value = this.settings.targetLang;
        document.getElementById('translationTone').value = this.settings.tone;
        document.getElementById('translationMovieTitle').value = this.settings.movieTitle;
        document.getElementById('translationActress').value = this.settings.actress;
        document.getElementById('translationPlot').value = this.settings.plot;
        document.getElementById('translationSceneThreshold').value = this.settings.sceneThreshold;
        document.getElementById('translationMaxBatchSize').value = this.settings.maxBatchSize;
        document.getElementById('translationTemperature').value = this.settings.temperature;
        document.getElementById('translationTopP').value = this.settings.topP;
        document.getElementById('translationCustomEndpoint').value = this.settings.customEndpoint;
        const ollamaUrlEl = document.getElementById('translationOllamaUrl');
        if (ollamaUrlEl) ollamaUrlEl.value = this.settings.ollamaUrl || '';
    },

    updateMultiFileWarning() {
        const warning = document.getElementById('multiFileWarning');
        if (warning) {
            // Show warning if more than 1 file is selected
            const fileCount = AppState.selectedFiles?.length || 0;
            warning.style.display = fileCount > 1 ? 'flex' : 'none';
        }
    },

    updateModelOptions(provider) {
        // Ollama models are handled by ProviderUIManager with optgroups
        if (provider === 'ollama') {
            ProviderUIManager.updateModelDropdown('ollama', 'ensemble');
            return;
        }

        const modelSelect = document.getElementById('ensembleTranslateModel');
        if (!modelSelect) return;

        modelSelect.innerHTML = TranslatorManager.modelOptionsHtml(provider);
    },

    async testConnection() {
        const btn = document.getElementById('translationTestConnection');
        const statusEl = document.getElementById('translationApiStatus');
        const provider = document.getElementById('ensembleTranslateProvider')?.value || 'ollama';
        const apiKey = document.getElementById('translationApiKey')?.value || '';

        // Ollama/custom providers don't need API key testing
        if (provider === 'ollama' || provider === 'custom') {
            if (statusEl) {
                if (provider === 'ollama') statusEl.textContent = 'Ollama (No API Key)';
                else statusEl.textContent = 'Custom (No API)';
                statusEl.className = 'api-status connected';
            }
            if (provider === 'custom') {
                // #420: it said "no API key required", but a custom endpoint may need one.
                ConsoleManager.log('Custom endpoint selected - not tested here; the API key is sent if you entered one', 'info');
                return;
            }
            ConsoleManager.log('Ollama provider selected - no API key required', 'info');
            return;
        }

        if (btn) btn.disabled = true;
        if (statusEl) {
            statusEl.textContent = 'Testing...';
            statusEl.className = 'api-status testing';
        }

        try {
            const result = await pywebview.api.test_provider_connection(provider, apiKey);
            if (statusEl) {
                if (result.success) {
                    statusEl.textContent = 'Connected';
                    statusEl.className = 'api-status connected';
                    ConsoleManager.log(`API connection successful: ${provider}`, 'success');
                    const listedBy = result.provider_name || provider;
                    const added = TranslatorManager.addListedModels(
                        document.getElementById('ensembleTranslateModel'), provider, result.models, listedBy);
                    if (added) ConsoleManager.log(`Model menu: ${added} more model(s) listed by ${listedBy} for this key`, 'info');
                } else {
                    statusEl.textContent = 'Failed';
                    statusEl.className = 'api-status error';
                    ConsoleManager.log(`API connection failed: ${result.error || 'Unknown error'}`, 'error');
                }
            }
        } catch (error) {
            if (statusEl) {
                statusEl.textContent = 'Error';
                statusEl.className = 'api-status error';
            }
            ConsoleManager.log(`API connection error: ${error.message}`, 'error');
        } finally {
            if (btn) btn.disabled = false;
        }
    },

    /**
     * Get all translation settings for processing
     */
    getFullSettings() {
        const provider = document.getElementById('ensembleTranslateProvider')?.value || '';
        const model = document.getElementById('ensembleTranslateModel')?.value || '';
        const modelOverride = document.getElementById('ensembleTranslateModelOverride')?.value?.trim() || '';

        return {
            provider: provider,
            model: model,
            modelOverride: modelOverride,  // Custom model path/name override
            apiKey: this.settings.apiKey,
            targetLang: this.settings.targetLang,
            tone: this.settings.tone,
            movieTitle: this.settings.movieTitle,
            actress: this.settings.actress,
            plot: this.settings.plot,
            sceneThreshold: this.settings.sceneThreshold,
            maxBatchSize: this.settings.maxBatchSize,
            temperature: this.settings.temperature,
            topP: this.settings.topP,
            customEndpoint: this.settings.customEndpoint,
            ollamaUrl: this.settings.ollamaUrl
        };
    }
};

// ============================================================
// GUI Settings Persistence
// ============================================================
const SettingsPersistence = {
    // v1.9.0 (#96/#298): OPT-IN persistence for Tab 1 form fields.
    FIELDS: {
        'mode':             { key: 'mode',           prop: 'value' },
        'sensitivity':      { key: 'sensitivity',    prop: 'value' },
        'source-language':  { key: 'sourceLanguage', prop: 'value' },
        'language':         { key: 'subsLanguage',   prop: 'value' },
        'outputDir':        { key: 'outputDir',      prop: 'value' },
        'outputFormat':     { key: 'outputFormat',   prop: 'value' },
        'tempDir':          { key: 'tempDir',        prop: 'value' },
        'debugLogging':     { key: 'debugLogging',   prop: 'checked' },
        'saveMetadata':     { key: 'saveMetadata',   prop: 'checked' },   // 1.10.4 (owner W842 INPUT2)
        'keepTemp':         { key: 'keepTemp',       prop: 'checked' },
        'skipExisting':     { key: 'skipExisting',   prop: 'checked' },
        'offlineMode':      { key: 'offlineMode',    prop: 'checked' },
        'failOnEmpty':      { key: 'failOnEmpty',    prop: 'checked' },
        'failOnSuspect':    { key: 'failOnSuspect',  prop: 'checked' },
        'subsSanitizationGate': { key: 'subsSanitizationGate', prop: 'value' },
        'asrTelemetry':     { key: 'asrTelemetry',   prop: 'checked' },
        'modelRefreshAudioMinutes': { key: 'modelRefreshAudioMinutes', prop: 'value' },
        // v1.9.3 (D1/#381): the Ensemble tab's two-pass selectors. The backend has
        // accepted and returned these keys since 1.9.2 (_GUI_SETTINGS_MAP in api.py);
        // only the page side was missing, so a restart lost the whole two-pass setup.
        'pass1-pipeline':   { key: 'pass1Pipeline',       prop: 'value' },
        'pass1-sensitivity':{ key: 'pass1Sensitivity',    prop: 'value' },
        'pass1-scene':      { key: 'pass1SceneDetector',  prop: 'value' },
        'pass1-enhancer':   { key: 'pass1SpeechEnhancer', prop: 'value' },
        // 1.10.2 (step 7 review): the "For VAD only" tick box of the Speech Enhancer menu (owner W596 3).
        'pass1-enhance-for-vad': { key: 'pass1EnhanceForVad', prop: 'checked' },
        'pass1-segmenter':  { key: 'pass1SpeechSegmenter',prop: 'value' },
        'pass1-model':      { key: 'pass1Model',          prop: 'value' },
        'pass2-enabled':    { key: 'pass2Enabled',        prop: 'checked' },
        'pass2-pipeline':   { key: 'pass2Pipeline',       prop: 'value' },
        'pass2-sensitivity':{ key: 'pass2Sensitivity',    prop: 'value' },
        'pass2-scene':      { key: 'pass2SceneDetector',  prop: 'value' },
        'pass2-enhancer':   { key: 'pass2SpeechEnhancer', prop: 'value' },
        'pass2-enhance-for-vad': { key: 'pass2EnhanceForVad', prop: 'checked' },
        'pass2-segmenter':  { key: 'pass2SpeechSegmenter',prop: 'value' },
        'pass2-model':      { key: 'pass2Model',          prop: 'value' },
        'merge-strategy':   { key: 'mergeStrategy',       prop: 'value' },
        // 1.10.1 (owner W501): "Finish each file" is remembered like the merge strategy beside it.
        'ensemble-serial':  { key: 'ensembleSerial',      prop: 'checked' },
    },
    _saveTimer: null,
    enabled: false,
    init() {
        const toggle = document.getElementById('rememberSettings');
        if (!toggle) return;
        toggle.addEventListener('change', () => {
            this.enabled = toggle.checked;
            this._doSave();
        });
        for (const id of Object.keys(this.FIELDS)) {
            const el = document.getElementById(id);
            if (el) el.addEventListener('change', () => this.scheduleSave());
        }
    },
    collectAll() {
        const out = { rememberSettings: this.enabled };
        if (!this.enabled) return out;
        for (const [id, spec] of Object.entries(this.FIELDS)) {
            const el = document.getElementById(id);
            if (el) out[spec.key] = el[spec.prop];
        }
        // While a pass is marked with a speech enhancer the menu no longer offers, its saved
        // value stays as it was; it changes only when the user chooses an entry.
        if (typeof EnsembleManager !== 'undefined') {
            for (const pass of ['pass1', 'pass2']) {
                const saved = EnsembleManager.removedEnhancer[pass];
                if (saved) out[this.FIELDS[`${pass}-enhancer`].key] = saved;
            }
        }
        // The two preset names are not form controls -- they live in EnsembleManager's
        // state, set when a preset is loaded and cleared when a field is edited by hand.
        const ens = (typeof EnsembleManager !== 'undefined') ? EnsembleManager.state : null;
        if (ens) {
            out.pass1Preset = ens.pass1?.presetName || '';
            out.pass2Preset = ens.pass2?.presetName || '';
        }
        return out;
    },
    applyToForm(settings) {
        for (const [id, spec] of Object.entries(this.FIELDS)) {
            if (!(spec.key in settings)) continue;
            const el = document.getElementById(id);
            if (!el) continue;
            const wanted = settings[spec.key];
            const before = el.value;
            el[spec.prop] = wanted;
            // v1.9.3: a saved value the control no longer offers must not be dispatched.
            // Assigning it to a <select> sets value to '' -- the change handler would then
            // write '' into EnsembleManager's state (and the run would send an empty
            // model), and the same event reaches scheduleSave, writing '' back to disk so
            // the degradation becomes permanent. This happens for real: a model saved for
            // one pipeline is not offered after the pipeline is restored ahead of it.
            // Rejected either because the control does not offer the value, or because the
            // saved value is blank and blank is not a real option. The second case matters:
            // a settings file written before this guard existed can hold "", and comparing
            // el.value !== String("") is '' !== '' -- false -- so the guard would pass the
            // blank straight through, dispatch it, and put "" back into the run.
            const blankButNoBlankOption = spec.prop === 'value' && wanted === ''
                && el.tagName === 'SELECT'
                && !Array.from(el.options).some(o => o.value === '');
            if (spec.prop === 'value' && el.tagName === 'SELECT'
                    && (el.value !== String(wanted) || blankButNoBlankOption)) {
                // The assignment already blanked the control -- put back what was there.
                el.value = before;
                ConsoleManager.log(
                    `A setting saved earlier, "${wanted}", is no longer one of the ` +
                    `choices, so "${el.value || 'nothing'}" has been kept instead.`,
                    'warn');
                // 1.10.2 (owner W603): a speech enhancer the menu no longer offers marks the
                // pass, so Start asks the user to choose another one.
                const pass = { 'pass1-enhancer': 'pass1', 'pass2-enhancer': 'pass2' }[id];
                if (pass && typeof EnsembleManager !== 'undefined'
                        && EnsembleManager.isRemovedEnhancer(wanted)) {
                    EnsembleManager.markRemovedEnhancer(pass, wanted);
                }
                continue;
            }
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }
    },
    async loadFromBackend() {
        try {
            const res = await pywebview.api.get_gui_settings();
            if (!res || !res.success) return;
            const settings = res.settings || {};
            const toggle = document.getElementById('rememberSettings');
            this.enabled = !!settings.rememberSettings;
            if (toggle) toggle.checked = this.enabled;
            if (this.enabled) {
                this.applyToForm(settings);
                // #454: the box must agree with the restored Output field; save the result
                DirectoryControls.syncOutputDir();
                this.scheduleSave();
                // after the selectors are back, restore each pass's preset label
                await this.restorePresets(settings);
            }
        } catch (e) {
            console.warn('Failed to load GUI settings:', e);
        }
    },
    scheduleSave() {
        if (!this.enabled) return;
        clearTimeout(this._saveTimer);
        this._saveTimer = setTimeout(() => this._doSave(), 500);
    },
    async _doSave() {
        try {
            await pywebview.api.save_gui_settings(this.collectAll());
        } catch (e) {
            console.warn('Failed to save GUI settings:', e);
        }
    },
    // v1.9.3 (D1): deliberately does NOT restore the two preset names, though collectAll
    // still saves them for the work below.
    //
    // An earlier version of this set EnsembleManager.state.pass1/2.presetName from the
    // saved settings. That is wrong on its own: updateBadges() (EnsembleManager, ~line
    // 2256) derives the green badge, the "Edit Parameters" button and the modal's
    // [Custom] title from presetName alone, while the parameters a preset names live in
    // passState.params -- which this cannot restore. The result was a GUI reporting that
    // preset X was in force when params was null and a run would have used defaults.
    // It also resurrected a cleared preset: Reset to Defaults nulls presetName but does
    // not rewrite the saved settings, so the old name came back at the next restart.
    //
    // Restoring the label honestly means restoring the values it names -- loading the
    // preset through the presets API and applying it to passState.params. That is the
    // Customize-modal half of D1 and is not done here. Until then no label is restored,
    // so the badge tells the truth: after a restart the pass is on defaults.
    async restorePresets(_settings) {
        return;
    },
};

// ============================================================
// Initialization
// ============================================================
document.addEventListener('DOMContentLoaded', async () => {
    console.log('WhisperJAV Web GUI - Phase 5 (Production Ready)');

    // 1.10.0 (item 6): the language button and the watcher that translates what is
    // added to the window; the saved language is applied on pywebviewready.
    I18n.init();

    // Initialize state
    await AppState.init();

    // Initialize components
    TabManager.init();
    ModeManager.init();
    FileListManager.init();
    FormManager.init();
    ConsoleManager.init();
    ProgressManager.init();
    DirectoryControls.init();
    RunControls.init();
    KeyboardShortcuts.init();
    ThemeManager.init();
    EnsembleManager.init();
    UpdateManager.init();
    UpdateCheckManager.init();
    TranslatorManager.init();
    TranslateIntegrationManager.init();
    TranslationSettingsModal.init();
    SettingsPersistence.init();

    // Initial validation
    FormManager.validateForm();

    // Event delegation for onboarding buttons
    document.addEventListener('click', (e) => {
        // "Check Again" buttons in Ollama onboarding panels
        if (e.target.classList.contains('ollama-check-btn')) {
            OllamaStateManager.checkStatus().then(() => OllamaStateManager.updateAllPanels());
        }
        // "Copy" buttons in Ollama onboarding panels
        if (e.target.classList.contains('btn-copy')) {
            const code = e.target.closest('.ollama-copy-command')?.querySelector('code');
            if (code) OllamaStateManager.copyCommand(code.textContent);
        }
    });

    ConsoleManager.log('WhisperJAV GUI initialized', 'success');
    ConsoleManager.log('Ready to process video files', 'info');
    ConsoleManager.log('Press F1 for keyboard shortcuts', 'info');
});

// PyWebView ready event — populate dynamic options and load Tab 4 settings.
window.addEventListener('pywebviewready', async () => {
    console.log('PyWebView API ready!');
    // 1.10.0 (item 6): the language first, so the window changes once, early.
    await I18n.loadSaved();
    ConsoleManager.log('PyWebView bridge connected', 'success');

    await AppState.loadDefaultOutputDir();
    await EnsembleManager.updateSegmenterAvailability();
    await EnsembleManager.updateEnhancerAvailability();

    // Reload BYOP preferences now that API is available
    // (DOMContentLoaded init may have run before pywebview was ready)
    // 1.10.0 (item 5): written into EnsembleManager's state, which collectConfig sends. Before,
    // this wrote to AppState.state.pass2, which no run reads.
    try {
        const byopPrefs = await pywebview.api.get_byop_preferences();
        if (byopPrefs) {
            if (byopPrefs.xxl_exe_path) {
                EnsembleManager.state.xxl.exePath = byopPrefs.xxl_exe_path;
                const pathInput = document.getElementById('xxl-exe-path');
                if (pathInput) pathInput.value = byopPrefs.xxl_exe_path;
            }
            if (byopPrefs.xxl_extra_args) {
                EnsembleManager.state.xxl.extraArgs = byopPrefs.xxl_extra_args;
                const argsInput = document.getElementById('xxl-extra-args');
                if (argsInput) argsInput.value = byopPrefs.xxl_extra_args;
            }
        }
    } catch (e) {
        console.warn('Failed to load BYOP preferences:', e);
    }

    // Tab 4 translation settings (unaffected by persistence removal)
    await TranslationSettingsModal.loadSettingsFromBackend();

    await SettingsPersistence.loadFromBackend();

    // Restore the translation choices of both tabs (#435). They come from the
    // translate settings file; browser storage is cleared at every launch
    // (private_mode, main.py), so it is only a fallback for the provider.
    let tabState = {};
    try {
        const r = await pywebview.api.get_translation_tab_state();
        if (r && r.success) tabState = r.state || {};
    } catch (e) {
        console.warn('Could not load translation tab state:', e);
    }
    const lsGet = (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } };

    const savedEnsemble = migrateRemovedProvider((tabState.ensemble || {}).provider || lsGet('whisperjav_ensemble_provider'));
    if (savedEnsemble) {
        const dd = document.getElementById('ensembleTranslateProvider');
        if (dd) {
            dd.value = savedEnsemble;
            await ProviderUIManager.onProviderChange(savedEnsemble, 'ensemble');
            TranslationSettingsModal.updateModelOptions(savedEnsemble);
            // Show/hide Ollama URL field in settings modal
            document.querySelectorAll('.ollama-settings-row').forEach(el => {
                el.style.display = (savedEnsemble === 'ollama') ? 'block' : 'none';
            });
        }
    }
    const savedSrt = migrateRemovedProvider((tabState.srt || {}).provider || lsGet('whisperjav_srt_provider'));
    if (savedSrt) {
        const dd = document.getElementById('translatorProvider');
        if (dd) {
            dd.value = savedSrt;
            await ProviderUIManager.onProviderChange(savedSrt, 'srt');
            TranslatorManager.updateApiKeyStatus(savedSrt);
        }
    }
    TranslationTabState.apply(tabState);
    TranslationTabState.bind();
    // A saved llama-cpp choice the backend found in the settings file (v1.10.0).
    reportSavedLocalProvider(false);
});

// #435: remember the translation choices of the Ensemble row and the AI SRT Translate
// tab between launches (saved through the backend; see api.save_translation_tab_state).
const TranslationTabState = {
    FIELDS: {
        ensemble: {
            provider: 'ensembleTranslateProvider', model: 'ensembleTranslateModel',
            modelOverride: 'ensembleTranslateModelOverride',
        },
        srt: {
            provider: 'translatorProvider', model: 'translatorModel', customModel: 'translatorCustomModel',
            sourceLang: 'translatorSourceLang', targetLang: 'translatorTargetLang', tone: 'translatorTone',
            customEndpoint: 'translatorCustomEndpoint', maxBatchSize: 'translatorMaxBatchSize',
            maxRetries: 'translatorMaxRetries', rateLimit: 'translatorRateLimit',
            sceneThreshold: 'translatorSceneThreshold',
        },
    },
    _timers: {},

    // Fill everything but the provider (already restored, with its model list).
    // A saved value a drop-down no longer offers is skipped, not forced in.
    apply(state) {
        for (const [tab, fields] of Object.entries(this.FIELDS)) {
            const saved = (state || {})[tab] || {};
            for (const [key, id] of Object.entries(fields)) {
                if (key === 'provider' || saved[key] === undefined) continue;
                const el = document.getElementById(id);
                if (!el) continue;
                if (el.tagName === 'SELECT' && !Array.from(el.options).some(o => o.value === saved[key])) continue;
                el.value = saved[key];
            }
        }
    },

    collect(tab) {
        const values = {};
        for (const [key, id] of Object.entries(this.FIELDS[tab])) {
            const el = document.getElementById(id);
            if (el && el.value !== undefined && el.value !== '') values[key] = String(el.value).trim();
        }
        return values;
    },

    save(tab) {
        clearTimeout(this._timers[tab]);
        this._timers[tab] = setTimeout(async () => {
            try {
                if (window.pywebview?.api?.save_translation_tab_state) {
                    await pywebview.api.save_translation_tab_state(tab, this.collect(tab));
                }
            } catch (e) {
                console.warn('Could not save translation tab state:', e);
            }
        }, 400);
    },

    bind() {
        for (const [tab, fields] of Object.entries(this.FIELDS)) {
            for (const id of Object.values(fields)) {
                document.getElementById(id)?.addEventListener('change', () => this.save(tab));
            }
        }
    },
};
