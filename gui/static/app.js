'use strict';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const STORAGE_KEY = 'tinyinfer_gui_v1';

const state = {
  tasks: [],
  taskMap: {},
  system: null,
  page: 'chat',
  asrTask: 'qwen3_asr',
  ttsTask: 'qwen3_tts',
  chat: { messages: [], streaming: false, controller: null },
  asr: { file: null, url: null, recorder: null },
  tts: { audioUrl: null, voices: [] },
  ocr: { file: null, url: null },
  video: { imageData: null },
  vla: { mainData: null, wristData: null, lastResult: null, downloadUrl: null },
};

let store = loadStore();

function loadStore() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : {};
  } catch (err) {
    return {};
  }
}

function persist() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(store));
  } catch (err) {
    /* ignore quota / privacy errors */
  }
}

function escapeHtml(value) {
  return String(value === null || value === undefined ? '' : value).replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[ch]));
}

function parseOptionalInt(value) {
  const text = String(value === null || value === undefined ? '' : value).trim();
  if (!text) return null;
  const num = Number(text);
  return Number.isFinite(num) ? Math.trunc(num) : null;
}

function parseOptionalFloat(value) {
  const text = String(value === null || value === undefined ? '' : value).trim();
  if (!text) return null;
  const num = Number(text);
  return Number.isFinite(num) ? num : null;
}

let toastTimer = null;
function toast(message, type = '') {
  const el = $('#toast');
  el.textContent = message;
  el.className = `toast ${type}`;
  el.classList.remove('hidden');
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add('hidden'), 3200);
}

async function apiJson(url, options = {}) {
  let res;
  try {
    res = await fetch(url, options);
  } catch (err) {
    throw new Error('无法连接 GUI 服务，请确认 python gui/app.py 仍在运行');
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data && data.detail) detail = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      else detail = JSON.stringify(data);
    } catch (err) {
      try {
        const text = await res.text();
        if (text) detail = text.slice(0, 500);
      } catch (err2) { /* ignore */ }
    }
    throw new Error(detail);
  }
  return res.json();
}

async function copyText(text) {
  if (!text) {
    toast('没有可复制的内容', 'err');
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    toast('已复制到剪贴板', 'ok');
  } catch (err) {
    const area = document.createElement('textarea');
    area.value = text;
    document.body.appendChild(area);
    area.select();
    try {
      document.execCommand('copy');
      toast('已复制到剪贴板', 'ok');
    } catch (err2) {
      toast('复制失败', 'err');
    }
    document.body.removeChild(area);
  }
}

/* ------------------------------------------------------------------ tasks & status */

const PAGE_TITLES = {
  chat: '文本对话',
  asr: '语音识别',
  tts: '语音合成',
  ocr: 'OCR 识别',
  image: '图像生成',
  video: '视频生成',
  vla: 'VLA 策略',
  models: '模型管理',
};

function statusPill(status) {
  if (status.kind === 'local') return '<span class="pill ok">本地已加载</span>';
  if (status.kind === 'remote') {
    if (status.remote_healthy === true) return '<span class="pill info">远程已连接</span>';
    if (status.remote_healthy === false) return '<span class="pill warn">远程不可达</span>';
    return '<span class="pill info">远程</span>';
  }
  if (status.error) return '<span class="pill err">加载失败</span>';
  return '<span class="pill">未加载</span>';
}

function modelDetail(status) {
  if (status.kind === 'local') {
    let text = status.model_name || '';
    if (status.load_seconds !== null && status.load_seconds !== undefined) {
      text += ` · 加载 ${status.load_seconds}s`;
    }
    if (status.voices && status.voices.length) text += ` · 音色 ${status.voices.length}`;
    return text;
  }
  if (status.kind === 'remote') {
    let text = status.base_url || '';
    if (status.remote_detail) text += ` · ${status.remote_detail}`;
    return text;
  }
  if (status.error) return `错误: ${status.error}`;
  return '';
}

async function refreshTasks() {
  const data = await apiJson('/api/tasks');
  state.tasks = data.tasks || [];
  state.taskMap = {};
  for (const task of state.tasks) state.taskMap[task.id] = task;
  renderModelBars();
  renderModelsTable();
  updateAsrOptions();
  updateTtsOptions();
  updateGpuInfo();
}

async function updateGpuInfo() {
  const box = $('#gpu-info');
  if (!box) return;
  try {
    const info = await apiJson('/api/system');
    state.system = info;
    if (!info.cuda || !info.devices || !info.devices.length) {
      box.textContent = '未检测到 CUDA 设备';
      return;
    }
    box.innerHTML = info.devices.map((dev) => {
      const shortName = dev.name.replace(/^NVIDIA\s+/i, '');
      return `<div class="gpu-line"><b>${escapeHtml(shortName)}</b><br>${dev.free_gb} / ${dev.total_gb} GB 空闲</div>`;
    }).join('');
  } catch (err) {
    box.textContent = '读取失败';
  }
}

/* ------------------------------------------------------------------ model bar & config */

function renderModelBars() {
  renderModelBar('chat-model', 'chat');
  renderModelBar('asr-model', state.asrTask);
  renderModelBar('tts-model', state.ttsTask);
  renderModelBar('ocr-model', 'ocr');
  renderModelBar('image-model', 'image');
  renderModelBar('video-model', 'video');
  renderModelBar('vla-model', 'pi05');
  updateSegmented('#asr-task-tabs', state.asrTask);
  updateSegmented('#tts-task-tabs', state.ttsTask);
}

function renderModelBar(containerId, taskId) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const task = state.taskMap[taskId];
  if (!task) {
    container.innerHTML = '';
    return;
  }
  const st = task.status;
  container.innerHTML = `
    <div class="model-bar" data-task="${escapeHtml(taskId)}">
      <div class="model-bar-main">
        <div class="model-info">
          <span class="model-title">${escapeHtml(task.name)}</span>
          ${statusPill(st)}
          <span class="muted small">${escapeHtml(modelDetail(st))}</span>
        </div>
        <div class="model-bar-actions">
          <button class="btn ghost small" data-act="config">配置 / 加载</button>
          <button class="btn danger small" data-act="unload" ${st.kind ? '' : 'disabled'}>卸载 / 断开</button>
        </div>
      </div>
      <div class="config-panel hidden"></div>
    </div>`;
  const bar = container.firstElementChild;
  const panel = $('.config-panel', bar);
  $('[data-act="config"]', bar).addEventListener('click', async () => {
    if (panel.classList.contains('hidden')) {
      if (!state.system) await updateGpuInfo();
      renderConfigPanel(panel, taskId);
      panel.classList.remove('hidden');
    } else {
      panel.classList.add('hidden');
    }
  });
  $('[data-act="unload"]', bar).addEventListener('click', () => unloadTask(taskId));
}

function deviceOptions(current) {
  const options = [];
  const devices = (state.system && state.system.devices) || [];
  for (const dev of devices) {
    const shortName = String(dev.name || '').replace(/^NVIDIA\s+/i, '');
    options.push([
      `cuda:${dev.index}`,
      `GPU ${dev.index}: ${shortName}（${dev.total_gb} GB，空闲 ${dev.free_gb} GB）`,
    ]);
  }
  options.push(['cpu', 'CPU']);
  if (current && !options.some(([val]) => val === current)) {
    options.unshift([current, `${current}（当前配置）`]);
  }
  return options;
}

function fieldHtml(taskId, field, saved) {
  const key = field.key;
  const value = Object.prototype.hasOwnProperty.call(saved, key) ? saved[key] : field.default;
  const id = `cfg-${taskId}-${key}`;
  const help = field.help ? `<span class="config-hint">${escapeHtml(field.help)}</span>` : '';
  if (key === 'device') {
    const current = value === null || value === undefined ? '' : String(value);
    const options = deviceOptions(current).map(([val, label]) => {
      const selected = val === current ? 'selected' : '';
      return `<option value="${escapeHtml(val)}" ${selected}>${escapeHtml(label)}</option>`;
    }).join('');
    return `<label>${escapeHtml(field.label)}<select id="${id}" data-key="${escapeHtml(key)}">${options}</select>${help}</label>`;
  }
  if (field.type === 'bool') {
    return `<label class="inline-check"><input type="checkbox" id="${id}" data-key="${escapeHtml(key)}" ${value ? 'checked' : ''}> ${escapeHtml(field.label)}</label>`;
  }
  if (field.type === 'select') {
    const options = (field.options || []).map(([val, label]) => {
      const selected = String(value === null || value === undefined ? '' : value) === String(val) ? 'selected' : '';
      return `<option value="${escapeHtml(val)}" ${selected}>${escapeHtml(label)}</option>`;
    }).join('');
    return `<label>${escapeHtml(field.label)}<select id="${id}" data-key="${escapeHtml(key)}">${options}</select>${help}</label>`;
  }
  const isNumber = field.type === 'int' || field.type === 'float';
  const inputType = isNumber ? 'number' : 'text';
  const step = field.type === 'float' ? ' step="any"' : '';
  const textValue = value === null || value === undefined ? '' : escapeHtml(value);
  const placeholder = field.optional ? '可选' : '';
  return `<label>${escapeHtml(field.label)}<input id="${id}" data-key="${escapeHtml(key)}" type="${inputType}"${step} value="${textValue}" placeholder="${placeholder}">${help}</label>`;
}

function gatherConfig(panel) {
  const cfg = {};
  $$('[data-key]', panel).forEach((el) => {
    const key = el.dataset.key;
    if (el.type === 'checkbox') {
      cfg[key] = el.checked;
    } else if (el.type === 'number') {
      cfg[key] = el.value === '' ? null : Number(el.value);
    } else {
      cfg[key] = el.value;
    }
  });
  return cfg;
}

function renderConfigPanel(panel, taskId) {
  const task = state.taskMap[taskId];
  if (!task) return;
  const st = task.status;
  const savedAll = (store.configs && store.configs[taskId]) || {};
  const saved = Object.assign({}, savedAll);
  const mode = saved._mode || (st.kind === 'remote' ? 'remote' : 'local');
  const remoteUrl = saved._base_url || st.base_url || task.remote_url;
  const primary = task.fields.filter((f) => !f.advanced);
  const advanced = task.fields.filter((f) => f.advanced);
  const localFields = primary.map((f) => fieldHtml(taskId, f, saved)).join('');
  const advFields = advanced.map((f) => fieldHtml(taskId, f, saved)).join('');
  panel.innerHTML = `
    <div class="config-mode">
      <strong>使用方式：</strong>
      <label><input type="radio" name="mode-${escapeHtml(taskId)}" value="local" ${mode === 'local' ? 'checked' : ''}> 本地加载</label>
      <label><input type="radio" name="mode-${escapeHtml(taskId)}" value="remote" ${mode === 'remote' ? 'checked' : ''}> 远程服务</label>
      <span class="config-hint">${escapeHtml(task.description || '')}</span>
    </div>
    <div data-role="local" class="${mode === 'local' ? '' : 'hidden'}">
      <div class="form-grid">${localFields}</div>
      ${advanced.length ? `<details class="advanced" ${saved._advOpen ? 'open' : ''}><summary>高级参数</summary><div class="form-grid">${advFields}</div></details>` : ''}
      <label class="inline-check"><input type="checkbox" data-role="unload-others" checked> 加载前卸载其他本地模型（推荐，节省显存）</label>
      <div class="config-actions">
        <button class="btn primary" data-act="load-local">加载模型</button>
        <span class="config-hint">在 GUI 进程内加载 checkpoint，会占用 GPU/CPU 显存。</span>
      </div>
    </div>
    <div data-role="remote" class="${mode === 'remote' ? '' : 'hidden'}">
      <div class="form-grid">
        <label>远程服务地址
          <input data-role="base-url" type="text" value="${escapeHtml(remoteUrl)}" placeholder="${escapeHtml(task.remote_url)}">
        </label>
      </div>
      <div class="config-actions">
        <button class="btn primary" data-act="load-remote">连接远程服务</button>
        <span class="config-hint">先启动对应 examples/run_*_server.py，再填写其地址（如 ${escapeHtml(task.remote_url)}）。</span>
      </div>
    </div>
    <div class="config-error hidden" data-role="error"></div>`;

  const localBox = $('[data-role="local"]', panel);
  const remoteBox = $('[data-role="remote"]', panel);
  $$('input[type="radio"]', panel).forEach((radio) => {
    radio.addEventListener('change', () => {
      const isLocal = radio.value === 'local';
      localBox.classList.toggle('hidden', !isLocal);
      remoteBox.classList.toggle('hidden', isLocal);
    });
  });
  const errorBox = $('[data-role="error"]', panel);
  const showError = (message) => {
    errorBox.textContent = message;
    errorBox.classList.remove('hidden');
  };
  const clearError = () => {
    errorBox.textContent = '';
    errorBox.classList.add('hidden');
  };

  $('[data-act="load-local"]', panel).addEventListener('click', async (evt) => {
    const btn = evt.currentTarget;
    clearError();
    const cfg = gatherConfig(panel);
    const details = $('details.advanced', panel);
    store.configs = store.configs || {};
    store.configs[taskId] = Object.assign({}, cfg, { _mode: 'local', _base_url: remoteUrl, _advOpen: details ? details.open : false });
    persist();
    btn.disabled = true;
    const oldLabel = btn.textContent;
    btn.textContent = '加载中...';
    try {
      await apiJson(`/api/tasks/${taskId}/load`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode: 'local',
          config: cfg,
          unload_others: $('[data-role="unload-others"]', panel).checked,
        }),
      });
      toast(`已加载: ${task.name}`, 'ok');
      await refreshTasks();
      if (['f5_tts', 'cosyvoice2', 'qwen3_tts'].includes(taskId)) await refreshVoices();
    } catch (err) {
      showError(err.message || String(err));
      btn.disabled = false;
      btn.textContent = oldLabel;
    }
  });

  $('[data-act="load-remote"]', panel).addEventListener('click', async (evt) => {
    const btn = evt.currentTarget;
    clearError();
    const baseUrl = $('[data-role="base-url"]', panel).value.trim();
    const cfg = gatherConfig(panel);
    store.configs = store.configs || {};
    store.configs[taskId] = Object.assign({}, cfg, { _mode: 'remote', _base_url: baseUrl });
    persist();
    btn.disabled = true;
    const oldLabel = btn.textContent;
    btn.textContent = '连接中...';
    try {
      const status = await apiJson(`/api/tasks/${taskId}/load`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ mode: 'remote', base_url: baseUrl }),
      });
      if (status.remote_healthy === false) {
        toast(`已配置远程地址，但连接失败: ${status.remote_detail || ''}`, 'err');
      } else {
        toast(`已连接远程服务: ${baseUrl}`, 'ok');
      }
      await refreshTasks();
      if (['f5_tts', 'cosyvoice2', 'qwen3_tts'].includes(taskId)) await refreshVoices();
    } catch (err) {
      showError(err.message || String(err));
      btn.disabled = false;
      btn.textContent = oldLabel;
    }
  });
}

async function unloadTask(taskId) {
  const task = state.taskMap[taskId];
  const name = (task && task.name) || taskId;
  try {
    await apiJson(`/api/tasks/${taskId}/unload`, { method: 'POST' });
    toast('已卸载 / 断开', 'ok');
    await refreshTasks();
    if (['f5_tts', 'cosyvoice2', 'qwen3_tts'].includes(taskId)) await refreshVoices();
  } catch (err) {
    toast(`卸载失败（${name}）: ${err.message || err}`, 'err');
  }
}

/* ------------------------------------------------------------------ navigation & tabs */

function switchPage(page) {
  state.page = page;
  $$('.nav-item').forEach((btn) => btn.classList.toggle('active', btn.dataset.page === page));
  $$('.page').forEach((sec) => sec.classList.toggle('active', sec.id === `page-${page}`));
  $('#page-title').textContent = PAGE_TITLES[page] || page;
  if (page === 'asr') updateAsrOptions();
  if (page === 'tts') {
    updateTtsOptions();
    refreshVoices();
  }
  if (page === 'models') renderModelsTable();
}

function initNav() {
  $$('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => switchPage(btn.dataset.page));
  });
}

function updateSegmented(containerSel, activeId) {
  const container = $(containerSel);
  if (!container) return;
  $$('button', container).forEach((btn) => btn.classList.toggle('active', btn.dataset.task === activeId));
}

function initTabs() {
  const asrTabs = [
    ['qwen3_asr', 'Qwen3-ASR'],
    ['whisper', 'Whisper'],
    ['paraformer', 'Paraformer'],
  ];
  const ttsTabs = [
    ['qwen3_tts', 'Qwen3-TTS'],
    ['f5_tts', 'F5-TTS'],
    ['cosyvoice2', 'CosyVoice2'],
  ];
  $('#asr-task-tabs').innerHTML = asrTabs.map(([id, label]) => `<button data-task="${id}">${label}</button>`).join('');
  $('#tts-task-tabs').innerHTML = ttsTabs.map(([id, label]) => `<button data-task="${id}">${label}</button>`).join('');
  $$('#asr-task-tabs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.asrTask = btn.dataset.task;
      renderModelBars();
      updateAsrOptions();
    });
  });
  $$('#tts-task-tabs button').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.ttsTask = btn.dataset.task;
      renderModelBars();
      updateTtsOptions();
      refreshVoices();
    });
  });
}

/* ------------------------------------------------------------------ chat */

function renderChatMessages() {
  const box = $('#chat-messages');
  if (!state.chat.messages.length) {
    box.innerHTML = '<div class="chat-empty">加载文本模型（本地或远程）后开始对话。</div>';
    return;
  }
  box.innerHTML = state.chat.messages.map((m) => {
    const roleClass = m.role === 'user' ? 'user' : 'assistant';
    const extra = m.error ? ' error' : '';
    const stats = m.stats ? `<div class="msg-stats">${escapeHtml(m.stats)}</div>` : '';
    return `<div class="msg ${roleClass}${extra}">
      <div class="msg-role">${m.role === 'user' ? '我' : '助手'}</div>
      <div class="msg-bubble">${escapeHtml(m.content)}</div>${stats}
    </div>`;
  }).join('');
  box.scrollTop = box.scrollHeight;
}

function setChatBusy(busy) {
  state.chat.streaming = busy;
  $('#chat-send').disabled = busy;
  $('#chat-stop').hidden = !busy;
  const pill = $('#global-pill');
  pill.textContent = busy ? '生成中' : '就绪';
  pill.className = busy ? 'pill info' : 'pill';
}

async function sendChat() {
  if (state.chat.streaming) return;
  const input = $('#chat-input');
  const text = input.value.trim();
  if (!text) return;

  const apiMessages = [];
  const systemPrompt = $('#chat-system').value.trim();
  if (systemPrompt) apiMessages.push({ role: 'system', content: systemPrompt });
  for (const m of state.chat.messages) {
    if (!m.error) apiMessages.push({ role: m.role, content: m.content });
  }
  apiMessages.push({ role: 'user', content: text });

  state.chat.messages.push({ role: 'user', content: text });
  input.value = '';
  renderChatMessages();

  const box = $('#chat-messages');
  const pending = document.createElement('div');
  pending.className = 'msg assistant';
  pending.innerHTML = '<div class="msg-role">助手</div><div class="msg-bubble"></div><div class="msg-stats">思考中...</div>';
  box.appendChild(pending);
  const bubble = $('.msg-bubble', pending);
  const statsEl = $('.msg-stats', pending);
  box.scrollTop = box.scrollHeight;

  const controller = new AbortController();
  state.chat.controller = controller;
  setChatBusy(true);
  const started = performance.now();
  let assistant = '';
  let doneInfo = null;
  let errorMsg = null;
  let aborted = false;

  try {
    const body = {
      messages: apiMessages,
      max_tokens: parseOptionalInt($('#chat-max-tokens').value) || 512,
      temperature: parseOptionalFloat($('#chat-temperature').value) ?? 0.7,
      top_p: parseOptionalFloat($('#chat-top-p').value) ?? 0.9,
      top_k: parseOptionalInt($('#chat-top-k').value) ?? -1,
      seed: parseOptionalInt($('#chat-seed').value),
      enable_thinking: $('#chat-thinking').checked,
    };
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const data = await res.json();
        detail = data.detail || JSON.stringify(data);
      } catch (err) {
        try {
          const raw = await res.text();
          if (raw) detail = raw.slice(0, 500);
        } catch (err2) { /* ignore */ }
      }
      throw new Error(detail);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf('\n\n')) >= 0) {
        const chunk = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        for (const line of chunk.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data) continue;
          let evt;
          try {
            evt = JSON.parse(data);
          } catch (err) {
            continue;
          }
          if (evt.error) errorMsg = evt.error;
          if (evt.delta) {
            assistant += evt.delta;
            bubble.textContent = assistant;
            box.scrollTop = box.scrollHeight;
          }
          if (evt.done) doneInfo = evt;
        }
      }
    }
  } catch (err) {
    if (err && err.name === 'AbortError') {
      aborted = true;
    } else if (err instanceof TypeError) {
      errorMsg = '无法连接 GUI 服务，请确认 python gui/app.py 仍在运行';
    } else {
      errorMsg = (err && err.message) || String(err);
    }
  } finally {
    const elapsed = (performance.now() - started) / 1000;
    state.chat.controller = null;
    setChatBusy(false);
    if (errorMsg && !assistant) {
      state.chat.messages.push({ role: 'assistant', content: `错误: ${errorMsg}`, error: true });
    } else if (errorMsg) {
      state.chat.messages.push({ role: 'assistant', content: assistant, stats: `生成中断: ${errorMsg}` });
    } else if (assistant || doneInfo) {
      const tokens = doneInfo && doneInfo.completion_tokens;
      let stats;
      if (tokens) {
        stats = `${tokens} tokens · ${elapsed.toFixed(2)} s · ${(tokens / elapsed).toFixed(1)} tok/s`;
      } else {
        stats = `${elapsed.toFixed(2)} s`;
      }
      if (doneInfo && doneInfo.finish_reason && doneInfo.finish_reason !== 'stop') {
        stats += ` · ${doneInfo.finish_reason}`;
      }
      if (aborted) stats += ' · 已停止';
      state.chat.messages.push({ role: 'assistant', content: assistant || '(空回复)', stats });
    } else {
      state.chat.messages.push({ role: 'assistant', content: assistant || '(已停止)', stats: aborted ? '已停止' : '' });
    }
    renderChatMessages();
  }
}

function bindChat() {
  $('#chat-send').addEventListener('click', sendChat);
  $('#chat-stop').addEventListener('click', () => {
    if (state.chat.controller) state.chat.controller.abort();
  });
  $('#chat-input').addEventListener('keydown', (evt) => {
    if (evt.key === 'Enter' && (evt.ctrlKey || evt.metaKey)) {
      evt.preventDefault();
      sendChat();
    }
  });
  $('#chat-clear').addEventListener('click', () => {
    if (state.chat.streaming && state.chat.controller) state.chat.controller.abort();
    state.chat.messages = [];
    renderChatMessages();
  });
}

/* ------------------------------------------------------------------ ASR */

function updateAsrOptions() {
  const task = state.taskMap[state.asrTask];
  const caps = (task && task.capabilities) || {};
  $('#asr-lang-wrap').classList.toggle('hidden', !caps.language);
  $('#asr-translate-wrap').classList.toggle('hidden', !caps.translate);
  $('#asr-context-wrap').classList.toggle('hidden', !caps.context);
  $('#asr-max-wrap').classList.toggle('hidden', !caps.max_new_tokens);
  if (caps.language) {
    const sel = $('#asr-language');
    const previous = sel.value;
    let options = '<option value="">自动检测</option>';
    for (const lang of (caps.languages || [])) {
      options += `<option value="${escapeHtml(lang)}">${escapeHtml(lang)}</option>`;
    }
    for (const code of (caps.language_codes || [])) {
      options += `<option value="${escapeHtml(code)}">${escapeHtml(code)}</option>`;
    }
    sel.innerHTML = options;
    if (Array.from(sel.options).some((opt) => opt.value === previous)) sel.value = previous;
  }
}

function setAsrFile(file) {
  if (!file) return;
  state.asr.file = file;
  if (state.asr.url) URL.revokeObjectURL(state.asr.url);
  state.asr.url = URL.createObjectURL(file);
  const audio = $('#asr-audio');
  audio.src = state.asr.url;
  audio.hidden = false;
  $('#asr-file-info').textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB`;
  audio.onloadedmetadata = () => {
    if (Number.isFinite(audio.duration)) {
      $('#asr-file-info').textContent = `${file.name} · ${audio.duration.toFixed(2)} s · ${(file.size / 1024).toFixed(1)} KB`;
    }
  };
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeString = (offset, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeString(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([view], { type: 'audio/wav' });
}

async function toggleRecording() {
  const button = $('#asr-record');
  if (state.asr.recorder) {
    const recorder = state.asr.recorder;
    state.asr.recorder = null;
    recorder.stop();
    button.textContent = '开始录音';
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast('当前浏览器不支持麦克风录音', 'err');
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    toast(`无法访问麦克风: ${err.message || err}`, 'err');
    return;
  }
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const audioCtx = new AudioCtx();
  const source = audioCtx.createMediaStreamSource(stream);
  const processor = audioCtx.createScriptProcessor(4096, 1, 1);
  const chunks = [];
  processor.onaudioprocess = (evt) => {
    chunks.push(new Float32Array(evt.inputBuffer.getChannelData(0)));
  };
  source.connect(processor);
  processor.connect(audioCtx.destination);
  state.asr.recorder = {
    stop: () => {
      processor.disconnect();
      source.disconnect();
      stream.getTracks().forEach((track) => track.stop());
      audioCtx.close();
      const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
      const merged = new Float32Array(total);
      let offset = 0;
      for (const chunk of chunks) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }
      const blob = encodeWav(merged, audioCtx.sampleRate);
      const file = new File([blob], 'recording.wav', { type: 'audio/wav' });
      setAsrFile(file);
    },
  };
  button.textContent = '停止录音';
}

async function runAsr() {
  const file = state.asr.file;
  if (!file) {
    toast('请先选择或录制 WAV 音频', 'err');
    return;
  }
  const button = $('#asr-run');
  const status = $('#asr-status');
  const form = new FormData();
  form.append('task', state.asrTask);
  form.append('file', file, file.name || 'audio.wav');
  const language = $('#asr-language').value;
  if (language) form.append('language', language);
  if ($('#asr-translate').checked) form.append('translate', 'true');
  const context = $('#asr-context').value.trim();
  if (context) form.append('context', context);
  const maxNew = $('#asr-max-new').value.trim();
  if (maxNew) form.append('max_new_tokens', maxNew);
  button.disabled = true;
  status.textContent = '识别中...';
  const started = performance.now();
  try {
    const data = await apiJson('/api/asr', { method: 'POST', body: form });
    const elapsed = ((performance.now() - started) / 1000).toFixed(2);
    $('#asr-result').textContent = data.text || '(空)';
    const chips = [];
    if (data.language) chips.push(`语言 <b>${escapeHtml(data.language)}</b>`);
    if (data.task) chips.push(`任务 <b>${escapeHtml(data.task)}</b>`);
    if (data.duration !== null && data.duration !== undefined) chips.push(`音频 <b>${Number(data.duration).toFixed(2)} s</b>`);
    if (Array.isArray(data.tokens)) chips.push(`token <b>${data.tokens.length}</b>`);
    chips.push(`耗时 <b>${elapsed} s</b>`);
    $('#asr-meta').innerHTML = chips.map((c) => `<span class="meta-chip">${c}</span>`).join('');
    status.textContent = `完成 · ${elapsed} s`;
  } catch (err) {
    status.textContent = `失败: ${err.message || err}`;
    toast(`识别失败: ${err.message || err}`, 'err');
  } finally {
    button.disabled = false;
  }
}

function bindAsr() {
  $('#asr-file').addEventListener('change', (evt) => {
    if (evt.target.files && evt.target.files[0]) setAsrFile(evt.target.files[0]);
  });
  $('#asr-record').addEventListener('click', toggleRecording);
  $('#asr-run').addEventListener('click', runAsr);
  $('#asr-copy').addEventListener('click', () => copyText($('#asr-result').textContent));
}

/* ------------------------------------------------------------------ TTS */

function updateTtsOptions() {
  const task = state.taskMap[state.ttsTask];
  const caps = (task && task.capabilities) || {};
  $('#tts-lang-wrap').classList.toggle('hidden', !caps.language);
  $('#tts-nonstream-wrap').classList.toggle('hidden', !caps.non_streaming);
  $('#tts-steps-wrap').classList.toggle('hidden', !caps.steps);
  $('#tts-lang-list').innerHTML = (caps.languages || []).map((lang) => `<option value="${escapeHtml(lang)}"></option>`).join('');
  if (caps.language && !$('#tts-language').value) $('#tts-language').value = 'Auto';
  const xvecLabel = $('#tts-reg-xvec').closest('label');
  if (xvecLabel) xvecLabel.classList.toggle('hidden', state.ttsTask !== 'qwen3_tts');
}

async function refreshVoices(selectName) {
  const task = state.taskMap[state.ttsTask];
  const sel = $('#tts-voice');
  if (!task) return;
  const previous = selectName || sel.value;
  if (!task.status.kind) {
    sel.innerHTML = '<option value="">（未加载模型）</option>';
    state.tts.voices = [];
    return;
  }
  try {
    const data = await apiJson(`/api/tasks/${state.ttsTask}/voices`);
    state.tts.voices = data.voices || [];
    if (!state.tts.voices.length) {
      sel.innerHTML = '<option value="">（暂无音色，请先注册）</option>';
      return;
    }
    sel.innerHTML = state.tts.voices.map((voice) => `<option value="${escapeHtml(voice)}">${escapeHtml(voice)}</option>`).join('');
    if (state.tts.voices.includes(previous)) sel.value = previous;
    else if (state.tts.voices.includes('default')) sel.value = 'default';
  } catch (err) {
    sel.innerHTML = '<option value="">（读取音色失败）</option>';
  }
}

async function runTts() {
  const text = $('#tts-text').value.trim();
  if (!text) {
    toast('请输入要合成的文本', 'err');
    return;
  }
  const task = state.taskMap[state.ttsTask];
  const caps = (task && task.capabilities) || {};
  const body = {
    task: state.ttsTask,
    text,
    voice: $('#tts-voice').value || null,
    speed: parseOptionalFloat($('#tts-speed').value) ?? 1.0,
    seed: parseOptionalInt($('#tts-seed').value),
  };
  if (caps.language) body.language = $('#tts-language').value.trim() || null;
  if (caps.non_streaming) body.non_streaming = $('#tts-nonstream').checked;
  if (caps.steps) body.steps = parseOptionalInt($('#tts-steps').value);
  const button = $('#tts-run');
  const status = $('#tts-status');
  button.disabled = true;
  status.textContent = '合成中...';
  const started = performance.now();
  try {
    let res;
    try {
      res = await fetch('/api/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
    } catch (err) {
      throw new Error('无法连接 GUI 服务，请确认 python gui/app.py 仍在运行');
    }
    if (!res.ok) {
      let detail = `${res.status} ${res.statusText}`;
      try {
        const data = await res.json();
        detail = data.detail || JSON.stringify(data);
      } catch (err) {
        try {
          const raw = await res.text();
          if (raw) detail = raw.slice(0, 500);
        } catch (err2) { /* ignore */ }
      }
      throw new Error(detail);
    }
    const blob = await res.blob();
    const elapsedHeader = parseFloat(res.headers.get('X-Elapsed-Seconds') || '');
    const durationHeader = parseFloat(res.headers.get('X-Audio-Duration') || '');
    const elapsed = Number.isFinite(elapsedHeader) && elapsedHeader > 0 ? elapsedHeader : (performance.now() - started) / 1000;
    const duration = Number.isFinite(durationHeader) ? durationHeader : 0;
    if (state.tts.audioUrl) URL.revokeObjectURL(state.tts.audioUrl);
    state.tts.audioUrl = URL.createObjectURL(blob);
    $('#tts-audio').src = state.tts.audioUrl;
    $('#tts-download').href = state.tts.audioUrl;
    $('#tts-output').classList.remove('hidden');
    let meta = '';
    if (duration > 0) meta += `音频 ${duration.toFixed(2)} s · `;
    meta += `耗时 ${elapsed.toFixed(2)} s`;
    if (duration > 0 && elapsed > 0) meta += ` · ${(duration / elapsed).toFixed(2)}× 实时`;
    $('#tts-meta').textContent = meta;
    status.textContent = `完成 · ${elapsed.toFixed(2)} s`;
  } catch (err) {
    status.textContent = `失败: ${err.message || err}`;
    toast(`合成失败: ${err.message || err}`, 'err');
  } finally {
    button.disabled = false;
  }
}

async function registerVoice() {
  const name = $('#tts-reg-name').value.trim();
  const fileInput = $('#tts-reg-file');
  const file = fileInput.files && fileInput.files[0];
  if (!name || !file) {
    toast('请填写音色名称并选择参考音频 WAV', 'err');
    return;
  }
  const form = new FormData();
  form.append('name', name);
  form.append('file', file, file.name || 'ref.wav');
  form.append('ref_text', $('#tts-reg-text').value.trim());
  form.append('x_vector_only', $('#tts-reg-xvec').checked ? 'true' : 'false');
  const button = $('#tts-reg-btn');
  const status = $('#tts-reg-status');
  button.disabled = true;
  status.textContent = '注册中...';
  try {
    const data = await apiJson(`/api/tasks/${state.ttsTask}/voices`, { method: 'POST', body: form });
    status.textContent = `已注册音色: ${name}`;
    toast(`已注册音色: ${name}`, 'ok');
    await refreshVoices(name);
    await refreshTasks();
    await refreshVoices(name);
  } catch (err) {
    status.textContent = `失败: ${err.message || err}`;
    toast(`注册失败: ${err.message || err}`, 'err');
  } finally {
    button.disabled = false;
  }
}

function bindTts() {
  $('#tts-run').addEventListener('click', runTts);
  $('#tts-refresh-voices').addEventListener('click', () => refreshVoices());
  $('#tts-reg-btn').addEventListener('click', registerVoice);
}

/* ------------------------------------------------------------------ OCR */

function bindOcr() {
  $('#ocr-file').addEventListener('change', (evt) => {
    const file = evt.target.files && evt.target.files[0];
    if (!file) return;
    state.ocr.file = file;
    if (state.ocr.url) URL.revokeObjectURL(state.ocr.url);
    state.ocr.url = URL.createObjectURL(file);
    const preview = $('#ocr-preview');
    preview.src = state.ocr.url;
    preview.classList.remove('hidden');
  });
  $('#ocr-run').addEventListener('click', async () => {
    if (!state.ocr.file) {
      toast('请先选择图片', 'err');
      return;
    }
    const button = $('#ocr-run');
    const status = $('#ocr-status');
    const form = new FormData();
    form.append('file', state.ocr.file, state.ocr.file.name || 'image.png');
    form.append('task', $('#ocr-task').value);
    form.append('prompt', $('#ocr-prompt').value.trim());
    form.append('max_new_tokens', $('#ocr-max').value || '1024');
    button.disabled = true;
    status.textContent = '识别中...';
    const started = performance.now();
    try {
      const data = await apiJson('/api/ocr', { method: 'POST', body: form });
      const elapsed = ((performance.now() - started) / 1000).toFixed(2);
      $('#ocr-result').textContent = data.text || '(空)';
      status.textContent = `完成 · ${elapsed} s`;
    } catch (err) {
      status.textContent = `失败: ${err.message || err}`;
      toast(`OCR 失败: ${err.message || err}`, 'err');
    } finally {
      button.disabled = false;
    }
  });
  $('#ocr-copy').addEventListener('click', () => copyText($('#ocr-result').textContent));
}

/* ------------------------------------------------------------------ image */

function bindImage() {
  $('#img-size').addEventListener('change', () => {
    const isCustom = $('#img-size').value === 'custom';
    $('#img-custom-wrap').classList.toggle('hidden', !isCustom);
  });
  $('#img-run').addEventListener('click', async () => {
    const prompt = $('#img-prompt').value.trim();
    if (!prompt) {
      toast('请输入提示词', 'err');
      return;
    }
    const size = $('#img-size').value === 'custom' ? $('#img-custom').value.trim() : $('#img-size').value;
    const body = {
      prompt,
      size: size || '1024x1024',
      n: parseInt($('#img-n').value, 10) || 1,
      seed: parseOptionalInt($('#img-seed').value),
      steps: parseOptionalInt($('#img-steps').value),
    };
    const button = $('#img-run');
    const status = $('#img-status');
    button.disabled = true;
    status.textContent = '生成中（可能需要数十秒）...';
    const started = performance.now();
    try {
      const data = await apiJson('/api/image', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const elapsed = data.elapsed !== undefined ? data.elapsed : (performance.now() - started) / 1000;
      const gallery = $('#img-gallery');
      gallery.innerHTML = (data.images || []).map((b64, index) => {
        const src = `data:image/png;base64,${b64}`;
        return `<figure>
          <img src="${src}" alt="生成图像 ${index + 1}">
          <figcaption>
            <span>#${index + 1}</span>
            <a class="btn ghost small" download="image_${index + 1}.png" href="${src}">下载 PNG</a>
          </figcaption>
        </figure>`;
      }).join('');
      status.textContent = `完成 · ${Number(elapsed).toFixed(2)} s`;
    } catch (err) {
      status.textContent = `失败: ${err.message || err}`;
      toast(`生成失败: ${err.message || err}`, 'err');
    } finally {
      button.disabled = false;
    }
  });
}

/* ------------------------------------------------------------------ video */

function bindVideo() {
  $('#vid-size').addEventListener('change', () => {
    const isCustom = $('#vid-size').value === 'custom';
    $('#vid-custom-wrap').classList.toggle('hidden', !isCustom);
  });
  $('#vid-image').addEventListener('change', (evt) => {
    const file = evt.target.files && evt.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.video.imageData = String(reader.result);
      const preview = $('#vid-image-preview');
      preview.src = state.video.imageData;
      preview.classList.remove('hidden');
    };
    reader.readAsDataURL(file);
  });
  $('#vid-image-clear').addEventListener('click', () => {
    state.video.imageData = null;
    $('#vid-image').value = '';
    const preview = $('#vid-image-preview');
    preview.src = '';
    preview.classList.add('hidden');
  });
  $('#vid-run').addEventListener('click', async () => {
    const prompt = $('#vid-prompt').value.trim();
    if (!prompt) {
      toast('请输入提示词', 'err');
      return;
    }
    const size = $('#vid-size').value === 'custom' ? $('#vid-custom').value.trim() : $('#vid-size').value;
    const body = {
      prompt,
      size: size || '1280x704',
      num_frames: parseOptionalInt($('#vid-frames').value) ?? 81,
      steps: parseOptionalInt($('#vid-steps').value),
      seed: parseOptionalInt($('#vid-seed').value),
      guidance_scale: parseOptionalFloat($('#vid-cfg').value),
      negative_prompt: $('#vid-negative').value.trim() || null,
      image: state.video.imageData || null,
    };
    const button = $('#vid-run');
    const status = $('#vid-status');
    button.disabled = true;
    status.textContent = state.video.imageData
      ? '图生视频生成中（1280×704 / 81 帧约需 7 分钟）...'
      : '生成中（1280×704 / 81 帧约需 7 分钟）...';
    try {
      const data = await apiJson('/api/video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const player = $('#vid-player');
      player.src = data.video_url;
      player.load();
      $('#vid-sheet').src = data.contact_sheet_url;
      $('#vid-download-mp4').href = data.video_url;
      const zipLink = $('#vid-download-zip');
      if (data.frames_zip_url) {
        zipLink.href = data.frames_zip_url;
        zipLink.classList.remove('hidden');
      } else {
        zipLink.classList.add('hidden');
      }
      $('#vid-meta').innerHTML = `
        <span class="meta-chip">尺寸 <b>${data.width} × ${data.height}</b></span>
        <span class="meta-chip">帧数 <b>${data.num_frames}</b></span>
        <span class="meta-chip">帧率 <b>${data.fps} fps</b></span>
        <span class="meta-chip">耗时 <b>${Number(data.elapsed || 0).toFixed(1)} s</b></span>`;
      $('#vid-result').classList.remove('hidden');
      status.textContent = `完成 · ${Number(data.elapsed || 0).toFixed(1)} s`;
    } catch (err) {
      status.textContent = `失败: ${err.message || err}`;
      toast(`生成失败: ${err.message || err}`, 'err');
    } finally {
      button.disabled = false;
    }
  });
}

/* ------------------------------------------------------------------ VLA */

function bindVla() {
  const bindPreview = (inputSel, previewSel, key) => {
    $(inputSel).addEventListener('change', (evt) => {
      const file = evt.target.files && evt.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        state.vla[key] = String(reader.result);
        const preview = $(previewSel);
        preview.src = state.vla[key];
        preview.classList.remove('hidden');
      };
      reader.readAsDataURL(file);
    });
  };
  bindPreview('#vla-main', '#vla-main-preview', 'mainData');
  bindPreview('#vla-wrist', '#vla-wrist-preview', 'wristData');

  $('#vla-copy').addEventListener('click', () => {
    if (!state.vla.lastResult) {
      toast('暂无结果', 'err');
      return;
    }
    copyText(JSON.stringify(state.vla.lastResult, null, 2));
  });

  $('#vla-run').addEventListener('click', async () => {
    if (!state.vla.mainData) {
      toast('请先上传 main 相机图像', 'err');
      return;
    }
    const stateText = $('#vla-state').value.trim();
    const stateValues = stateText.split(/[,\s]+/).filter((part) => part !== '').map(Number);
    if (stateValues.length !== 8 || stateValues.some((v) => !Number.isFinite(v))) {
      toast('state 需要 8 个数值，用逗号分隔', 'err');
      return;
    }
    const prompt = $('#vla-prompt').value.trim();
    if (!prompt) {
      toast('请输入任务提示词', 'err');
      return;
    }
    const body = {
      prompt,
      state: stateValues,
      main_image: state.vla.mainData,
      wrist_image: state.vla.wristData || null,
      seed: parseOptionalInt($('#vla-seed').value) ?? 0,
    };
    const button = $('#vla-run');
    const status = $('#vla-status');
    button.disabled = true;
    status.textContent = '推理中...';
    try {
      const data = await apiJson('/api/pi05/infer', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const actions = data.actions || [];
      state.vla.lastResult = data;
      if (state.vla.downloadUrl) URL.revokeObjectURL(state.vla.downloadUrl);
      const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
      state.vla.downloadUrl = URL.createObjectURL(blob);
      $('#vla-download').href = state.vla.downloadUrl;
      const rows = actions.slice(0, 10).map((row, index) => {
        const cells = row.map((v) => `<td>${Number(v).toFixed(4)}</td>`).join('');
        return `<tr><td>${index}</td>${cells}</tr>`;
      }).join('');
      const cols = actions.length ? actions[0].length : 0;
      const header = '<tr><th>step</th>' + Array.from({ length: cols }, (_, i) => `<th>a${i}</th>`).join('') + '</tr>';
      $('#vla-result').innerHTML = `
        <div class="row">
          <span class="meta-chip">actions <b>${actions.length} × ${cols}</b></span>
          <span class="meta-chip">模型推理 <b>${Number(data.model_inference_s || 0).toFixed(3)} s</b></span>
          <span class="meta-chip">总耗时 <b>${Number(data.elapsed || 0).toFixed(3)} s</b></span>
        </div>
        <div style="overflow-x:auto; margin-top:10px">
          <table class="vla-table"><thead>${header}</thead><tbody>${rows}</tbody></table>
        </div>
        ${actions.length > 10 ? '<div class="muted small" style="margin-top:6px">仅显示前 10 步，完整动作可复制或下载 JSON。</div>' : ''}`;
      status.textContent = `完成 · ${Number(data.elapsed || 0).toFixed(2)} s`;
    } catch (err) {
      status.textContent = `失败: ${err.message || err}`;
      toast(`推理失败: ${err.message || err}`, 'err');
    } finally {
      button.disabled = false;
    }
  });
}

/* ------------------------------------------------------------------ models page */

function renderModelsTable() {
  const tbody = $('#models-tbody');
  if (!tbody) return;
  tbody.innerHTML = state.tasks.map((task) => {
    const st = task.status;
    const detail = modelDetail(st);
    return `<tr>
      <td><b>${escapeHtml(task.name)}</b><div class="detail">${escapeHtml(task.category)}</div></td>
      <td>${statusPill(st)}</td>
      <td class="detail">${escapeHtml(detail || '未配置')}</td>
      <td>
        <div class="actions">
          <button class="btn ghost small" data-model-open="${escapeHtml(task.id)}">打开</button>
          <button class="btn danger small" data-model-unload="${escapeHtml(task.id)}" ${st.kind ? '' : 'disabled'}>卸载 / 断开</button>
        </div>
      </td>
    </tr>`;
  }).join('');
  $$('[data-model-open]', tbody).forEach((btn) => {
    btn.addEventListener('click', () => openTaskPage(btn.dataset.modelOpen));
  });
  $$('[data-model-unload]', tbody).forEach((btn) => {
    btn.addEventListener('click', () => unloadTask(btn.dataset.modelUnload));
  });
}

function openTaskPage(taskId) {
  const task = state.taskMap[taskId];
  if (!task) return;
  const category = task.category;
  if (category === 'asr') {
    state.asrTask = taskId;
    renderModelBars();
    updateAsrOptions();
  } else if (category === 'tts') {
    state.ttsTask = taskId;
    renderModelBars();
    updateTtsOptions();
  }
  switchPage(category);
}

function bindModels() {
  $('#models-refresh').addEventListener('click', () => refreshTasks());
  $('#models-unload-all').addEventListener('click', async () => {
    try {
      await apiJson('/api/tasks/unload_all', { method: 'POST' });
      toast('已卸载 / 断开全部模型', 'ok');
      await refreshTasks();
      await refreshVoices();
    } catch (err) {
      toast(`操作失败: ${err.message || err}`, 'err');
    }
  });
}

/* ------------------------------------------------------------------ init */

async function init() {
  initNav();
  initTabs();
  bindChat();
  bindAsr();
  bindTts();
  bindOcr();
  bindImage();
  bindVideo();
  bindVla();
  bindModels();
  try {
    await refreshTasks();
    updateAsrOptions();
    updateTtsOptions();
  } catch (err) {
    toast(`读取任务列表失败: ${err.message || err}`, 'err');
  }
}

document.addEventListener('DOMContentLoaded', init);
