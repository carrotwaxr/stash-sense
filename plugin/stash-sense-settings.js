/**
 * Stash Sense Settings Module
 * Settings tab UI for the plugin page — hardware info, sidecar configuration
 */
(function() {
  'use strict';

  const SS = window.StashSense;
  if (!SS) {
    console.error('[Stash Sense] Core module not loaded');
    return;
  }

  // ==================== Settings API ====================

  async function apiCall(mode, params = {}) {
    const settings = await SS.getSettings();
    const result = await SS.runPluginOperation(mode, {
      sidecar_url: settings.sidecarUrl,
      ...params,
    });
    if (result.error) {
      throw new Error(result.error);
    }
    return result;
  }

  const SettingsAPI = {
    async getAll() {
      return apiCall('settings_get_all');
    },
    async update(key, value) {
      return apiCall('settings_update', { key, value });
    },
    async reset(key) {
      return apiCall('settings_reset', { key });
    },
    async getSystemInfo() {
      return apiCall('system_info');
    },
  };

  // ==================== State ====================

  let settingsData = null;
  let systemInfo = null;
  let saveTimeouts = {};

  // ==================== Rendering ====================

  function createSettingsContainer() {
    const container = SS.createElement('div', {
      id: 'ss-settings',
      className: 'ss-settings-page',
    });
    return container;
  }

  async function renderSettings(container) {
    container.innerHTML = '<div class="ss-settings-loading">Loading settings...</div>';

    try {
      const [settingsResult, infoResult] = await Promise.all([
        SettingsAPI.getAll(),
        SettingsAPI.getSystemInfo(),
      ]);
      settingsData = settingsResult;
      systemInfo = infoResult;
    } catch (e) {
      const errorDiv = SS.createElement('div', { className: 'ss-settings-error' });
      errorDiv.appendChild(SS.createElement('h3', { textContent: 'Failed to load settings' }));
      errorDiv.appendChild(SS.createElement('p', { textContent: e.message }));
      errorDiv.appendChild(SS.createElement('button', {
        className: 'ss-btn ss-btn-primary',
        textContent: 'Retry',
        events: { click: () => window.StashSenseSettings.refresh() },
      }));
      container.innerHTML = '';
      container.appendChild(errorDiv);
      return;
    }

    container.innerHTML = '';

    // Header
    const header = SS.createElement('div', { className: 'ss-settings-header' });
    header.innerHTML = `
      <h1>Settings</h1>
      <p class="ss-settings-subtitle">Sidecar configuration and hardware info</p>
    `;
    container.appendChild(header);

    // Hardware banner
    if (systemInfo?.hardware) {
      container.appendChild(renderHardwareBanner(systemInfo));
    }

    // Curation (shared settings stored in Stash)
    container.appendChild(await renderCurationCategory());

    // Models section
    container.appendChild(await renderModelsCategory());

    // Endpoint priority ordering
    container.appendChild(await renderEndpointPriorityCategory());

    // Settings categories
    if (settingsData?.categories) {
      const cats = Object.entries(settingsData.categories)
        .sort((a, b) => (a[1].order || 0) - (b[1].order || 0));

      for (const [catKey, cat] of cats) {
        container.appendChild(renderCategory(catKey, cat));
      }
    }

    // Display settings (from plugin-local user settings)
    container.appendChild(await renderDisplayCategory());

    // Upstream sync field monitoring
    container.appendChild(await renderUpstreamSyncCategory());

    // Job Schedules section
    await renderSchedulesCategory(container);
  }

  function renderHardwareBanner(info) {
    const hw = info.hardware;
    const banner = SS.createElement('div', { className: 'ss-hw-banner' });

    const tierClass = hw.tier === 'gpu-high' ? 'ss-tier-high' :
                      hw.tier === 'gpu-low' ? 'ss-tier-low' : 'ss-tier-cpu';

    const gpuText = hw.gpu_available
      ? `${hw.gpu_name || 'GPU'} (${hw.gpu_vram_mb ? Math.round(hw.gpu_vram_mb / 1024) + 'GB VRAM' : 'unknown VRAM'})`
      : 'No GPU detected';

    const uptimeMin = Math.floor((info.uptime_seconds || 0) / 60);
    const uptimeStr = uptimeMin < 60
      ? `${uptimeMin}m`
      : `${Math.floor(uptimeMin / 60)}h ${uptimeMin % 60}m`;

    banner.innerHTML = `
      <div class="ss-hw-banner-content">
        <div class="ss-hw-main">
          <span class="ss-hw-tier ${tierClass}">${hw.tier}</span>
          <span class="ss-hw-gpu">${gpuText}</span>
        </div>
        <div class="ss-hw-details">
          <span>${hw.memory_total_mb ? Math.round(hw.memory_total_mb / 1024) + 'GB RAM' : ''}</span>
          <span>${hw.cpu_cores || '?'} cores</span>
          <span>v${info.version || '?'}</span>
          <span>up ${uptimeStr}</span>
        </div>
      </div>
    `;

    // Media library mounts and the ids files are written as
    const media = info.media;
    if (media) {
      const row = SS.createElement('div', { className: 'ss-hw-details ss-hw-media' });
      if (media.config_error) {
        row.appendChild(SS.createElement('span', {
          className: 'ss-hw-media-error', textContent: media.config_error,
        }));
      }
      for (const m of media.mounts || []) {
        const label = m.mode === 'missing' ? 'not mounted' : m.mode;
        row.appendChild(SS.createElement('span', {
          className: `ss-hw-media-mount ss-media-${m.mode}`,
          textContent: `Media ${m.path}: ${label}`,
          attrs: m.reason ? { title: m.reason } : {},
        }));
      }
      if (info.process) {
        row.appendChild(SS.createElement('span', {
          textContent: `files owned by ${info.process.uid}:${info.process.gid}`,
        }));
      }
      banner.appendChild(row);
    }
    return banner;
  }

  // ==================== Curation Category ====================
  // Shared curation settings live in the stash-sense plugin's settings in Stash
  // (configuration { plugins }["stash-sense"]), so other tools can read them too.
  // The browser reads and writes them straight through Stash GraphQL.

  const CURATION_PLUGIN_ID = 'stash-sense';

  const CURATION_PICKERS = [
    {
      key: 'excludeTagIds', label: 'Tags', noun: 'tag',
      field: 'findTags', list: 'tags',
      hint: 'A tag also excludes its child tags.',
    },
    {
      key: 'excludeGroupIds', label: 'Groups', noun: 'group',
      field: 'findGroups', list: 'groups',
      hint: 'A group also excludes its sub-groups.',
    },
    {
      key: 'excludeStudioIds', label: 'Studios', noun: 'studio',
      field: 'findStudios', list: 'studios',
      hint: 'A studio also excludes its child studios.',
    },
  ];

  // Quality flag work-queue groups (#133): one group ID per flag.
  const QUALITY_GROUP_FIELDS = [
    { key: 'qualityGroupBroken', label: 'Broken group ID' },
    { key: 'qualityGroupRip', label: 'Rip group ID' },
    { key: 'qualityGroupBelowStudio', label: 'Below studio group ID' },
    { key: 'qualityGroupFormat', label: 'Format group ID' },
  ];

  // AI upscales in duplicate detection (#130). Keep in step with api/duplicates/keeper.py.
  const UPSCALE_POLICIES = [
    { value: 'none', label: 'No special treatment (an upscale is just another copy)' },
    { value: 'keep_original', label: 'Keep the original (an upscale always loses to it)' },
    { value: 'keep_both', label: 'Keep the best original and the best upscale' },
  ];
  const DEFAULT_UPSCALE_PATTERNS = [
    'upscal', 'topaz', 'tvai', 'starlight', 'proteus', '\\bai[ -]?enhanced', '_\\d{3,4}p_\\d{8}',
    '_scale_\\d+(\\.\\d+)?x', '^(?!.*/originals).*/upscaled/',
  ].join(', ');

  // What duplicate detection keeps when the best file is clearly shorter than another copy (#130).
  // Keep in step with api/duplicates/keeper.py.
  const LONGER_COPY_POLICIES = [
    { value: 'keep_both', label: 'Keep both (the best file and the longer one, which may hold extra content)' },
    { value: 'keep_longer', label: 'Keep the longer file alone, unless the best file is clearly better (twice the detail)' },
  ];
  const DEFAULT_LONGER_COPY = 'keep_both';

  // The codec guess is off unless the stored value says on (missing means off).
  function isOn(value) {
    return value === true || ['true', '1', 'yes', 'on'].includes(String(value).trim().toLowerCase());
  }

  // Report-only is on unless the stored value says off (missing means on).
  function isQualityOff(value) {
    return value === false || ['false', '0', 'no', 'off'].includes(String(value).trim().toLowerCase());
  }

  async function stashGql(query, variables = {}) {
    const response = await fetch('/graphql', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, variables }),
    });
    if (!response.ok) throw new Error(`Stash returned HTTP ${response.status}`);
    const result = await response.json();
    if (result.errors) throw new Error(result.errors[0]?.message || 'GraphQL error');
    return result.data;
  }

  async function loadStashPluginConfig() {
    const data = await stashGql('query CurationConfig { configuration { plugins } }');
    return data?.configuration?.plugins?.[CURATION_PLUGIN_ID] || {};
  }

  function parseIdList(value) {
    const seen = new Set();
    for (const part of String(value || '').split(',')) {
      const id = part.trim();
      if (/^\d+$/.test(id)) seen.add(id);
    }
    return [...seen];
  }

  function parseNameList(value) {
    const seen = new Set();
    for (const part of String(value || '').split(',')) {
      const name = part.trim().toLowerCase();
      if (name) seen.add(name);
    }
    return [...seen];
  }

  async function resolveEntityNames(picker, ids) {
    const names = new Map();
    if (!ids.length) return names;
    try {
      const data = await stashGql(
        `query CurationNames($ids: [ID!]) {
          ${picker.field}(ids: $ids, filter: { per_page: -1 }) {
            ${picker.list} { id name }
          }
        }`,
        { ids }
      );
      for (const item of data?.[picker.field]?.[picker.list] || []) {
        names.set(String(item.id), item.name);
      }
    } catch (e) {
      console.warn(`[Stash Sense] Could not resolve ${picker.noun} names:`, e);
    }
    return names;
  }

  async function searchEntities(picker, q) {
    const data = await stashGql(
      `query CurationSearch($filter: FindFilterType) {
        ${picker.field}(filter: $filter) {
          ${picker.list} { id name }
        }
      }`,
      { filter: { q, per_page: 10 } }
    );
    return data?.[picker.field]?.[picker.list] || [];
  }

  /**
   * One picker: removable chips for the selected entities plus a search box.
   * Returns { element, getIds }.
   */
  function createEntityPicker(picker, initialIds, initialNames) {
    const selected = initialIds.slice();
    const names = new Map(initialNames);

    const wrap = SS.createElement('div', { className: 'ss-picker' });
    wrap.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: picker.label,
    }));
    const chips = SS.createElement('div', { className: 'ss-chips' });
    wrap.appendChild(chips);

    const searchWrap = SS.createElement('div', { className: 'ss-picker-search' });
    const input = SS.createElement('input', {
      className: 'ss-text-input',
      attrs: {
        type: 'text',
        placeholder: `Search ${picker.label.toLowerCase()} to add...`,
        autocomplete: 'off',
      },
    });
    const dropdown = SS.createElement('div', { className: 'ss-picker-dropdown' });
    dropdown.style.display = 'none';
    searchWrap.appendChild(input);
    searchWrap.appendChild(dropdown);
    wrap.appendChild(searchWrap);

    function renderChips() {
      chips.textContent = '';
      if (!selected.length) {
        chips.appendChild(SS.createElement('span', {
          className: 'ss-setting-desc', textContent: `No ${picker.label.toLowerCase()} excluded`,
        }));
        return;
      }
      for (const id of selected) {
        const chip = SS.createElement('span', { className: 'ss-chip' });
        chip.appendChild(SS.createElement('span', {
          className: 'ss-chip-label',
          textContent: names.get(id) || `#${id} (not found)`,
          attrs: { title: `${picker.noun} id ${id}` },
        }));
        chip.appendChild(SS.createElement('button', {
          className: 'ss-chip-remove',
          textContent: '×',
          attrs: { type: 'button', 'aria-label': `Remove ${names.get(id) || id}` },
          events: {
            click: () => {
              const i = selected.indexOf(id);
              if (i >= 0) selected.splice(i, 1);
              renderChips();
            },
          },
        }));
        chips.appendChild(chip);
      }
    }

    function hideDropdown() {
      dropdown.style.display = 'none';
      dropdown.textContent = '';
    }

    function showMessage(text) {
      dropdown.textContent = '';
      dropdown.appendChild(SS.createElement('div', {
        className: 'ss-picker-empty', textContent: text,
      }));
      dropdown.style.display = 'block';
    }

    function showResults(items) {
      const fresh = items.filter(it => !selected.includes(String(it.id)));
      if (!fresh.length) {
        showMessage(items.length ? 'Already selected' : 'No matches');
        return;
      }
      dropdown.textContent = '';
      for (const it of fresh) {
        const id = String(it.id);
        dropdown.appendChild(SS.createElement('div', {
          className: 'ss-picker-option',
          textContent: it.name,
          attrs: { title: `${picker.noun} id ${id}` },
          events: {
            // mousedown so it fires before the input's blur hides the dropdown
            mousedown: (ev) => {
              ev.preventDefault();
              if (!selected.includes(id)) selected.push(id);
              names.set(id, it.name);
              input.value = '';
              hideDropdown();
              renderChips();
            },
          },
        }));
      }
      dropdown.style.display = 'block';
    }

    let debounce = null;
    let requestSeq = 0;
    input.addEventListener('input', () => {
      clearTimeout(debounce);
      const q = input.value.trim();
      if (!q) {
        requestSeq++;
        hideDropdown();
        return;
      }
      debounce = setTimeout(async () => {
        const seq = ++requestSeq;
        try {
          const items = await searchEntities(picker, q);
          if (seq === requestSeq) showResults(items);
        } catch (e) {
          if (seq === requestSeq) showMessage(`Search failed: ${e.message}`);
        }
      }, 250);
    });
    input.addEventListener('blur', () => {
      requestSeq++;
      setTimeout(hideDropdown, 100);
    });

    wrap.appendChild(SS.createElement('span', {
      className: 'ss-setting-desc', textContent: picker.hint,
    }));

    renderChips();
    return { element: wrap, getIds: () => selected.slice() };
  }

  function describeCurationStatus(result) {
    if (!result || (result.error && !result.settings)) {
      return { ok: false, text: `Sidecar unreachable (${result?.error || 'no response'}); it will pick up the saved settings within a minute.` };
    }
    if (result.error) {
      return { ok: false, text: `Sidecar could not resolve the exclusion list: ${result.error}` };
    }
    if (typeof result.excluded_scene_count === 'number') {
      const n = result.excluded_scene_count;
      return { ok: true, text: `${n} scene${n === 1 ? '' : 's'} excluded` };
    }
    return { ok: true, text: 'Excluded scene count not available' };
  }

  async function fetchCurationStatus() {
    try {
      const settings = await SS.getSettings();
      return await SS.runPluginOperation('curation_settings', { sidecar_url: settings.sidecarUrl });
    } catch (e) {
      return { error: e.message };
    }
  }

  async function renderCurationCategory() {
    const section = SS.createElement('div', { className: 'ss-settings-category' });
    section.appendChild(SS.createElement('div', {
      className: 'ss-settings-cat-header',
      children: [SS.createElement('h2', { textContent: 'Curation' })],
    }));
    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });
    section.appendChild(body);

    let config;
    try {
      config = await loadStashPluginConfig();
    } catch (e) {
      body.appendChild(SS.createElement('div', {
        className: 'ss-setting-row',
        children: [SS.createElement('span', {
          className: 'ss-curation-status ss-curation-error',
          textContent: `Could not load curation settings from Stash: ${e.message}`,
        })],
      }));
      return section;
    }

    // Never touch: three pickers
    const pickers = [];
    const excludeRow = SS.createElement('div', { className: 'ss-setting-row-vertical' });
    excludeRow.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: 'Never touch',
    }));
    excludeRow.appendChild(SS.createElement('span', {
      className: 'ss-setting-desc',
      textContent: 'Scenes matching any of these are skipped by every curation job and refused by write actions. A tag excludes its child tags, a group its sub-groups, a studio its child studios.',
    }));
    const pickerGrid = SS.createElement('div', { className: 'ss-picker-grid' });
    for (const picker of CURATION_PICKERS) {
      const ids = parseIdList(config[picker.key]);
      const names = await resolveEntityNames(picker, ids);
      const p = createEntityPicker(picker, ids, names);
      pickers.push({ picker, ...p });
      pickerGrid.appendChild(p.element);
    }
    excludeRow.appendChild(pickerGrid);
    body.appendChild(excludeRow);

    // Disfavored formats
    const formatRow = SS.createElement('div', { className: 'ss-setting-row-vertical' });
    formatRow.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: 'Disfavored formats',
    }));
    formatRow.appendChild(SS.createElement('span', {
      className: 'ss-setting-desc',
      textContent: 'Comma-separated. Tie-breakers when picking a keeper, and a file in one of these raises the quality "format" flag; empty means no preference.',
    }));
    const formatGrid = SS.createElement('div', { className: 'ss-picker-grid' });
    const codecInput = SS.createElement('input', {
      className: 'ss-text-input',
      attrs: { type: 'text', placeholder: 'e.g. hevc, vp9', value: config.disfavoredVideoCodecs || '' },
    });
    const containerInput = SS.createElement('input', {
      className: 'ss-text-input',
      attrs: { type: 'text', placeholder: 'e.g. wmv, avi', value: config.disfavoredContainers || '' },
    });
    for (const [label, input] of [['Video codecs', codecInput], ['Containers', containerInput]]) {
      const cell = SS.createElement('div', { className: 'ss-picker' });
      cell.appendChild(SS.createElement('label', { className: 'ss-setting-label', textContent: label }));
      cell.appendChild(input);
      formatGrid.appendChild(cell);
    }
    formatRow.appendChild(formatGrid);
    body.appendChild(formatRow);

    // AI upscales (duplicate detection)
    const upscaleRow = SS.createElement('div', { className: 'ss-setting-row-vertical' });
    upscaleRow.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: 'AI upscales',
    }));
    upscaleRow.appendChild(SS.createElement('span', {
      className: 'ss-setting-desc',
      textContent: 'How duplicate detection treats an AI upscale of a file you also have. Name patterns are comma-separated, case-insensitive regular expressions: a pattern with a / is matched against the whole path, the others against the file name. A pattern that is not a valid regex is matched as plain text. Empty means the defaults.',
    }));
    const upscaleGrid = SS.createElement('div', { className: 'ss-picker-grid' });
    const policySelect = SS.createElement('select', { className: 'ss-select' });
    const storedPolicy = String(config.upscalePolicy || '').trim().toLowerCase();
    const policy = UPSCALE_POLICIES.some(p => p.value === storedPolicy) ? storedPolicy : 'none';
    for (const p of UPSCALE_POLICIES) {
      const opt = SS.createElement('option', { attrs: { value: p.value }, textContent: p.label });
      if (p.value === policy) opt.selected = true;
      policySelect.appendChild(opt);
    }
    const patternsInput = SS.createElement('input', {
      className: 'ss-text-input',
      attrs: { type: 'text', value: String(config.upscalePatterns || '').trim() || DEFAULT_UPSCALE_PATTERNS },
    });
    for (const [label, input] of [['Upscale handling', policySelect], ['Upscale name patterns', patternsInput]]) {
      const cell = SS.createElement('div', { className: 'ss-picker' });
      cell.appendChild(SS.createElement('label', { className: 'ss-setting-label', textContent: label }));
      cell.appendChild(input);
      upscaleGrid.appendChild(cell);
    }
    upscaleRow.appendChild(upscaleGrid);
    const codecGuessInput = SS.createElement('input', { attrs: { type: 'checkbox' } });
    codecGuessInput.checked = isOn(config.upscaleCodecGuess);
    upscaleRow.appendChild(SS.createElement('label', {
      className: 'ss-setting-label',
      children: [codecGuessInput, document.createTextNode(
        ' Guess upscales from codec and size (an av1 file with clearly more pixels than its other copies, or larger than all of them)')],
    }));
    body.appendChild(upscaleRow);

    // A longer copy (duplicate detection)
    const longerRow = SS.createElement('div', { className: 'ss-setting-row-vertical' });
    longerRow.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: 'Longer copies',
    }));
    longerRow.appendChild(SS.createElement('span', {
      className: 'ss-setting-desc',
      textContent: 'What duplicate detection keeps when the best file is clearly shorter than another copy of the same scene. The longer file may hold extra content, such as a supercut.',
    }));
    const longerSelect = SS.createElement('select', { className: 'ss-select' });
    const storedLonger = String(config.longerCopyPolicy || '').trim().toLowerCase();
    const longerPolicy = LONGER_COPY_POLICIES.some(p => p.value === storedLonger) ? storedLonger : DEFAULT_LONGER_COPY;
    for (const p of LONGER_COPY_POLICIES) {
      const opt = SS.createElement('option', { attrs: { value: p.value }, textContent: p.label });
      if (p.value === longerPolicy) opt.selected = true;
      longerSelect.appendChild(opt);
    }
    longerRow.appendChild(longerSelect);
    body.appendChild(longerRow);

    // Quality flags
    const qualityRow = SS.createElement('div', { className: 'ss-setting-row-vertical' });
    qualityRow.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: 'Quality flags',
    }));
    qualityRow.appendChild(SS.createElement('span', {
      className: 'ss-setting-desc',
      textContent: 'While report-only is on, accepting a quality card records your verdict and changes nothing. Turn it off and set a group ID for a flag to have accepted cards add the scene to that group.',
    }));
    const reportOnlyInput = SS.createElement('input', { attrs: { type: 'checkbox' } });
    reportOnlyInput.checked = !isQualityOff(config.qualityReportOnly);
    const reportOnlyLabel = SS.createElement('label', {
      className: 'ss-setting-label',
      children: [reportOnlyInput, document.createTextNode(' Report only')],
    });
    qualityRow.appendChild(reportOnlyLabel);
    const qualityGrid = SS.createElement('div', { className: 'ss-picker-grid' });
    const qualityGroupInputs = {};
    for (const g of QUALITY_GROUP_FIELDS) {
      const input = SS.createElement('input', {
        className: 'ss-text-input',
        attrs: { type: 'text', placeholder: 'group ID', value: config[g.key] || '' },
      });
      qualityGroupInputs[g.key] = input;
      const cell = SS.createElement('div', { className: 'ss-picker' });
      cell.appendChild(SS.createElement('label', { className: 'ss-setting-label', textContent: g.label }));
      cell.appendChild(input);
      qualityGrid.appendChild(cell);
    }
    const percentileInput = SS.createElement('input', {
      className: 'ss-text-input',
      attrs: { type: 'text', placeholder: '10', value: config.qualityPeerPercentile || '' },
    });
    const percentileCell = SS.createElement('div', { className: 'ss-picker' });
    percentileCell.appendChild(SS.createElement('label', {
      className: 'ss-setting-label', textContent: 'Below-studio percentile (1-50)',
    }));
    percentileCell.appendChild(percentileInput);
    qualityGrid.appendChild(percentileCell);
    qualityRow.appendChild(qualityGrid);
    body.appendChild(qualityRow);

    // Save + status
    const saveRow = SS.createElement('div', { className: 'ss-setting-row' });
    const status = SS.createElement('span', { className: 'ss-curation-status' });
    const saveBtn = SS.createElement('button', {
      className: 'ss-btn ss-btn-primary', textContent: 'Save',
      attrs: { type: 'button' },
    });
    saveRow.appendChild(status);
    saveRow.appendChild(saveBtn);
    body.appendChild(saveRow);

    function setStatus(text, kind) {
      status.textContent = text;
      status.className = 'ss-curation-status' + (kind ? ` ss-curation-${kind}` : '');
    }

    // Excluded count from the sidecar (tolerate failure)
    fetchCurationStatus().then((result) => {
      if (status.textContent) return;
      const s = describeCurationStatus(result);
      setStatus(s.ok ? s.text : '', null);
    });

    saveBtn.addEventListener('click', async () => {
      saveBtn.disabled = true;
      setStatus('Saving...', null);
      try {
        // Stash's configurePlugin replaces the plugin's whole settings map, so
        // read the current map, change only our own keys, write the full map back.
        const merged = { ...(await loadStashPluginConfig()) };
        for (const p of pickers) {
          merged[p.picker.key] = [...new Set(p.getIds())].join(',');
        }
        merged.disfavoredVideoCodecs = parseNameList(codecInput.value).join(',');
        merged.disfavoredContainers = parseNameList(containerInput.value).join(',');
        merged.upscalePolicy = policySelect.value;
        // blank stores "the defaults", so a later release's new default patterns still reach this library
        const patterns = patternsInput.value.trim();
        merged.upscalePatterns = patterns === DEFAULT_UPSCALE_PATTERNS ? '' : patterns;
        merged.upscaleCodecGuess = codecGuessInput.checked;
        merged.longerCopyPolicy = longerSelect.value;
        merged.qualityReportOnly = reportOnlyInput.checked;
        for (const g of QUALITY_GROUP_FIELDS) {
          merged[g.key] = parseIdList(qualityGroupInputs[g.key].value).slice(0, 1).join(',');
        }
        merged.qualityPeerPercentile = percentileInput.value.trim();
        await stashGql(
          `mutation CurationSave($input: Map!) {
            configurePlugin(plugin_id: "${CURATION_PLUGIN_ID}", input: $input)
          }`,
          { input: merged }
        );
        codecInput.value = merged.disfavoredVideoCodecs;
        containerInput.value = merged.disfavoredContainers;
        patternsInput.value = merged.upscalePatterns || DEFAULT_UPSCALE_PATTERNS;
      } catch (e) {
        setStatus(`Save failed: ${e.message}`, 'error');
        saveBtn.disabled = false;
        return;
      }

      if (typeof SS.clearSettingsCache === 'function') SS.clearSettingsCache();
      setStatus('Saved to Stash. Updating sidecar...', null);
      let result;
      try {
        const settings = await SS.getSettings();
        const args = { sidecar_url: settings.sidecarUrl };
        const refreshed = await SS.runPluginOperation('curation_refresh', args);
        result = refreshed?.error && !refreshed?.settings
          ? refreshed
          : await SS.runPluginOperation('curation_settings', args);
      } catch (e) {
        result = { error: e.message };
      }
      const s = describeCurationStatus(result);
      setStatus(`Saved. ${s.text}`, s.ok ? 'ok' : 'warn');
      saveBtn.disabled = false;
    });

    return section;
  }

  // ==================== Models Category ====================

  async function renderModelsCategory() {
    const section = SS.createElement('div', { className: 'ss-settings-category' });

    const header = SS.createElement('div', {
      className: 'ss-settings-cat-header',
      innerHTML: '<h2>Models</h2>',
    });
    section.appendChild(header);

    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });

    try {
      const [modelsResult, capabilitiesResult] = await Promise.all([
        apiCall('models_status'),
        apiCall('capabilities'),
      ]);

      const modelsObj = modelsResult.models || {};
      const models = Object.entries(modelsObj).map(([key, info]) => ({
        name: key,
        ...info,
      }));

      if (models.length === 0) {
        const emptyRow = SS.createElement('div', {
          className: 'ss-setting-row ss-setting-hint',
          textContent: 'No models found.',
        });
        body.appendChild(emptyRow);
        section.appendChild(body);
        return section;
      }

      // Group models by their group field
      const groups = {};
      for (const model of models) {
        const group = model.group || 'other';
        if (!groups[group]) groups[group] = [];
        groups[group].push(model);
      }

      let hasNotInstalled = false;

      for (const [groupKey, groupModels] of Object.entries(groups)) {
        // Group sub-header
        const groupLabel = groupKey
          .replace(/_/g, ' ')
          .replace(/\b\w/g, c => c.toUpperCase());

        const groupHeader = SS.createElement('div', {
          className: 'ss-setting-row ss-models-group-header',
        });
        groupHeader.innerHTML = `<span class="ss-setting-label" style="margin-bottom:0">${groupLabel}</span>`;
        body.appendChild(groupHeader);

        for (const model of groupModels) {
          const row = SS.createElement('div', { className: 'ss-setting-row' });

          const modelName = (model.name || '')
            .replace(/_/g, ' ')
            .replace(/\b\w/g, c => c.toUpperCase());

          const sizeMB = model.size
            ? `${(model.size / (1024 * 1024)).toFixed(0)} MB`
            : '';

          const info = SS.createElement('div', { className: 'ss-setting-info' });
          info.innerHTML = `
            <label class="ss-setting-label">${modelName}</label>
            <span class="ss-setting-desc">${sizeMB}</span>
          `;

          const control = SS.createElement('div', { className: 'ss-setting-control' });

          // Status badge
          const statusClass = model.status === 'installed' ? 'ss-model-installed'
            : model.status === 'corrupted' ? 'ss-model-corrupted'
            : 'ss-model-not_installed';

          const statusLabel = model.status === 'installed' ? 'Installed'
            : model.status === 'corrupted' ? 'Corrupted'
            : 'Not Installed';

          const badge = SS.createElement('span', {
            className: `ss-model-status ${statusClass}`,
            textContent: statusLabel,
          });
          control.appendChild(badge);

          // Download button for non-installed models
          if (model.status !== 'installed') {
            hasNotInstalled = true;
            const dlBtn = SS.createElement('button', {
              className: 'ss-btn ss-btn-primary ss-btn-sm',
              textContent: 'Download',
            });

            dlBtn.addEventListener('click', async () => {
              dlBtn.disabled = true;
              dlBtn.textContent = 'Starting...';

              try {
                await apiCall('models_download', { model_name: model.name });

                // Poll for progress with timeout
                const pollStart = Date.now();
                const POLL_TIMEOUT_MS = 300000; // 5 minutes
                let pollErrors = 0;
                const pollInterval = setInterval(async () => {
                  // Timeout: stop polling if exceeded
                  if (Date.now() - pollStart > POLL_TIMEOUT_MS) {
                    clearInterval(pollInterval);
                    dlBtn.textContent = 'Timeout';
                    dlBtn.disabled = false;
                    dlBtn.className = 'ss-btn ss-btn-danger ss-btn-sm';
                    return;
                  }
                  try {
                    const progress = await apiCall('models_progress');
                    pollErrors = 0;
                    const dl = progress.progress?.[model.name] || progress.current;

                    if (dl && dl.percent !== undefined) {
                      dlBtn.textContent = `${Math.round(dl.percent)}%`;
                    }

                    // Check if complete
                    const isComplete = dl?.status === 'complete'
                      || dl?.percent >= 100;

                    if (isComplete || (!dl && progress.status !== 'downloading')) {
                      clearInterval(pollInterval);
                      badge.className = 'ss-model-status ss-model-installed';
                      badge.textContent = 'Installed';
                      dlBtn.remove();
                    }

                    // Check if failed
                    if (dl?.status === 'failed' || dl?.status === 'error') {
                      clearInterval(pollInterval);
                      dlBtn.textContent = 'Retry';
                      dlBtn.disabled = false;
                      dlBtn.className = 'ss-btn ss-btn-danger ss-btn-sm';
                    }
                  } catch (pollErr) {
                    pollErrors++;
                    if (pollErrors >= 5) {
                      clearInterval(pollInterval);
                      dlBtn.textContent = 'Error';
                      dlBtn.disabled = false;
                      dlBtn.className = 'ss-btn ss-btn-danger ss-btn-sm';
                    }
                  }
                }, 1000);
              } catch (err) {
                dlBtn.textContent = 'Error';
                dlBtn.disabled = false;
                dlBtn.className = 'ss-btn ss-btn-danger ss-btn-sm';
                console.error(`[Stash Sense] Failed to download ${model.name}:`, err);
              }
            });

            control.appendChild(dlBtn);
          }

          row.appendChild(info);
          row.appendChild(control);
          body.appendChild(row);
        }
      }

      // Download All button
      if (hasNotInstalled) {
        const downloadAllRow = SS.createElement('div', {
          className: 'ss-setting-row',
          style: 'justify-content: flex-end; margin-top: 8px;',
        });

        const downloadAllBtn = SS.createElement('button', {
          className: 'ss-btn ss-btn-primary',
          textContent: 'Download All',
        });

        downloadAllBtn.addEventListener('click', async () => {
          downloadAllBtn.disabled = true;
          downloadAllBtn.textContent = 'Downloading...';

          try {
            await apiCall('models_download_all');

            // Poll for progress with timeout
            const pollStart = Date.now();
            const POLL_TIMEOUT_MS = 300000; // 5 minutes
            let pollErrors = 0;
            const pollInterval = setInterval(async () => {
              if (Date.now() - pollStart > POLL_TIMEOUT_MS) {
                clearInterval(pollInterval);
                downloadAllBtn.textContent = 'Timeout';
                downloadAllBtn.disabled = false;
                downloadAllBtn.className = 'ss-btn ss-btn-danger';
                return;
              }
              try {
                const progressResult = await apiCall('models_progress');
                pollErrors = 0;
                const entries = Object.values(progressResult.progress || {});

                if (entries.length > 0) {
                  const totalBytes = entries.reduce((s, e) => s + (e.total_bytes || 0), 0);
                  const dlBytes = entries.reduce((s, e) => s + (e.downloaded_bytes || 0), 0);
                  const pct = totalBytes > 0 ? Math.round((dlBytes / totalBytes) * 100) : 0;
                  downloadAllBtn.textContent = `Downloading... ${pct}%`;

                  const allDone = entries.every(e => e.status === 'complete');
                  const anyFailed = entries.some(e => e.status === 'failed');

                  if (allDone) {
                    clearInterval(pollInterval);
                    downloadAllBtn.textContent = 'Done';
                    downloadAllBtn.className = 'ss-btn ss-btn-success';

                    // Refresh the entire settings page after a brief delay
                    setTimeout(() => {
                      if (window.StashSenseSettings) {
                        window.StashSenseSettings.refresh();
                      }
                    }, 1500);
                  } else if (anyFailed) {
                    clearInterval(pollInterval);
                    downloadAllBtn.textContent = 'Retry';
                    downloadAllBtn.disabled = false;
                    downloadAllBtn.className = 'ss-btn ss-btn-danger';
                  }
                }
              } catch (pollErr) {
                pollErrors++;
                if (pollErrors >= 5) {
                  clearInterval(pollInterval);
                  downloadAllBtn.textContent = 'Error';
                  downloadAllBtn.disabled = false;
                  downloadAllBtn.className = 'ss-btn ss-btn-danger';
                }
              }
            }, 1000);
          } catch (err) {
            downloadAllBtn.textContent = 'Error';
            downloadAllBtn.disabled = false;
            downloadAllBtn.className = 'ss-btn ss-btn-danger';
            console.error('[Stash Sense] Failed to download all models:', err);
          }
        });

        downloadAllRow.appendChild(downloadAllBtn);
        body.appendChild(downloadAllRow);
      }
    } catch (e) {
      const errorRow = SS.createElement('div', {
        className: 'ss-setting-row ss-setting-hint',
        textContent: `Failed to load model status: ${e.message}`,
      });
      errorRow.style.color = '#ef4444';
      body.appendChild(errorRow);
    }

    section.appendChild(body);
    return section;
  }

  function renderCategory(catKey, cat) {
    const section = SS.createElement('div', { className: 'ss-settings-category' });

    const header = SS.createElement('div', {
      className: 'ss-settings-cat-header',
      innerHTML: `<h2>${cat.label}</h2>`,
    });

    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });

    for (const [key, setting] of Object.entries(cat.settings)) {
      body.appendChild(renderSetting(key, setting));
    }

    section.appendChild(header);
    section.appendChild(body);
    return section;
  }

  function renderSetting(key, setting) {
    const row = SS.createElement('div', { className: 'ss-setting-row' });

    const info = SS.createElement('div', { className: 'ss-setting-info' });
    info.innerHTML = `
      <label class="ss-setting-label">${setting.label}</label>
      <span class="ss-setting-desc">${setting.description}</span>
    `;

    const control = SS.createElement('div', { className: 'ss-setting-control' });

    if (setting.type === 'bool') {
      control.appendChild(renderToggle(key, setting));
    } else if (setting.type === 'int' || setting.type === 'float') {
      control.appendChild(renderNumberInput(key, setting));
    } else {
      control.appendChild(renderTextInput(key, setting));
    }

    // Reset button (only when overridden)
    if (setting.is_override) {
      const resetBtn = SS.createElement('button', {
        className: 'ss-setting-reset',
        textContent: 'Reset',
        events: {
          click: async () => {
            try {
              const result = await SettingsAPI.reset(key);
              setting.value = result.value;
              setting.is_override = false;
              // Re-render this row
              const parent = row.parentNode;
              const newRow = renderSetting(key, setting);
              parent.replaceChild(newRow, row);
              showSaveIndicator(newRow, 'Reset');
            } catch (e) {
              console.error(`Failed to reset ${key}:`, e);
            }
          },
        },
      });
      control.appendChild(resetBtn);
    }

    row.appendChild(info);
    row.appendChild(control);
    return row;
  }

  function renderToggle(key, setting) {
    const toggle = SS.createElement('label', { className: 'ss-toggle' });
    const input = SS.createElement('input', {
      attrs: { type: 'checkbox' },
    });
    input.checked = !!setting.value;
    input.addEventListener('change', () => {
      debouncedSave(key, input.checked, toggle.closest('.ss-setting-row'));
    });

    const slider = SS.createElement('span', { className: 'ss-toggle-slider' });
    toggle.appendChild(input);
    toggle.appendChild(slider);
    return toggle;
  }

  function renderNumberInput(key, setting) {
    const wrapper = SS.createElement('div', { className: 'ss-number-input' });
    const input = SS.createElement('input', {
      attrs: {
        type: 'number',
        value: String(setting.value),
        step: setting.type === 'float' ? '0.5' : '1',
      },
    });
    if (setting.min !== undefined) input.setAttribute('min', setting.min);
    if (setting.max !== undefined) input.setAttribute('max', setting.max);

    input.addEventListener('input', () => {
      const val = setting.type === 'float' ? parseFloat(input.value) : parseInt(input.value, 10);
      if (!isNaN(val)) {
        debouncedSave(key, val, wrapper.closest('.ss-setting-row'));
      }
    });

    wrapper.appendChild(input);

    if (setting.min !== undefined || setting.max !== undefined) {
      const range = SS.createElement('span', {
        className: 'ss-setting-range',
        textContent: `${setting.min ?? ''}–${setting.max ?? ''}`,
      });
      wrapper.appendChild(range);
    }

    return wrapper;
  }

  function renderTextInput(key, setting) {
    const input = SS.createElement('input', {
      attrs: { type: 'text', value: String(setting.value || '') },
    });
    input.addEventListener('input', () => {
      debouncedSave(key, input.value, input.closest('.ss-setting-row'));
    });
    return input;
  }

  // ==================== Endpoint Priority ====================

  async function renderEndpointPriorityCategory() {
    const section = SS.createElement('div', { className: 'ss-settings-category' });

    const header = SS.createElement('div', {
      className: 'ss-settings-cat-header',
      innerHTML: '<h2>Endpoint Priority</h2>',
    });
    section.appendChild(header);

    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });

    const desc = SS.createElement('div', {
      className: 'ss-setting-row ss-setting-hint',
      textContent: 'Set the priority order for stash-box endpoints. Higher priority endpoints are checked first for upstream changes. Disabled endpoints are excluded from all upstream analysis.',
    });
    body.appendChild(desc);

    try {
      const result = await apiCall('endpoint_priorities_get');
      const endpoints = result.endpoints || [];
      const disabledEndpoints = result.disabled || [];

      if (endpoints.length === 0 && disabledEndpoints.length === 0) {
        const emptyRow = SS.createElement('div', {
          className: 'ss-setting-row ss-setting-hint',
          textContent: 'No stash-box endpoints configured.',
        });
        body.appendChild(emptyRow);
        section.appendChild(body);
        return section;
      }

      // === Enabled section ===
      const enabledLabel = SS.createElement('div', {
        className: 'ss-setting-row ss-setting-hint',
        textContent: 'Enabled',
        attrs: { style: 'font-weight:600;margin-top:0.5rem;' },
      });
      body.appendChild(enabledLabel);

      const list = SS.createElement('div', { className: 'ss-priority-list' });
      const saveStatus = SS.createElement('span', { className: 'ss-setting-hint' });

      function renderEnabledList() {
        list.innerHTML = '';
        if (endpoints.length === 0) {
          const emptyHint = SS.createElement('div', {
            className: 'ss-setting-row ss-setting-hint',
            textContent: 'All endpoints are disabled.',
          });
          emptyHint.style.color = '#888';
          list.appendChild(emptyHint);
          return;
        }
        endpoints.forEach((ep, i) => {
          const row = SS.createElement('div', { className: 'ss-priority-row' });

          const rank = SS.createElement('span', {
            className: 'ss-priority-rank',
            textContent: `${i + 1}`,
          });

          const name = SS.createElement('span', {
            className: 'ss-priority-name',
            textContent: ep.name || ep.domain || ep.endpoint,
          });

          const actions = SS.createElement('div', { className: 'ss-priority-arrows' });

          const upBtn = SS.createElement('button', {
            className: 'ss-btn ss-btn-sm ss-priority-arrow',
            textContent: '\u25B2',
            attrs: { title: 'Move up', disabled: i === 0 ? 'true' : undefined },
          });
          upBtn.addEventListener('click', () => {
            if (i > 0) {
              [endpoints[i - 1], endpoints[i]] = [endpoints[i], endpoints[i - 1]];
              renderEnabledList();
              savePriorities();
            }
          });

          const downBtn = SS.createElement('button', {
            className: 'ss-btn ss-btn-sm ss-priority-arrow',
            textContent: '\u25BC',
            attrs: { title: 'Move down', disabled: i === endpoints.length - 1 ? 'true' : undefined },
          });
          downBtn.addEventListener('click', () => {
            if (i < endpoints.length - 1) {
              [endpoints[i], endpoints[i + 1]] = [endpoints[i + 1], endpoints[i]];
              renderEnabledList();
              savePriorities();
            }
          });

          const disableBtn = SS.createElement('button', {
            className: 'ss-btn ss-btn-sm',
            textContent: 'Disable',
            attrs: { title: 'Disable this endpoint' },
          });
          disableBtn.style.cssText = 'color:#999;border:1px solid #555;background:transparent;margin-left:0.5rem;';
          disableBtn.addEventListener('click', () => showDisableConfirmation(ep));

          actions.appendChild(upBtn);
          actions.appendChild(downBtn);
          actions.appendChild(disableBtn);
          row.appendChild(rank);
          row.appendChild(name);
          row.appendChild(actions);
          list.appendChild(row);
        });
      }

      let saveTimeout;
      async function savePriorities() {
        clearTimeout(saveTimeout);
        saveTimeout = setTimeout(async () => {
          try {
            await apiCall('endpoint_priorities_set', {
              endpoints: endpoints.map(ep => ep.endpoint),
            });
            saveStatus.textContent = 'Saved';
            saveStatus.style.color = '#22c55e';
            setTimeout(() => { saveStatus.textContent = ''; }, 2000);
          } catch (e) {
            saveStatus.textContent = `Error: ${e.message}`;
            saveStatus.style.color = '#ef4444';
          }
        }, 300);
      }

      async function showDisableConfirmation(ep) {
        const displayName = ep.name || ep.domain || ep.endpoint;
        const overlay = document.createElement('div');
        overlay.className = 'ss-modal-overlay';
        overlay.innerHTML = `
          <div class="ss-modal" style="max-width:420px;">
            <h3>Disable ${SS.escapeHtml(displayName)}</h3>
            <p style="margin:0.75rem 0;color:#aaa;">This endpoint will be excluded from all upstream analysis until re-enabled.</p>
            <p style="margin:0.75rem 0;color:#aaa;">Clear existing recommendations and snapshots from this endpoint?</p>
            <div style="display:flex;flex-direction:column;gap:0.5rem;margin-top:1rem;">
              <button class="ss-btn ss-btn-danger" id="ss-disable-clear">Disable & Clear Data</button>
              <button class="ss-btn ss-btn-secondary" id="ss-disable-keep">Disable & Keep Data</button>
              <button class="ss-btn" id="ss-disable-cancel" style="margin-top:0.25rem;">Cancel</button>
            </div>
          </div>
        `;
        document.body.appendChild(overlay);

        const handleDisable = async (clearRecs) => {
          overlay.querySelector('.ss-modal').innerHTML = '<div class="ss-loading-inline"><div class="ss-spinner"></div></div><p style="text-align:center;margin-top:0.5rem;">Disabling...</p>';
          try {
            await apiCall('endpoint_disable', { endpoint: ep.endpoint, clear_recommendations: clearRecs });
            // Move from enabled to disabled locally
            const idx = endpoints.findIndex(e => e.endpoint === ep.endpoint);
            if (idx !== -1) {
              disabledEndpoints.push(endpoints.splice(idx, 1)[0]);
            }
            overlay.remove();
            renderEnabledList();
            renderDisabledList();
          } catch (e) {
            overlay.remove();
            saveStatus.textContent = `Failed: ${e.message}`;
            saveStatus.style.color = '#ef4444';
          }
        };

        overlay.querySelector('#ss-disable-clear').addEventListener('click', () => handleDisable(true));
        overlay.querySelector('#ss-disable-keep').addEventListener('click', () => handleDisable(false));
        overlay.querySelector('#ss-disable-cancel').addEventListener('click', () => overlay.remove());
        overlay.addEventListener('click', (e) => { if (e.target === overlay) overlay.remove(); });
      }

      renderEnabledList();
      body.appendChild(list);
      body.appendChild(saveStatus);

      // === Disabled section ===
      const disabledLabel = SS.createElement('div', {
        className: 'ss-setting-row ss-setting-hint',
        textContent: 'Disabled',
        attrs: { style: 'font-weight:600;margin-top:1.5rem;' },
      });
      body.appendChild(disabledLabel);

      const disabledList = SS.createElement('div', { className: 'ss-priority-list ss-disabled-list' });

      function renderDisabledList() {
        disabledList.innerHTML = '';
        if (disabledEndpoints.length === 0) {
          const emptyHint = SS.createElement('div', {
            className: 'ss-setting-row ss-setting-hint',
            textContent: 'No disabled endpoints.',
          });
          emptyHint.style.color = '#888';
          disabledList.appendChild(emptyHint);
          return;
        }
        disabledEndpoints.forEach((ep) => {
          const row = SS.createElement('div', { className: 'ss-priority-row ss-priority-row-disabled' });

          const name = SS.createElement('span', {
            className: 'ss-priority-name',
            textContent: ep.name || ep.domain || ep.endpoint,
          });
          name.style.color = '#666';

          const enableBtn = SS.createElement('button', {
            className: 'ss-btn ss-btn-sm ss-btn-primary',
            textContent: 'Enable',
            attrs: { title: 'Re-enable this endpoint' },
          });
          enableBtn.addEventListener('click', async () => {
            enableBtn.disabled = true;
            enableBtn.textContent = 'Enabling...';
            try {
              await apiCall('endpoint_enable', { endpoint: ep.endpoint });
              // Move from disabled to enabled locally
              const idx = disabledEndpoints.findIndex(e => e.endpoint === ep.endpoint);
              if (idx !== -1) {
                endpoints.push(disabledEndpoints.splice(idx, 1)[0]);
              }
              renderEnabledList();
              renderDisabledList();
            } catch (e) {
              enableBtn.textContent = 'Failed';
              enableBtn.disabled = false;
            }
          });

          row.appendChild(name);
          row.appendChild(enableBtn);
          disabledList.appendChild(row);
        });
      }

      renderDisabledList();
      body.appendChild(disabledList);
    } catch (e) {
      const errorRow = SS.createElement('div', {
        className: 'ss-setting-row ss-setting-hint',
        textContent: `Failed to load endpoint priorities: ${e.message}`,
      });
      errorRow.style.color = '#ef4444';
      body.appendChild(errorRow);
    }

    section.appendChild(body);
    return section;
  }

  // ==================== Display Settings ====================

  async function renderDisplayCategory() {
    const section = SS.createElement('div', { className: 'ss-settings-category' });

    const header = SS.createElement('div', {
      className: 'ss-settings-cat-header',
      innerHTML: '<h2>Display</h2>',
    });
    section.appendChild(header);

    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });

    // Normalize Enum Display
    const row = SS.createElement('div', { className: 'ss-setting-row' });
    const info = SS.createElement('div', { className: 'ss-setting-info' });
    info.innerHTML = `
      <label class="ss-setting-label">Normalize Enum Display</label>
      <span class="ss-setting-desc">Show ALL_CAPS values as Title Case (e.g. BROWN → Brown)</span>
    `;

    const control = SS.createElement('div', { className: 'ss-setting-control' });
    const toggle = SS.createElement('label', { className: 'ss-toggle' });
    const input = SS.createElement('input', { attrs: { type: 'checkbox' } });

    try {
      const val = await apiCall('user_get_setting', { key: 'normalize_enum_display' });
      input.checked = val.value !== false;
    } catch (e) {
      console.error('[Stash Sense] Failed to load normalize_enum_display setting:', e);
      input.checked = true;
    }

    input.addEventListener('change', async () => {
      try {
        await apiCall('user_set_setting', { key: 'normalize_enum_display', value: input.checked });
        showSaveIndicator(row, 'Saved');
      } catch (e) {
        showSaveIndicator(row, 'Error', true);
        console.error('[Stash Sense] Failed to save display setting:', e);
      }
    });

    const slider = SS.createElement('span', { className: 'ss-toggle-slider' });
    toggle.appendChild(input);
    toggle.appendChild(slider);
    control.appendChild(toggle);
    row.appendChild(info);
    row.appendChild(control);
    body.appendChild(row);

    section.appendChild(body);
    return section;
  }

  // ==================== Upstream Sync Settings ====================

  async function renderUpstreamSyncCategory() {
    const section = SS.createElement('div', { className: 'ss-settings-category' });

    const header = SS.createElement('div', {
      className: 'ss-settings-cat-header',
      innerHTML: '<h2>Upstream Sync</h2>',
    });
    section.appendChild(header);

    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });

    const loadingRow = SS.createElement('div', {
      className: 'ss-setting-row ss-setting-hint',
      textContent: 'Loading stash-box endpoints...',
    });
    body.appendChild(loadingRow);
    section.appendChild(body);

    // Load endpoints asynchronously
    try {
      const [configResult, priorityResult] = await Promise.all([
        SS.stashQuery(`
          query { configuration { general { stashBoxes { endpoint name } } } }
        `),
        apiCall('endpoint_priorities_get'),
      ]);
      const allEndpoints = configResult?.configuration?.general?.stashBoxes || [];
      const disabledUrls = new Set((priorityResult.disabled || []).map(d => d.endpoint));
      const endpoints = allEndpoints.filter(ep => !disabledUrls.has(ep.endpoint));

      body.removeChild(loadingRow);

      if (allEndpoints.length === 0) {
        const emptyRow = SS.createElement('div', {
          className: 'ss-setting-row ss-setting-hint',
          textContent: 'No stash-box endpoints configured. Configure them in Stash Settings \u2192 Metadata Providers.',
        });
        body.appendChild(emptyRow);
      } else if (endpoints.length === 0) {
        const emptyRow = SS.createElement('div', {
          className: 'ss-setting-row ss-setting-hint',
          textContent: 'All endpoints are disabled. Enable endpoints in the Endpoint Priority section above.',
        });
        body.appendChild(emptyRow);
      } else {
        const helpRow = SS.createElement('div', {
          className: 'ss-setting-row ss-setting-hint',
          textContent: 'Configure which fields are monitored for upstream changes per endpoint. Disabled endpoints are hidden.',
        });
        body.appendChild(helpRow);

        for (const ep of endpoints) {
          body.appendChild(renderEndpointFieldConfig(ep));
        }
      }
    } catch (e) {
      loadingRow.textContent = `Could not load stash-box endpoints: ${e.message}`;
    }

    return section;
  }

  function renderEndpointFieldConfig(ep) {
    const displayName = ep.name || (() => { try { return new URL(ep.endpoint).hostname; } catch (_) { return ep.endpoint; } })();
    const row = SS.createElement('div', { className: 'ss-setting-row-vertical' });

    // Header row with name and toggle
    const headerRow = SS.createElement('div', { className: 'ss-setting-row-header' });

    const info = SS.createElement('div', { className: 'ss-setting-info' });
    info.innerHTML = `
      <label class="ss-setting-label">${displayName}</label>
      <span class="ss-setting-desc">${ep.endpoint}</span>
    `;
    headerRow.appendChild(info);

    const toggleBtn = SS.createElement('button', {
      className: 'ss-setting-reset',
      textContent: 'Show Fields',
    });
    headerRow.appendChild(toggleBtn);
    row.appendChild(headerRow);

    // Fields wrapper (hidden initially)
    const fieldsWrapper = SS.createElement('div', { className: 'ss-upstream-fields-wrapper' });
    fieldsWrapper.style.display = 'none';
    row.appendChild(fieldsWrapper);

    let fieldsLoaded = false;

    toggleBtn.addEventListener('click', async () => {
      const isHidden = fieldsWrapper.style.display === 'none';
      fieldsWrapper.style.display = isHidden ? 'block' : 'none';
      toggleBtn.textContent = isHidden ? 'Hide Fields' : 'Show Fields';

      if (isHidden && !fieldsLoaded) {
        fieldsLoaded = true;
        const loading = SS.createElement('div', {
          className: 'ss-setting-hint',
          textContent: 'Loading field config...',
        });
        fieldsWrapper.appendChild(loading);

        try {
          const fieldConfig = await apiCall('rec_get_field_config', { endpoint: ep.endpoint });
          loading.remove();

          const fieldsGrid = SS.createElement('div', {
            className: 'ss-upstream-fields-grid',
          });

          const sortedFields = Object.entries(fieldConfig.fields).sort(([, a], [, b]) => a.label.localeCompare(b.label));

          for (const [fieldName, config] of sortedFields) {
            const label = SS.createElement('label', { className: 'ss-upstream-field-label' });
            const cb = SS.createElement('input', { attrs: { type: 'checkbox' } });
            cb.dataset.field = fieldName;
            cb.checked = config.enabled;
            label.appendChild(cb);
            label.appendChild(document.createTextNode(' ' + config.label));
            fieldsGrid.appendChild(label);
          }
          fieldsWrapper.appendChild(fieldsGrid);

          // Save button
          const actionsDiv = SS.createElement('div', { className: 'ss-setting-control' });
          const saveBtn = SS.createElement('button', {
            className: 'ss-btn ss-btn-primary ss-btn-sm',
            textContent: 'Save Field Config',
          });
          const saveStatus = SS.createElement('span', { className: 'ss-setting-hint' });

          saveBtn.addEventListener('click', async () => {
            saveBtn.disabled = true;
            saveStatus.textContent = 'Saving...';
            const configs = {};
            fieldsGrid.querySelectorAll('input[type="checkbox"]').forEach(cb => {
              configs[cb.dataset.field] = cb.checked;
            });
            try {
              await apiCall('rec_set_field_config', { endpoint: ep.endpoint, field_configs: configs });
              saveStatus.textContent = 'Saved!';
              saveStatus.style.color = '#22c55e';
              setTimeout(() => { saveStatus.textContent = ''; saveStatus.style.color = ''; }, 2000);
            } catch (e) {
              saveStatus.textContent = `Error: ${e.message}`;
              saveStatus.style.color = '#ef4444';
            }
            saveBtn.disabled = false;
          });

          actionsDiv.appendChild(saveBtn);
          actionsDiv.appendChild(saveStatus);
          fieldsWrapper.appendChild(actionsDiv);

        } catch (e) {
          loading.textContent = `Error loading field config: ${e.message}`;
        }
      }
    });

    return row;
  }

  // ==================== Job Schedules ====================

  let scheduleTimeouts = {};

  function saveSchedule(type, enabled, intervalHours, row) {
    if (scheduleTimeouts[type]) {
      clearTimeout(scheduleTimeouts[type]);
    }
    scheduleTimeouts[type] = setTimeout(async () => {
      try {
        await apiCall('queue_update_schedule', {
          type,
          enabled,
          interval_hours: intervalHours,
        });
        showSaveIndicator(row, 'Saved');
      } catch (e) {
        showSaveIndicator(row, 'Error', true);
        console.error(`Failed to save schedule ${type}:`, e);
      }
    }, 500);
  }

  async function renderSchedulesCategory(container) {
    const section = SS.createElement('div', { className: 'ss-settings-category' });

    const header = SS.createElement('div', {
      className: 'ss-settings-cat-header',
      innerHTML: '<h2>Job Schedules</h2>',
    });
    section.appendChild(header);

    const body = SS.createElement('div', { className: 'ss-settings-cat-body' });

    const desc = SS.createElement('div', {
      className: 'ss-setting-row ss-setting-hint',
      textContent: 'Configure automatic job schedules. Jobs will run at the specified intervals.',
    });
    body.appendChild(desc);

    try {
      const [schedulesResult, typesResult] = await Promise.all([
        apiCall('queue_schedules'),
        apiCall('queue_types'),
      ]);

      const schedules = schedulesResult.schedules || [];
      const types = typesResult.types || [];

      if (schedules.length === 0) {
        const emptyRow = SS.createElement('div', {
          className: 'ss-setting-row ss-setting-hint',
          textContent: 'No schedules configured. They will be created automatically on next sidecar restart.',
        });
        body.appendChild(emptyRow);
        section.appendChild(body);
        container.appendChild(section);
        return;
      }

      for (const schedule of schedules) {
        const typeInfo = types.find(t => t.type_id === schedule.type);
        const displayName = typeInfo ? typeInfo.display_name : schedule.type;
        const description = typeInfo?.description || '';
        const allowedIntervals = typeInfo?.allowed_intervals || [];

        const row = SS.createElement('div', { className: 'ss-setting-row' });

        const info = SS.createElement('div', { className: 'ss-setting-info' });
        info.innerHTML = `
          <label class="ss-setting-label">${displayName}</label>
          <span class="ss-setting-desc">${description}</span>
        `;
        row.appendChild(info);

        const control = SS.createElement('div', { className: 'ss-setting-control' });

        // Enable toggle
        const toggle = SS.createElement('label', { className: 'ss-toggle' });
        const checkbox = SS.createElement('input', {
          attrs: { type: 'checkbox' },
        });
        checkbox.checked = !!schedule.enabled;
        const slider = SS.createElement('span', { className: 'ss-toggle-slider' });
        toggle.appendChild(checkbox);
        toggle.appendChild(slider);
        control.appendChild(toggle);

        // Interval select dropdown
        const select = SS.createElement('select', { className: 'ss-select' });
        const currentHours = schedule.interval_hours || 24;

        for (const interval of allowedIntervals) {
          const option = SS.createElement('option', {
            attrs: { value: String(interval.hours) },
            textContent: interval.label,
          });
          if (interval.hours === currentHours) {
            option.selected = true;
          }
          select.appendChild(option);
        }

        // If current value isn't in the allowed list, add it as a fallback
        if (allowedIntervals.length > 0 && !allowedIntervals.some(i => i.hours === currentHours)) {
          const fallback = SS.createElement('option', {
            attrs: { value: String(currentHours), selected: 'selected' },
            textContent: `Every ${currentHours} hours`,
          });
          select.insertBefore(fallback, select.firstChild);
        }

        select.disabled = !schedule.enabled;
        control.appendChild(select);

        // Auto-save on toggle change
        checkbox.addEventListener('change', () => {
          select.disabled = !checkbox.checked;
          saveSchedule(schedule.type, checkbox.checked, parseFloat(select.value), row);
        });

        // Auto-save on interval change
        select.addEventListener('change', () => {
          saveSchedule(schedule.type, checkbox.checked, parseFloat(select.value), row);
        });

        row.appendChild(control);
        body.appendChild(row);
      }
    } catch (e) {
      const errorRow = SS.createElement('div', {
        className: 'ss-setting-row ss-setting-hint',
        textContent: `Failed to load schedules: ${e.message}`,
      });
      errorRow.style.color = '#ef4444';
      body.appendChild(errorRow);
    }

    section.appendChild(body);
    container.appendChild(section);
  }

  // ==================== Save Logic ====================

  function debouncedSave(key, value, row) {
    if (saveTimeouts[key]) {
      clearTimeout(saveTimeouts[key]);
    }
    saveTimeouts[key] = setTimeout(async () => {
      try {
        await SettingsAPI.update(key, value);
        showSaveIndicator(row, 'Saved');
      } catch (e) {
        showSaveIndicator(row, 'Error', true);
        console.error(`Failed to save ${key}:`, e);
      }
    }, 500);
  }

  function showSaveIndicator(row, text, isError = false) {
    if (!row) return;
    // Remove any existing indicator
    const existing = row.querySelector('.ss-save-indicator');
    if (existing) existing.remove();

    const indicator = SS.createElement('span', {
      className: `ss-save-indicator ${isError ? 'ss-save-error' : 'ss-save-ok'}`,
      textContent: text,
    });
    row.appendChild(indicator);
    setTimeout(() => indicator.remove(), 2000);
  }

  // ==================== Plugin Page Integration ====================

  function injectSettingsTab() {
    const route = SS.getRoute();
    if (route.type !== 'plugin') return;

    // Wait for the recommendations module to create the dashboard
    const existing = document.getElementById('ss-recommendations');
    if (!existing) {
      // Recommendations not yet injected, wait
      return;
    }

    // Check if settings tab already exists
    if (document.getElementById('ss-settings')) return;

    const dashboard = existing;

    // Look for or create a top-level tab bar
    let tabBar = dashboard.querySelector('.ss-page-tabs');
    if (!tabBar) {
      const initialTab = SS.getTabFromUrl();

      // Create page-level tabs (Recommendations | Settings)
      tabBar = SS.createElement('div', { className: 'ss-page-tabs' });

      const recTab = SS.createElement('button', {
        className: `ss-page-tab ${initialTab === 'recommendations' ? 'active' : ''}`,
        textContent: 'Recommendations',
        attrs: { 'data-tab': 'recommendations' },
      });

      const settingsTab = SS.createElement('button', {
        className: `ss-page-tab ${initialTab === 'settings' ? 'active' : ''}`,
        textContent: 'Settings',
        attrs: { 'data-tab': 'settings' },
      });

      tabBar.appendChild(recTab);
      tabBar.appendChild(settingsTab);

      // Insert tab bar after the app header
      const appHeader = dashboard.querySelector('.ss-app-header');
      if (appHeader) {
        appHeader.after(tabBar);
      } else {
        dashboard.insertBefore(tabBar, dashboard.firstChild);
      }

      SS.applyHiddenPages(tabBar);

      // Create settings panel
      const settingsPanel = createSettingsContainer();
      settingsPanel.style.display = initialTab === 'settings' ? '' : 'none';
      dashboard.appendChild(settingsPanel);

      // Wrap content (skip app header) as the "recommendations" panel
      const recContent = SS.createElement('div', {
        className: 'ss-page-panel',
        attrs: { 'data-panel': 'recommendations' },
      });
      const children = Array.from(dashboard.children);
      for (const child of children) {
        if (child !== tabBar && child !== settingsPanel && !child.classList.contains('ss-app-header')) {
          recContent.appendChild(child);
        }
      }
      dashboard.insertBefore(recContent, settingsPanel);

      // Show/hide based on initial tab
      recContent.style.display = initialTab === 'recommendations' ? '' : 'none';

      // Lazy load settings if starting on that tab
      if (initialTab === 'settings' && !settingsPanel.dataset.loaded) {
        settingsPanel.dataset.loaded = 'true';
        renderSettings(settingsPanel);
      }

      // Tab switching
      tabBar.addEventListener('click', (e) => {
        const btn = e.target.closest('.ss-page-tab');
        if (!btn) return;

        const tabName = btn.dataset.tab;

        // Update active state
        tabBar.querySelectorAll('.ss-page-tab').forEach(t => t.classList.remove('active'));
        btn.classList.add('active');

        // Update URL
        SS.setTabInUrl(tabName);

        // Show/hide panels
        recContent.style.display = tabName === 'recommendations' ? '' : 'none';
        settingsPanel.style.display = tabName === 'settings' ? '' : 'none';

        // Lazy load settings on first view
        if (tabName === 'settings' && !settingsPanel.dataset.loaded) {
          settingsPanel.dataset.loaded = 'true';
          renderSettings(settingsPanel);
        }
      });
    }
  }

  // ==================== Initialization ====================

  function cleanup() {
    const settings = document.getElementById('ss-settings');
    if (settings) settings.remove();

    // Clear pending save timeouts
    for (const key of Object.keys(saveTimeouts)) {
      clearTimeout(saveTimeouts[key]);
    }
    saveTimeouts = {};

    for (const key of Object.keys(scheduleTimeouts)) {
      clearTimeout(scheduleTimeouts[key]);
    }
    scheduleTimeouts = {};

    settingsData = null;
    systemInfo = null;
  }

  function init() {
    // Try to inject after recommendations module
    const tryInject = () => {
      if (SS.getRoute().type === 'plugin') {
        setTimeout(injectSettingsTab, 600);
      }
    };

    tryInject();

    SS.onNavigate((route) => {
      if (route.type === 'plugin') {
        setTimeout(injectSettingsTab, 600);
      }
    });

    // Clean up when leaving plugin page
    SS.onLeavePlugin(cleanup);

    console.log(`[${SS.PLUGIN_NAME}] Settings module loaded`);
  }

  // Export
  window.StashSenseSettings = {
    API: SettingsAPI,
    refresh: () => {
      const container = document.getElementById('ss-settings');
      if (container) renderSettings(container);
    },
    init,
  };

  init();
})();
