const cfg = window.ECHOLENS_CONFIG || {
  isGitHubPages: false,
  dispatchUrl: '/api/dispatch',
  statusUrl: '/api/status',
  pagesBase: window.location.origin,
  pollIntervalMs: 1000,
  maxPollTries: 90,
};

let activeBundle = {
  insights: null,
  suggestions: null,
  codemap: null,
};

let activeRawTab = 'insights';
let activeScope = 'all';
let threeState = null;

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function toOwnerRepo(url) {
  const u = url.trim().replace(/\.git$/, '').replace(/\/$/, '');
  const m = u.match(/^https:\/\/github\.com\/([^/]+)\/([^/]+)$/i);
  return m ? { owner: m[1], repo: m[2] } : null;
}

function setStatus(text, meta = '') {
  document.getElementById('status-text').textContent = text;
  document.getElementById('repo-meta').textContent = meta;
}

function switchTab(tabName) {
  document.querySelectorAll('.nav-tab').forEach((btn) => {
    btn.classList.toggle('is-active', btn.dataset.tab === tabName);
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.hidden = panel.id !== `tab-${tabName}`;
  });
  if (tabName === 'codemap' && threeState) {
    setTimeout(() => threeState.resize(), 40);
  }
}

document.querySelectorAll('.nav-tab').forEach((btn) => {
  btn.addEventListener('click', () => switchTab(btn.dataset.tab));
});

// Show "Analyze Workspace" shortcut only in local Express preview
const localBtn = document.getElementById('analyze-local-btn');
if (!cfg.isGitHubPages && localBtn) {
  localBtn.hidden = false;
  localBtn.addEventListener('click', async () => {
    setStatus('Analyzing current local workspace...');
    localBtn.disabled = true;
    try {
      const resp = await fetch('/api/analyze-workspace');
      if (!resp.ok) throw new Error(await resp.text());
      const data = await resp.json();
      loadBundles(data.insights, data.suggestions, data.codemapBundle);
      setStatus('Workspace analysis complete.', `${data.insights.repo.owner}/${data.insights.repo.name}`);
    } catch (err) {
      setStatus(`Error: ${err.message}`);
    } finally {
      localBtn.disabled = false;
    }
  });
}

async function fetchJsonWithPolling(url, tries = cfg.maxPollTries, intervalMs = cfg.pollIntervalMs) {
  for (let i = 0; i < tries; i++) {
    const sep = url.includes('?') ? '&' : '?';
    const targetUrl = cfg.isGitHubPages ? `${url}${sep}t=${Date.now()}` : url;
    const res = await fetch(targetUrl, { cache: 'no-store' });
    if (res.ok) return res.json();
    if (res.status >= 500) {
      const errBody = await res.json().catch(() => ({}));
      throw new Error(errBody.error || `Server error (${res.status})`);
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
  throw new Error('Timed out waiting for analysis artifacts');
}

async function pollUntilReady(owner, repo, dispatchedAt, requestId) {
  const since = dispatchedAt || new Date(Date.now() - 5000).toISOString();
  let runId = '';
  for (let i = 0; i < cfg.maxPollTries; i++) {
    try {
      const params = new URLSearchParams({
        owner,
        repo,
        dispatched_at: since,
      });
      if (requestId) params.set('request_id', requestId);
      if (runId) params.set('run_id', runId);

      const stRes = await fetch(`${cfg.statusUrl}?${params.toString()}`, { cache: 'no-store' });
      if (stRes.ok) {
        const st = await stRes.json();
        if (st.run_id) runId = String(st.run_id);
        if (st.step_label) setStatus(st.step_label, `${owner}/${repo}`);
        if (st.status === 'error') {
          throw new Error(st.error || 'Repository analysis failed');
        }
        if (st.status === 'completed') {
          break;
        }
      }
    } catch (err) {
      if (err.message && err.message !== 'Failed to fetch') throw err;
    }
    await new Promise((r) => setTimeout(r, cfg.pollIntervalMs));
  }

  setStatus('Waiting for GitHub Pages deployment...', `${owner}/${repo}`);
  const base = `${cfg.pagesBase}/insights/${owner}/${repo}`;
  const artifactTries = cfg.isGitHubPages ? 45 : 15;
  const [insights, suggestions, codemap] = await Promise.all([
    fetchJsonWithPolling(`${base}.json`, artifactTries, cfg.pollIntervalMs),
    fetchJsonWithPolling(`${base}-suggestions.json`, artifactTries, cfg.pollIntervalMs),
    fetchJsonWithPolling(`${base}-codemap.json`, artifactTries, cfg.pollIntervalMs),
  ]);
  return { insights, suggestions, codemap };
}

document.getElementById('analyze-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const input = document.getElementById('repo-url').value.trim();
  const parsed = toOwnerRepo(input);
  if (!parsed) {
    setStatus('Please enter a valid public GitHub repository URL: https://github.com/owner/repo.git');
    return;
  }

  const submitBtn = document.getElementById('analyze-submit');
  submitBtn.disabled = true;
  setStatus('Dispatching analysis workflow...', `${parsed.owner}/${parsed.repo}`);

  try {
    const resp = await fetch(cfg.dispatchUrl, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ repo_url: input }),
    });
    if (!resp.ok) throw new Error(await resp.text());
    const dispatchInfo = await resp.json();

    if (dispatchInfo.status === 'cached') {
      setStatus('Loading cached insights...', `${parsed.owner}/${parsed.repo}`);
      const base = `${cfg.pagesBase}/insights/${parsed.owner}/${parsed.repo}`;
      const [insights, suggestions, codemap] = await Promise.all([
        fetchJsonWithPolling(`${base}.json`, 5, 500),
        fetchJsonWithPolling(`${base}-suggestions.json`, 5, 500),
        fetchJsonWithPolling(`${base}-codemap.json`, 5, 500),
      ]);
      loadBundles(insights, suggestions, codemap);
      setStatus('Loaded cached analysis.', `${parsed.owner}/${parsed.repo} · ${insights.repo?.head_sha?.slice(0, 7) || ''}`);
    } else {
      setStatus('Analysis queued. Tracking progress...', `${parsed.owner}/${parsed.repo}`);
      const { insights, suggestions, codemap } = await pollUntilReady(
        parsed.owner,
        parsed.repo,
        dispatchInfo.dispatched_at,
        dispatchInfo.request_id
      );
      loadBundles(insights, suggestions, codemap);
      setStatus('Analysis complete.', `${parsed.owner}/${parsed.repo} · ${insights.repo?.head_sha?.slice(0, 7) || ''}`);
    }
  } catch (err) {
    setStatus(`Error: ${err.message}`, `${parsed.owner}/${parsed.repo}`);
  } finally {
    submitBtn.disabled = false;
  }
});

function loadBundles(insights, suggestions, codemap) {
  activeBundle = { insights, suggestions, codemap };
  document.getElementById('empty-state').hidden = true;
  renderOverview(insights);
  renderCodeMap(codemap);
  renderEvolution(codemap);
  renderRefactorAndSuggestions(insights, suggestions);
  renderJsonTab();
  switchTab('overview');
}

function statusClass(val) {
  const v = String(val || '').toLowerCase();
  if (v === 'healthy' || v === 'low' || v === 'decreasing') return 'state-ok';
  if (v === 'critical' || v === 'high' || v === 'increasing') return 'state-err';
  return 'state-warn';
}

function renderOverview(data) {
  const ai = data.ai || {};
  const banner = document.getElementById('ai-banner');
  if (ai.status === 'missing_api_key') {
    banner.hidden = false;
    banner.className = 'ai-banner is-warn';
    banner.textContent = ai.error_message || 'GEMINI_API_KEY is not configured. Showing deterministic Stage 1 metrics.';
  } else if (ai.status === 'error') {
    banner.hidden = false;
    banner.className = 'ai-banner is-error';
    banner.textContent = ai.error_message || 'AI synthesis encountered an error.';
  } else {
    banner.hidden = true;
  }

  const m = data.metrics || {};
  const tce = data.test_coevolution || {};
  const kpis = [
    { label: 'Analyzed Files', value: m.total_files ?? 0, sub: `${(m.total_loc ?? 0).toLocaleString()} lines` },
    { label: 'Commit History', value: m.total_commits ?? 0, sub: 'Parsed commits' },
    { label: 'Maintainability', value: Math.round(m.maintainability_index ?? 0), sub: '0–100 index' },
    { label: 'Avg Complexity', value: Number(m.average_complexity ?? 0).toFixed(2), sub: `Quality ${m.code_quality_score ?? 0}/100` },
    { label: 'Test Co-Evolution', value: `${tce.commits_with_tests_pct ?? 0}%`, sub: `${tce.test_file_count ?? 0} test files` },
    { label: 'Knowledge Silos', value: (data.bus_factor || []).filter((b) => b.is_silo).length, sub: `${(data.temporal_coupling || []).length} co-change pairs` },
  ];

  document.getElementById('kpi-strip').innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-cell">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value">${esc(k.value)}</div>
        <div class="kpi-sub">${esc(k.sub)}</div>
      </div>`
    )
    .join('');

  const modelMeta = ai.models_used
    ? `${ai.provider || 'gemini'} · ${ai.models_used.storytellingAndSummary} / ${ai.models_used.refactorAndArchitecture}`
    : '';
  document.getElementById('ai-model-meta').textContent = modelMeta;
  document.getElementById('executive-summary').textContent =
    ai.executive_summary ||
    `Analyzed ${m.total_files ?? 0} files across ${m.total_commits ?? 0} commits with an average complexity of ${Number(m.average_complexity ?? 0).toFixed(2)} and maintainability index of ${Math.round(m.maintainability_index ?? 0)}.`;

  const onboardingEl = document.getElementById('onboarding-list');
  const steps = ai.onboarding_guide || [];
  onboardingEl.innerHTML = steps.length
    ? steps
        .map(
          (s) =>
            `<li><code>${esc(s.file_path)}</code> — <strong>${esc(s.role)}</strong>: ${esc(s.reason)}</li>`
        )
        .join('')
    : '<li class="muted">Configure GEMINI_API_KEY in secrets to generate an AI-guided reading tour.</li>';

  document.querySelector('#subsystem-table tbody').innerHTML = (data.subsystem_health || [])
    .map(
      (s) => `
      <tr>
        <td class="mono-path">${esc(s.name)}</td>
        <td><span class="state-text ${statusClass(s.status)}">${esc(s.status)}</span></td>
        <td>${esc(s.complexity_trend)}</td>
        <td class="num">${Math.round(s.score ?? 0)}</td>
        <td>${esc((s.issues || []).join('; ') || 'Nominal')}</td>
      </tr>`
    )
    .join('');

  document.querySelector('#alerts-table tbody').innerHTML = (data.refactor_alerts || []).length
    ? data.refactor_alerts
        .map(
          (a) => `
        <tr>
          <td class="mono-path">${esc(a.file_path)}</td>
          <td><span class="state-text ${statusClass(a.severity)}">${esc(a.severity)}</span></td>
          <td>${esc(a.reason)}</td>
          <td>${esc(a.suggested_action)}</td>
        </tr>`
        )
        .join('')
    : '<tr><td colspan="4" class="muted">No high-priority refactor alerts detected.</td></tr>';

  document.querySelector('#danger-table tbody').innerHTML = (data.danger_zone || [])
    .map(
      (d) => `
      <tr>
        <td class="mono-path">${esc(d.file_path)}</td>
        <td class="num">${esc(d.churn)}</td>
        <td class="num">${esc(d.complexity)}</td>
        <td class="num">${esc(d.lines)}</td>
        <td class="num">${Number(d.hotspot_score ?? 0).toFixed(2)}</td>
      </tr>`
    )
    .join('');

  document.querySelector('#bus-factor-table tbody').innerHTML = (data.bus_factor || []).length
    ? data.bus_factor
        .map(
          (b) => `
        <tr>
          <td class="mono-path">${esc(b.file_path)}</td>
          <td>${esc(b.primary_author)}</td>
          <td class="num">${esc(b.author_count)}</td>
          <td class="num"><span class="state-text ${b.is_silo ? 'state-warn' : 'state-ok'}">${esc(b.primary_share_pct)}%</span></td>
        </tr>`
        )
        .join('')
    : '<tr><td colspan="4" class="muted">No multi-commit contributor concentration data available.</td></tr>';

  document.querySelector('#coupling-table tbody').innerHTML = (data.temporal_coupling || []).length
    ? data.temporal_coupling
        .map(
          (c) => `
        <tr>
          <td class="mono-path">${esc(c.file_a)}</td>
          <td class="mono-path">${esc(c.file_b)}</td>
          <td class="num">${esc(c.co_change_count)}</td>
          <td class="num">${Math.round((c.confidence ?? 0) * 100)}%</td>
        </tr>`
        )
        .join('')
    : '<tr><td colspan="4" class="muted">No frequent co-change coupling pairs detected.</td></tr>';
}

function renderCodeMap(codemapBundle) {
  const map = codemapBundle?.codemap || { nodes: [], links: [], metadata: {} };
  const container = document.getElementById('codemap-canvas');
  container.innerHTML = '';

  const meta = map.metadata || {};
  document.getElementById('codemap-stats').innerHTML = `
    <div>Modules: <strong>${esc(meta.total_modules ?? map.nodes.length)}</strong></div>
    <div>Dependencies: <strong>${esc(meta.total_dependencies ?? map.links.length)}</strong></div>
    <div>Avg Dependencies: <strong>${esc(meta.avg_dependencies ?? 0)}</strong></div>
  `;

  if (typeof THREE === 'undefined' || map.nodes.length === 0) {
    container.innerHTML = '<p class="muted" style="padding:20px;">No modules available to render 3D map.</p>';
    return;
  }

  const width = container.clientWidth || 720;
  const height = container.clientHeight || 540;
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(65, width / height, 0.1, 1000);
  camera.position.z = 44;

  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setSize(width, height);
  container.appendChild(renderer.domElement);

  scene.add(new THREE.AmbientLight(0xffffff, 0.65));
  const dirLight = new THREE.DirectionalLight(0xffffff, 0.85);
  dirLight.position.set(16, 22, 24);
  scene.add(dirLight);

  const group = new THREE.Group();
  scene.add(group);

  map.nodes.forEach((node) => {
    const colorHex = node.health_score >= 80 ? 0x22c55e : node.health_score >= 60 ? 0xf59e0b : 0xef4444;
    const mesh = new THREE.Mesh(
      new THREE.SphereGeometry(node.size || 1, 18, 18),
      new THREE.MeshPhongMaterial({ color: colorHex })
    );
    mesh.position.set(node.x, node.y, node.z);
    mesh.userData = node;
    group.add(mesh);
  });

  (map.links || []).forEach((link) => {
    const start = map.nodes[link.source];
    const end = map.nodes[link.target];
    if (!start || !end) return;
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(start.x, start.y, start.z),
      new THREE.Vector3(end.x, end.y, end.z),
    ]);
    const line = new THREE.Line(
      geo,
      new THREE.LineBasicMaterial({ color: 0x64748b, opacity: 0.45, transparent: true })
    );
    group.add(line);
  });

  let controls = null;
  if (typeof THREE.OrbitControls === 'function') {
    controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
  }

  let tooltip = document.querySelector('.codemap-tooltip');
  if (!tooltip) {
    tooltip = document.createElement('div');
    tooltip.className = 'codemap-tooltip';
    tooltip.hidden = true;
    document.body.appendChild(tooltip);
  }

  const raycaster = new THREE.Raycaster();
  const mouse = new THREE.Vector2();
  const showModuleDetails = (node) => {
    document.getElementById('codemap-selected').innerHTML = `
      <div class="mono-path">${esc(node.name)}</div>
      <div>Health Score: <strong>${Math.round(node.health_score)}/100</strong></div>
      <div>Relative Size: <strong>${esc(node.size)}</strong></div>
      <div>Issues: <strong>${esc((node.issues || []).join(', ') || 'None')}</strong></div>
    `;
  };

  renderer.domElement.addEventListener('mousemove', (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(group.children.filter((c) => c.type === 'Mesh'));
    if (hits.length > 0 && hits[0].object.userData?.name) {
      const n = hits[0].object.userData;
      tooltip.hidden = false;
      tooltip.style.left = `${ev.clientX + 12}px`;
      tooltip.style.top = `${ev.clientY + 12}px`;
      tooltip.innerHTML = `<strong>${esc(n.name)}</strong><br/>Health: ${Math.round(n.health_score)}/100`;
    } else {
      tooltip.hidden = true;
    }
  });

  renderer.domElement.addEventListener('click', (ev) => {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(group.children.filter((c) => c.type === 'Mesh'));
    if (hits.length > 0 && hits[0].object.userData?.name) {
      showModuleDetails(hits[0].object.userData);
    }
  });

  renderer.domElement.addEventListener('mouseleave', () => {
    tooltip.hidden = true;
  });

  const animate = () => {
    requestAnimationFrame(animate);
    if (controls) controls.update();
    group.rotation.y += 0.0012;
    renderer.render(scene, camera);
  };
  animate();

  threeState = {
    resize() {
      const w = container.clientWidth || 720;
      const h = container.clientHeight || 540;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    },
  };
}

function renderEvolution(codemapBundle) {
  const timeline = codemapBundle?.evolution_timeline || [];
  const chartEl = document.getElementById('timeline-chart');
  chartEl.innerHTML = '';

  if (typeof d3 !== 'undefined' && timeline.length > 0) {
    const items = [...timeline].reverse().slice(-30);
    const width = Math.max(640, items.length * 24);
    const height = 200;
    const pad = { top: 16, right: 16, bottom: 28, left: 42 };
    const maxChurn = d3.max(items, (d) => d.insertions + d.deletions) || 10;

    const x = d3
      .scaleBand()
      .domain(items.map((d, i) => `${d.sha}-${i}`))
      .range([pad.left, width - pad.right])
      .padding(0.25);

    const y = d3.scaleLinear().domain([0, maxChurn]).nice().range([height - pad.bottom, pad.top]);

    const svg = d3.select(chartEl).append('svg').attr('width', width).attr('height', height);
    svg
      .append('g')
      .attr('transform', `translate(${pad.left},0)`)
      .call(d3.axisLeft(y).ticks(4))
      .attr('color', '#94a3b8');

    svg
      .selectAll('rect')
      .data(items)
      .enter()
      .append('rect')
      .attr('x', (d, i) => x(`${d.sha}-${i}`))
      .attr('y', (d) => y(d.insertions + d.deletions))
      .attr('width', x.bandwidth())
      .attr('height', (d) => Math.max(2, height - pad.bottom - y(d.insertions + d.deletions)))
      .attr('fill', (d) => (d.complexity_delta > 0.5 ? '#f59e0b' : '#38bdf8'))
      .append('title')
      .text((d) => `${d.sha} (${d.date.slice(0, 10)})\n${d.message}\n+${d.insertions}/-${d.deletions}`);
  } else {
    chartEl.innerHTML = '<p class="muted">No commit timeline data available.</p>';
  }

  const phasesEl = document.getElementById('evolution-phases');
  const phases = codemapBundle?.evolution_phases || [];
  phasesEl.innerHTML = phases.length
    ? phases
        .map(
          (p) => `
      <div class="list-item">
        <div class="list-item-title">${esc(p.phase)}</div>
        <div class="list-item-meta">${esc(p.timeframe)} · ${esc((p.key_areas || []).join(', '))}</div>
        <div>${esc(p.summary)}</div>
      </div>`
        )
        .join('')
    : '<p class="muted">AI evolution phases appear when GEMINI_API_KEY is configured.</p>';

  const storiesEl = document.getElementById('commit-stories');
  const stories = codemapBundle?.commit_stories || [];
  storiesEl.innerHTML = stories.length
    ? stories
        .map(
          (s) => `
      <div class="list-item">
        <div class="list-item-title">${esc(s.title)}</div>
        <div class="list-item-meta">${esc(s.sha)} · Risk: ${esc(s.risk_level)} · ${esc((s.affected_components || []).join(', '))}</div>
        <div><strong>Purpose:</strong> ${esc(s.purpose)}</div>
        <div><strong>Impact:</strong> ${esc(s.impact)}</div>
      </div>`
        )
        .join('')
    : '<p class="muted">AI commit storytelling appears when GEMINI_API_KEY is configured.</p>';
}

function renderRefactorAndSuggestions(insights, suggestions) {
  const guidesEl = document.getElementById('refactor-guides-list');
  const guides = insights?.ai?.refactor_guides || [];
  guidesEl.innerHTML = guides.length
    ? guides
        .map(
          (g) => `
      <div class="list-item">
        <div class="list-item-title">${esc(g.recommended_pattern)} — <span class="mono-path">${esc(g.file_path)}</span></div>
        <div class="list-item-meta">Severity: ${esc(g.severity)} · Effort: ${esc(g.estimated_effort)} · Smells: ${esc((g.code_smells || []).join(', '))}</div>
        <div>${esc(g.expected_impact)}</div>
        <ul>${(g.concrete_steps || []).map((st) => `<li>${esc(st)}</li>`).join('')}</ul>
      </div>`
        )
        .join('')
    : '<p class="muted">AI-generated deep refactor guides appear when GEMINI_API_KEY is configured.</p>';

  const drawSuggestions = () => {
    const query = document.getElementById('suggestions-search').value.trim().toLowerCase();
    const listEl = document.getElementById('suggestions-list');
    const all = [
      ...(suggestions?.project_scope || []),
      ...(suggestions?.subsystem_scope || []),
      ...(suggestions?.file_scope || []),
      ...(suggestions?.pattern_scope || []),
    ];

    const filtered = all.filter((s) => {
      if (activeScope !== 'all' && s.scope !== activeScope) return false;
      if (!query) return true;
      return JSON.stringify(s).toLowerCase().includes(query);
    });

    listEl.innerHTML = filtered.length
      ? filtered
          .map(
            (s, idx) => `
        <div class="suggestion-row" data-idx="${idx}">
          <div>
            <h3>${esc(s.title)}</h3>
            <p>${esc(s.description)}</p>
            <div class="list-item-meta">${esc(s.scope)} · Priority: ${esc(s.priority)} · ROI: ${esc(s.estimated_roi)} · Effort: ${esc(s.estimated_effort)}</div>
          </div>
          <button type="button" class="btn-secondary">Inspect</button>
        </div>`
          )
          .join('')
      : '<p class="muted">No suggestions match the current filter.</p>';

    listEl.querySelectorAll('.suggestion-row').forEach((row) => {
      row.addEventListener('click', () => {
        const item = filtered[Number(row.dataset.idx)];
        if (item) openSuggestionModal(item);
      });
    });
  };

  document.querySelectorAll('#scope-filter .seg-btn').forEach((btn) => {
    btn.onclick = () => {
      activeScope = btn.dataset.scope;
      document.querySelectorAll('#scope-filter .seg-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
      drawSuggestions();
    };
  });
  document.getElementById('suggestions-search').oninput = drawSuggestions;
  drawSuggestions();
}

function openSuggestionModal(item) {
  const overlay = document.createElement('div');
  overlay.className = 'modal';
  overlay.innerHTML = `
    <div class="modal-content" role="dialog" aria-modal="true">
      <div class="modal-header">
        <h3>${esc(item.title)}</h3>
        <button type="button" class="btn-secondary modal-close">Close</button>
      </div>
      <div class="modal-body">
        <div class="list-item-meta">${esc(item.scope)} · Priority: ${esc(item.priority)} · Confidence: ${esc(item.confidence_score)} · ROI: ${esc(item.estimated_roi)} · Horizon: ${esc(item.horizon)}</div>
        <p>${esc(item.description)}</p>
        ${(item.locations || []).length ? `<div><strong>Locations:</strong> ${(item.locations || []).map((l) => `<code>${esc(l.file_path)}</code>`).join(', ')}</div>` : ''}
        <div><strong>Actions:</strong><ul>${(item.actions || []).map((a) => `<li>${esc(a)}</li>`).join('')}</ul></div>
        <div><strong>Rationale:</strong><ul>${(item.rationale || []).map((r) => `<li>${esc(r)}</li>`).join('')}</ul></div>
      </div>
    </div>
  `;
  const close = () => overlay.remove();
  overlay.querySelector('.modal-close').addEventListener('click', close);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) close();
  });
  document.body.appendChild(overlay);
}

// --- JSON Tree Inspector ---
function createJsonNode(key, value, root = false) {
  const node = document.createElement('div');
  node.className = 'json-node';
  const type = value === null ? 'null' : Array.isArray(value) ? 'array' : typeof value;
  const hasChildren = type === 'object' || type === 'array';
  const children = document.createElement('div');
  children.className = 'json-children';
  children.hidden = !root;

  if (hasChildren) {
    const toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'toggle';
    toggle.textContent = root ? '−' : '+';
    toggle.addEventListener('click', () => {
      const open = children.hidden;
      children.hidden = !open;
      toggle.textContent = open ? '−' : '+';
    });
    node.appendChild(toggle);
  }

  const keyEl = document.createElement('span');
  keyEl.className = 'json-key';
  keyEl.textContent = key !== null ? key : type === 'array' ? '[ ]' : '{ }';
  node.appendChild(keyEl);

  if (!hasChildren) {
    const delim = document.createElement('span');
    delim.className = 'json-delim';
    delim.textContent = key !== null ? ': ' : '';
    node.appendChild(delim);

    const valEl = document.createElement('span');
    valEl.className = `json-value ${type}`;
    valEl.textContent = typeof value === 'string' ? `"${value}"` : String(value);
    node.appendChild(valEl);
  } else {
    const entries = Array.isArray(value) ? value.map((v, i) => [String(i), v]) : Object.entries(value);
    entries.forEach(([k, v]) => children.appendChild(createJsonNode(k, v, false)));
    node.appendChild(children);
  }

  return node;
}

function renderJsonTab() {
  const data = activeBundle[activeRawTab];
  const treeEl = document.getElementById('json-tree');
  const rawEl = document.getElementById('json-raw');
  treeEl.innerHTML = '';
  if (!data) {
    rawEl.textContent = '';
    return;
  }
  treeEl.appendChild(createJsonNode(null, data, true));
  rawEl.textContent = JSON.stringify(data, null, 2);
}

document.querySelectorAll('#json-bundle-switch .seg-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeRawTab = btn.dataset.bundle;
    document.querySelectorAll('#json-bundle-switch .seg-btn').forEach((b) => b.classList.toggle('is-active', b === btn));
    renderJsonTab();
  });
});

document.getElementById('json-toggle-raw').addEventListener('click', (e) => {
  const btn = e.currentTarget;
  const showRaw = btn.getAttribute('aria-pressed') !== 'true';
  btn.setAttribute('aria-pressed', String(showRaw));
  document.getElementById('json-raw').hidden = !showRaw;
  document.getElementById('json-tree').hidden = showRaw;
});

document.getElementById('json-copy').addEventListener('click', () => {
  const txt = document.getElementById('json-raw').textContent;
  if (txt) navigator.clipboard.writeText(txt);
});

document.getElementById('json-search').addEventListener('input', (e) => {
  const q = e.target.value.trim().toLowerCase();
  const nodes = document.querySelectorAll('#json-tree .json-node');
  nodes.forEach((n) => n.classList.remove('highlight'));
  if (!q) return;
  nodes.forEach((n) => {
    if (n.textContent.toLowerCase().includes(q)) {
      n.classList.add('highlight');
      const childBox = n.querySelector(':scope > .json-children');
      if (childBox && childBox.hidden) {
        const toggle = n.querySelector(':scope > .toggle');
        if (toggle) toggle.click();
      }
    }
  });
});
