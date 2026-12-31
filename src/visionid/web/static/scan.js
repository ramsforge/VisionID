(() => {
  const ctx = window.VISIONID_SCAN_CTX;
  const newSessionForm = document.getElementById('newSessionForm');
  const sessionSelect = document.getElementById('sessionSelect');
  const toggleBtn = document.getElementById('toggleScanBtn');
  const flipBtn = document.getElementById('flipScanCamBtn');
  const scanVideo = document.getElementById('scanVideo');
  const reticleBox = document.getElementById('reticleBox');
  const reticleSweep = document.getElementById('reticleSweep');
  const reticleIdle = document.getElementById('reticleIdle');
  const overlay = document.getElementById('scanOverlay');
  const overlayTitle = document.getElementById('overlayTitle');
  const overlaySub = document.getElementById('overlaySub');
  const scanErr = document.getElementById('scanErr');
  const presentCounter = document.getElementById('presentCounter');
  const mobileRosterBadge = document.getElementById('mobileRosterBadge');
  const openDrawerBtn = document.getElementById('openRosterDrawerBtn');
  const closeDrawerBtn = document.getElementById('closeRosterDrawerBtn');
  const drawer = document.getElementById('mobileRosterDrawer');
  const searchDesktop = document.getElementById('rosterSearchDesktop');
  const searchMobile = document.getElementById('rosterSearchMobile');

  let stream = null;
  let facingMode = 'user';
  let scanning = false;
  let ws = null;
  let wsReady = false;
  let wsFallbackTimer = null;
  let loopTimer = null;
  let inFlight = false;
  let inFlightSince = 0;
  let useHttpFallback = false;

  const scanCanvas = document.createElement('canvas');
  const scanCtx = scanCanvas.getContext('2d');

  function updateCounters(present, total) {
    if (presentCounter) presentCounter.textContent = `${present} / ${total} Present`;
    if (mobileRosterBadge) mobileRosterBadge.textContent = `${present}/${total}`;
  }
  updateCounters(ctx.initialPresent, ctx.totalCount);

  function playChime() {
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      const ac = new AudioCtx();
      const osc = ac.createOscillator();
      const gain = ac.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(660, ac.currentTime);
      osc.frequency.exponentialRampToValueAtTime(880, ac.currentTime + 0.12);
      gain.gain.setValueAtTime(0.08, ac.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.001, ac.currentTime + 0.2);
      osc.connect(gain);
      gain.connect(ac.destination);
      osc.start();
      osc.stop(ac.currentTime + 0.21);
    } catch (_) {}
  }

  if (openDrawerBtn && drawer) {
    openDrawerBtn.onclick = () => drawer.classList.remove('hidden');
  }
  if (closeDrawerBtn && drawer) {
    closeDrawerBtn.onclick = () => drawer.classList.add('hidden');
  }
  if (drawer) {
    drawer.onclick = (e) => { if (e.target === drawer) drawer.classList.add('hidden'); };
  }

  function applyRosterFilter(q) {
    const query = (q || '').trim().toLowerCase();
    document.querySelectorAll('#rosterListDesktop .list-row, #rosterListMobile .list-row').forEach((row) => {
      const hay = row.getAttribute('data-search') || '';
      row.classList.toggle('hidden', Boolean(query) && !hay.includes(query));
    });
  }
  if (searchDesktop) searchDesktop.oninput = () => applyRosterFilter(searchDesktop.value);
  if (searchMobile) searchMobile.oninput = () => applyRosterFilter(searchMobile.value);

  if (newSessionForm) {
    newSessionForm.onsubmit = async (e) => {
      e.preventDefault();
      const res = await fetch(`/api/classes/${ctx.classId}/sessions`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json', 'X-CSRF-Token': getCsrfToken()},
        body: JSON.stringify({
          session_date: document.getElementById('session_date').value,
          title: document.getElementById('session_title').value,
        }),
      });
      if (res.ok) {
        const created = await res.json();
        window.location.href = `/classes/${ctx.classId}/attendance?session_id=${created.id}`;
      }
    };
  }

  if (sessionSelect) {
    sessionSelect.onchange = () => {
      window.location.href = `/classes/${ctx.classId}/attendance?session_id=${sessionSelect.value}`;
    };
  }

  function renderRosterContainer(container, roster, filterVal) {
    if (!container) return;
    const q = (filterVal || '').trim().toLowerCase();
    container.innerHTML = '';
    if (!roster.length) {
      container.innerHTML = '<p class="page-sub" style="padding:16px; margin:0;">No students enrolled in this class yet.</p>';
      return;
    }
    roster.forEach((r) => {
      const row = document.createElement('div');
      row.className = 'list-row';
      const hay = `${r.student_id} ${r.full_name}`.toLowerCase();
      row.setAttribute('data-search', hay);
      if (q && !hay.includes(q)) row.classList.add('hidden');

      const info = document.createElement('div');
      info.style.minWidth = '0';
      const nameDiv = document.createElement('div');
      nameDiv.className = 'truncate';
      nameDiv.style.cssText = 'font-size:13.5px; font-weight:500;';
      nameDiv.textContent = r.full_name;
      const idDiv = document.createElement('div');
      idDiv.className = 'mono';
      idDiv.style.cssText = 'font-size:11.5px; color:var(--text-secondary);';
      idDiv.textContent = r.student_id;
      info.appendChild(nameDiv);
      info.appendChild(idDiv);

      const nextStatus = r.status === 'Present' ? 'Absent' : 'Present';
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `status-pill ${r.status === 'Present' ? 'present' : ''}`;
      btn.textContent = r.status;
      btn.onclick = () => window.toggleManual(r.student_db_id, nextStatus);

      row.appendChild(info);
      row.appendChild(btn);
      container.appendChild(row);
    });
  }

  async function refreshRoster() {
    if (!ctx.sessionId) return;
    const res = await fetch(`/api/sessions/${ctx.sessionId}/roster`);
    if (!res.ok) return;
    const data = await res.json();
    updateCounters(data.present_count, data.total_count);
    renderRosterContainer(document.getElementById('rosterListDesktop'), data.roster, searchDesktop?.value);
    renderRosterContainer(document.getElementById('rosterListMobile'), data.roster, searchMobile?.value);
  }

  window.toggleManual = async (studentDbId, status) => {
    const res = await fetch(`/api/sessions/${ctx.sessionId}/manual`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-CSRF-Token': getCsrfToken()},
      body: JSON.stringify({ student_db_id: studentDbId, status }),
    });
    if (res.ok) await refreshRoster();
  };

  function setScanningUi(active) {
    if (toggleBtn) {
      toggleBtn.textContent = active ? 'Pause Scan' : 'Start Scan';
      toggleBtn.classList.toggle('primary', !active);
      toggleBtn.classList.toggle('paused-mode', active);
    }
    if (scanVideo) scanVideo.classList.toggle('hidden', !active);
    if (reticleSweep) reticleSweep.classList.toggle('hidden', !active);
    if (reticleIdle) reticleIdle.classList.toggle('hidden', active);
    if (!active && reticleBox) reticleBox.classList.remove('locked');
  }

  function stopScan() {
    scanning = false;
    inFlight = false;
    inFlightSince = 0;
    wsReady = false;
    useHttpFallback = false;
    if (loopTimer) {
      clearInterval(loopTimer);
      loopTimer = null;
    }
    if (wsFallbackTimer) {
      clearTimeout(wsFallbackTimer);
      wsFallbackTimer = null;
    }
    if (ws && ws.readyState <= WebSocket.OPEN) {
      try { ws.close(); } catch (_) {}
    }
    ws = null;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    setScanningUi(false);
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera API unavailable. Ensure you are using HTTPS.');
    }
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    scanVideo.srcObject = stream;
    scanVideo.classList.toggle('mirrored', facingMode === 'user');
    await scanVideo.play();
  }

  function captureBlob() {
    return new Promise((resolve) => {
      if (scanVideo.readyState < 2 || !scanVideo.videoWidth || !scanVideo.videoHeight) {
        return resolve(null);
      }
      const vw = scanVideo.videoWidth;
      const vh = scanVideo.videoHeight;
      const scale = Math.min(1, 480 / vw);
      const cw = Math.round(vw * scale);
      const ch = Math.round(vh * scale);
      if (scanCanvas.width !== cw || scanCanvas.height !== ch) {
        scanCanvas.width = cw;
        scanCanvas.height = ch;
      }
      scanCtx.drawImage(scanVideo, 0, 0, cw, ch);
      scanCanvas.toBlob((b) => resolve(b), 'image/jpeg', 0.80);
    });
  }

  function handleScanResult(data) {
    inFlight = false;
    inFlightSince = 0;
    if (!data || !scanning) return;
    if (typeof data.present_count === 'number') {
      updateCounters(data.present_count, data.total_count);
    }
    if (data.status === 'marked_present') {
      overlay.className = 'scan-overlay-card ok';
      overlayTitle.style.color = 'var(--ok-text)';
      overlayTitle.textContent = `PRESENT — ${data.full_name}`;
      overlaySub.textContent = `ID ${data.student_id} · ${data.confidence}% match`;
      reticleBox?.classList.add('locked');
      playChime();
      navigator.vibrate?.(45);
      refreshRoster();
    } else if (data.status === 'already_marked') {
      overlay.className = 'scan-overlay-card ok';
      overlayTitle.style.color = 'var(--ok-text)';
      overlayTitle.textContent = `Already Present — ${data.full_name}`;
      overlaySub.textContent = `ID ${data.student_id} · Pass to next student`;
      reticleBox?.classList.add('locked');
    } else if (data.status === 'confirming') {
      overlay.className = 'scan-overlay-card warn';
      overlayTitle.style.color = 'var(--warn-text)';
      overlayTitle.textContent = `Verifying ${data.full_name}…`;
      overlaySub.textContent = data.hint || 'Hold steady';
      reticleBox?.classList.remove('locked');
    } else if (data.status === 'unknown') {
      overlay.className = 'scan-overlay-card err';
      overlayTitle.style.color = 'var(--danger-text)';
      overlayTitle.textContent = 'Not recognized';
      overlaySub.textContent = data.hint || 'Face does not match an enrolled student in this class';
      reticleBox?.classList.remove('locked');
    } else {
      overlay.className = 'scan-overlay-card';
      overlayTitle.style.color = 'var(--text-primary)';
      overlayTitle.textContent = 'Point camera at student';
      overlaySub.textContent = data.hint || 'Ready to mark attendance';
      reticleBox?.classList.remove('locked');
    }
  }

  function connectScanWs() {
    inFlight = false;
    inFlightSince = 0;
    wsReady = false;
    useHttpFallback = false;

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${window.location.host}/ws/scan/${ctx.sessionId}`);
    ws.binaryType = 'arraybuffer';

    wsFallbackTimer = setTimeout(() => {
      if (!wsReady && scanning) useHttpFallback = true;
    }, 1800);

    ws.onopen = () => {
      wsReady = true;
      useHttpFallback = false;
      if (wsFallbackTimer) {
        clearTimeout(wsFallbackTimer);
        wsFallbackTimer = null;
      }
    };
    ws.onmessage = (ev) => {
      try {
        handleScanResult(JSON.parse(ev.data));
      } catch (_) {
        inFlight = false;
      }
    };
    ws.onerror = () => {
      inFlight = false;
      if (scanning) useHttpFallback = true;
    };
    ws.onclose = () => {
      inFlight = false;
      if (scanning) useHttpFallback = true;
    };

    loopTimer = setInterval(async () => {
      if (!scanning || !stream) return;
      if (inFlight && (Date.now() - inFlightSince) > 2500) {
        inFlight = false;
      }
      if (inFlight) return;
      if (!useHttpFallback && (!ws || ws.readyState !== WebSocket.OPEN)) return;

      const blob = await captureBlob();
      if (!blob || !scanning) return;
      inFlight = true;
      inFlightSince = Date.now();
      if (!useHttpFallback && ws && ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(await blob.arrayBuffer());
        } catch (_) {
          inFlight = false;
          useHttpFallback = true;
        }
      } else {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 3500);
        try {
          const fd = new FormData();
          fd.append('file', blob, 'scan.jpg');
          const res = await fetch(`/api/sessions/${ctx.sessionId}/frame`, {
            method: 'POST',
            headers: {'X-CSRF-Token': getCsrfToken()},
            body: fd,
            signal: controller.signal,
          });
          if (res.ok) handleScanResult(await res.json());
          else inFlight = false;
        } catch (_) {
          inFlight = false;
        } finally {
          clearTimeout(timeout);
        }
      }
    }, 200);
  }

  if (toggleBtn && ctx.sessionId) {
    toggleBtn.onclick = async () => {
      if (scanning) {
        stopScan();
        return;
      }
      scanErr.classList.add('hidden');
      try {
        await startCamera();
        scanning = true;
        setScanningUi(true);
        connectScanWs();
      } catch (err) {
        scanErr.textContent = err.message || 'Camera permission denied.';
        scanErr.classList.remove('hidden');
      }
    };
  }

  if (flipBtn) {
    flipBtn.onclick = async () => {
      facingMode = facingMode === 'user' ? 'environment' : 'user';
      if (!scanning) {
        showToast(facingMode === 'user' ? 'Front camera selected' : 'Rear camera selected');
        return;
      }
      try {
        await startCamera();
      } catch (err) {
        scanErr.textContent = err.message || 'Could not flip camera.';
        scanErr.classList.remove('hidden');
      }
    };
  }

  window.addEventListener('beforeunload', stopScan);
})();
