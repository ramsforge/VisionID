(() => {
  const token = window.VISIONID_ENROLL_TOKEN;
  const infoStage = document.getElementById('infoStage');
  const infoForm = document.getElementById('infoForm');
  const startErr = document.getElementById('startErr');
  const captureStage = document.getElementById('captureStage');
  const doneStage = document.getElementById('doneStage');
  const video = document.getElementById('enrollVideo');
  const circleMask = document.getElementById('circleMask');
  const instrEl = document.getElementById('enrollInstruction');
  const hintEl = document.getElementById('enrollHint');
  const angleCountLabel = document.getElementById('angleCountLabel');
  const captureErr = document.getElementById('captureErr');
  const flipBtn = document.getElementById('flipCamBtn');
  const restartBtn = document.getElementById('restartEnrollBtn');

  let stream = null;
  let facingMode = 'user';
  let ws = null;
  let sessionKey = null;
  let loopTimer = null;
  let wsFallbackTimer = null;
  let inFlight = false;
  let inFlightSince = 0;
  let useHttpFallback = false;
  let wsReady = false;
  let stopped = false;

  const captureCanvas = document.createElement('canvas');
  captureCanvas.width = 480;
  captureCanvas.height = 480;
  const captureCtx = captureCanvas.getContext('2d');

  // 5 evenly spaced 64-deg perimeter segments matching Option A Linear Slate
  function polarToXY(cx, cy, r, deg) {
    const rad = (deg * Math.PI) / 180;
    return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
  }
  function arcPath(cx, cy, r, startDeg, endDeg) {
    const [x1, y1] = polarToXY(cx, cy, r, startDeg);
    const [x2, y2] = polarToXY(cx, cy, r, endDeg);
    const largeArc = endDeg - startDeg <= 180 ? 0 : 1;
    return `M ${x1.toFixed(1)} ${y1.toFixed(1)} A ${r} ${r} 0 ${largeArc} 1 ${x2.toFixed(1)} ${y2.toFixed(1)}`;
  }

  document.getElementById('arc-front').setAttribute('d', arcPath(136, 136, 126, -122, -58));
  document.getElementById('arc-right').setAttribute('d', arcPath(136, 136, 126, -50, 14));
  document.getElementById('arc-down').setAttribute('d', arcPath(136, 136, 126, 22, 86));
  document.getElementById('arc-left').setAttribute('d', arcPath(136, 136, 126, 94, 158));
  document.getElementById('arc-up').setAttribute('d', arcPath(136, 136, 126, 166, 230));

  function stopMedia() {
    stopped = true;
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
  }

  function updateRing(capturedPoses, targetPose, centered) {
    const poses = ['front', 'up', 'right', 'down', 'left'];
    poses.forEach((p) => {
      const arc = document.getElementById(`arc-${p}`);
      const chip = document.querySelector(`.pose-chip[data-pose="${p}"]`);
      const isDone = capturedPoses.includes(p);
      const isActive = !isDone && targetPose === p;
      if (arc) {
        arc.classList.toggle('done', isDone);
        arc.classList.toggle('active', isActive);
      }
      if (chip) {
        chip.classList.toggle('done', isDone);
        chip.classList.toggle('active', isActive);
      }
    });
    if (angleCountLabel) {
      angleCountLabel.textContent = `${capturedPoses.length} of 5`;
    }
    circleMask.classList.toggle('centered', Boolean(centered));
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera API unavailable. Make sure you opened this page over HTTPS.');
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
    }
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    video.srcObject = stream;
    video.classList.toggle('mirrored', facingMode === 'user');
    await video.play();
  }

  function captureJpegBlob() {
    return new Promise((resolve) => {
      if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) {
        return resolve(null);
      }
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      const side = Math.min(vw, vh);
      const sx = Math.floor((vw - side) / 2);
      const sy = Math.floor((vh - side) / 2);
      captureCtx.drawImage(video, sx, sy, side, side, 0, 0, 480, 480);
      captureCanvas.toBlob((blob) => resolve(blob), 'image/jpeg', 0.80);
    });
  }

  function handleServerResult(data) {
    inFlight = false;
    inFlightSince = 0;
    if (!data || stopped) return;

    if (data.status === 'angle_captured') {
      navigator.vibrate?.(35);
      circleMask.classList.add('flash-ok');
      setTimeout(() => circleMask.classList.remove('flash-ok'), 350);
    }

    if (data.status === 'reset') {
      captureErr.textContent = data.hint || 'Verification reset — please keep the same person in frame.';
      captureErr.classList.remove('hidden');
    } else if (data.status !== 'error') {
      captureErr.classList.add('hidden');
    }

    updateRing(data.captured_poses || [], data.target_pose || null, data.face_centered);
    if (data.instruction) instrEl.textContent = data.instruction;
    if (data.hint) hintEl.textContent = data.hint;

    if (data.status === 'completed') {
      navigator.vibrate?.([40, 40, 80]);
      stopMedia();
      captureStage.classList.add('hidden');
      doneStage.classList.remove('hidden');
      document.getElementById('doneName').textContent = data.student?.full_name || '';
      document.getElementById('doneId').textContent = data.student?.student_id || '';
      document.getElementById('doneAngles').textContent = `${data.student?.verified_angles || 5} of 5 angles`;
    } else if (data.status === 'error') {
      stopMedia();
      captureErr.textContent = data.message || 'Verification failed.';
      captureErr.classList.remove('hidden');
      instrEl.textContent = 'Enrollment Stopped';
    }
  }

  function startFrameLoop() {
    if (loopTimer) clearInterval(loopTimer);
    loopTimer = setInterval(async () => {
      if (stopped || !stream) return;
      if (inFlight && (Date.now() - inFlightSince) > 2500) {
        inFlight = false;
      }
      if (inFlight) return;
      if (!useHttpFallback && (!ws || ws.readyState !== WebSocket.OPEN)) return;

      const blob = await captureJpegBlob();
      if (!blob || stopped) return;
      inFlight = true;
      inFlightSince = Date.now();

      if (!useHttpFallback && ws && ws.readyState === WebSocket.OPEN) {
        try {
          const buf = await blob.arrayBuffer();
          ws.send(buf);
        } catch (_) {
          inFlight = false;
          useHttpFallback = true;
        }
      } else {
        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 3500);
        try {
          const fd = new FormData();
          fd.append('file', blob, 'frame.jpg');
          const res = await fetch(`/api/enroll/${encodeURIComponent(token)}/frame?session_key=${encodeURIComponent(sessionKey)}`, {
            method: 'POST',
            body: fd,
            signal: controller.signal,
          });
          if (res.ok) {
            handleServerResult(await res.json());
          } else {
            inFlight = false;
          }
        } catch (_) {
          inFlight = false;
        } finally {
          clearTimeout(timeout);
        }
      }
    }, 170);
  }

  function connectTransport() {
    stopped = false;
    inFlight = false;
    inFlightSince = 0;
    useHttpFallback = false;
    wsReady = false;

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${proto}//${window.location.host}/ws/enroll/${encodeURIComponent(token)}?session_key=${encodeURIComponent(sessionKey)}`;
    ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';

    wsFallbackTimer = setTimeout(() => {
      if (!wsReady && !stopped) {
        useHttpFallback = true;
        hintEl.textContent = 'Using HTTPS capture mode…';
      }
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
        handleServerResult(JSON.parse(ev.data));
      } catch (_) {
        inFlight = false;
      }
    };

    ws.onerror = () => {
      inFlight = false;
      if (!stopped) useHttpFallback = true;
    };

    ws.onclose = () => {
      inFlight = false;
      if (!stopped && doneStage.classList.contains('hidden')) {
        useHttpFallback = true;
      }
    };

    startFrameLoop();
  }

  infoForm.onsubmit = async (e) => {
    e.preventDefault();
    startErr.classList.add('hidden');
    stopMedia();
    const studentId = document.getElementById('student_id').value.trim();
    const fullName = document.getElementById('full_name').value.trim();

    const res = await fetch(`/api/enroll/${encodeURIComponent(token)}/start`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ student_id: studentId, full_name: fullName }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      startErr.textContent = body.detail || 'Could not start enrollment.';
      startErr.classList.remove('hidden');
      return;
    }
    const init = await res.json();
    sessionKey = init.session_key;
    infoStage.classList.add('hidden');
    captureStage.classList.remove('hidden');
    updateRing([], init.target_pose || 'front', false);

    try {
      await startCamera();
      instrEl.textContent = 'Look straight into the frame';
      hintEl.textContent = 'Keep your face centered and steady';
      connectTransport();
    } catch (err) {
      captureErr.textContent = err.message || 'Camera permission denied.';
      captureErr.classList.remove('hidden');
      instrEl.textContent = 'Camera Required';
    }
  };

  flipBtn.onclick = async () => {
    facingMode = facingMode === 'user' ? 'environment' : 'user';
    try {
      await startCamera();
    } catch (err) {
      captureErr.textContent = err.message || 'Could not switch camera.';
      captureErr.classList.remove('hidden');
    }
  };

  restartBtn.onclick = () => {
    stopMedia();
    captureStage.classList.add('hidden');
    infoStage.classList.remove('hidden');
    captureErr.classList.add('hidden');
  };

  window.addEventListener('beforeunload', stopMedia);
})();
