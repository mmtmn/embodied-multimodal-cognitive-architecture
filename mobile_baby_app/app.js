(() => {
  const el = {
    status: document.getElementById("status"),
    video: document.getElementById("video"),
    canvas: document.getElementById("frame-canvas"),
    micChip: document.getElementById("mic-chip"),
    heard: document.getElementById("heard"),
    actionLine: document.getElementById("action-line"),
    sayLine: document.getElementById("say-line"),
    statsLine: document.getElementById("stats-line"),
    stepChip: document.getElementById("step-chip"),
    rewardChip: document.getElementById("last-reward-chip"),
    demoGrid: document.getElementById("demo-grid"),
    typedInput: document.getElementById("typed-input"),
    speakToggle: document.getElementById("speak-toggle"),
    btnConnect: document.getElementById("btn-connect"),
    btnSensors: document.getElementById("btn-sensors"),
    btnStop: document.getElementById("btn-stop"),
    btnSttStart: document.getElementById("btn-stt-start"),
    btnSttStop: document.getElementById("btn-stt-stop"),
    btnSendText: document.getElementById("btn-send-text"),
    btnSave: document.getElementById("btn-save"),
    btnReset: document.getElementById("btn-reset"),
  };

  let ws = null;
  let sensorTimer = null;
  let stream = null;
  let audioCtx = null;
  let analyser = null;
  let dataArray = null;
  let audioRms = 0;
  let recognition = null;
  let transcriptLatest = "";
  let pendingTypedText = "";
  let actionLabels = {};
  let selectedDemoAction = null;

  const rewardButtons = Array.from(document.querySelectorAll("button[data-reward]"));

  function setStatus(on, text = null) {
    el.status.classList.toggle("status-on", !!on);
    el.status.classList.toggle("status-off", !on);
    el.status.textContent = text || (on ? "connected" : "offline");
  }

  function wsUrl() {
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    return `${proto}://${window.location.host}/ws`;
  }

  function connectWS() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      return;
    }
    ws = new WebSocket(wsUrl());
    ws.onopen = () => setStatus(true, "connected");
    ws.onclose = () => setStatus(false, "offline");
    ws.onerror = () => setStatus(false, "error");
    ws.onmessage = (ev) => {
      let msg = null;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      handleMessage(msg);
    };
  }

  function send(obj) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(JSON.stringify(obj));
  }

  function handleMessage(msg) {
    const t = String(msg.type || "");
    if (t === "hello") {
      actionLabels = msg.action_labels || {};
      renderDemoButtons();
      return;
    }
    if (t === "agent") {
      const actionLabel = String(msg.action_label || "-");
      const say = String(msg.say || "");
      const stats = msg.stats || {};
      el.actionLine.textContent = `action: ${actionLabel} (#${msg.action_id})`;
      el.sayLine.textContent = `say: ${say}`;
      el.stepChip.textContent = `step: ${stats.step ?? 0}`;
      el.statsLine.textContent = `reward_ema: ${(stats.reward_ema ?? 0).toFixed(3)} | total: ${(stats.total_reward ?? 0).toFixed(3)} | +${stats.positive ?? 0} / -${stats.negative ?? 0}`;
      if (el.speakToggle.checked && say) speak(say);
      return;
    }
    if (t === "feedback_ack") {
      el.rewardChip.textContent = `last reward: ${Number(msg.reward || 0).toFixed(2)}`;
      return;
    }
  }

  function speak(text) {
    if (!("speechSynthesis" in window)) return;
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "en-US";
    u.rate = 1.0;
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(u);
  }

  async function startSensors() {
    if (stream) return;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: true });
      el.video.srcObject = stream;
      await el.video.play();
      setupAudio(stream);
      startTickLoop();
    } catch (err) {
      alert(`sensor permission error: ${err}`);
    }
  }

  function stopSensors() {
    stopTickLoop();
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    if (audioCtx) {
      audioCtx.close();
      audioCtx = null;
    }
    analyser = null;
    dataArray = null;
    audioRms = 0;
    el.micChip.textContent = "mic: 0.00";
  }

  function setupAudio(localStream) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const source = audioCtx.createMediaStreamSource(localStream);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.8;
    source.connect(analyser);
    dataArray = new Uint8Array(analyser.fftSize);
  }

  function readAudioRms() {
    if (!analyser || !dataArray) return 0;
    analyser.getByteTimeDomainData(dataArray);
    let sum = 0;
    for (let i = 0; i < dataArray.length; i += 1) {
      const v = (dataArray[i] - 128) / 128;
      sum += v * v;
    }
    const rms = Math.sqrt(sum / dataArray.length);
    audioRms = Math.min(1, rms * 3.2);
    el.micChip.textContent = `mic: ${audioRms.toFixed(2)}`;
    return audioRms;
  }

  function captureFrame16() {
    const ctx = el.canvas.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(el.video, 0, 0, 16, 16);
    const img = ctx.getImageData(0, 0, 16, 16).data;
    const out = new Array(256);
    for (let i = 0; i < 256; i += 1) {
      const j = i * 4;
      const r = img[j];
      const g = img[j + 1];
      const b = img[j + 2];
      out[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
    }
    return out;
  }

  function startTickLoop() {
    if (sensorTimer) return;
    sensorTimer = setInterval(() => {
      if (!stream || !el.video.videoWidth || !ws || ws.readyState !== WebSocket.OPEN) return;
      const frame16 = captureFrame16();
      const rms = readAudioRms();
      send({
        type: "tick",
        frame16,
        audio_rms: rms,
        transcript: transcriptLatest,
        typed_text: pendingTypedText,
      });
      pendingTypedText = "";
    }, 220);
  }

  function stopTickLoop() {
    if (sensorTimer) {
      clearInterval(sensorTimer);
      sensorTimer = null;
    }
  }

  function setupSpeechRecognition() {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      el.heard.textContent = "heard: speech recognition not supported on this browser";
      return;
    }
    recognition = new SR();
    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onresult = (event) => {
      let txt = "";
      for (let i = event.resultIndex; i < event.results.length; i += 1) {
        txt += event.results[i][0].transcript + " ";
      }
      transcriptLatest = txt.trim();
      el.heard.textContent = `heard: ${transcriptLatest || "..."}`;
    };
    recognition.onerror = () => {};
    recognition.onend = () => {};
  }

  function startSTT() {
    if (!recognition) setupSpeechRecognition();
    if (recognition) {
      try {
        recognition.start();
      } catch (_) {}
    }
  }

  function stopSTT() {
    if (recognition) {
      try {
        recognition.stop();
      } catch (_) {}
    }
  }

  function renderDemoButtons() {
    el.demoGrid.innerHTML = "";
    const entries = Object.entries(actionLabels);
    if (!entries.length) return;
    entries.forEach(([k, v]) => {
      const b = document.createElement("button");
      b.className = "demo-btn";
      b.textContent = `${k}: ${v}`;
      b.onclick = () => {
        selectedDemoAction = Number(k);
        Array.from(el.demoGrid.children).forEach((c) => c.classList.remove("active"));
        b.classList.add("active");
      };
      el.demoGrid.appendChild(b);
    });
  }

  function sendReward(val) {
    send({
      type: "feedback",
      reward: Number(val),
      demo_action: selectedDemoAction,
      teacher_conf: selectedDemoAction == null ? 1.0 : 1.4,
    });
    if (selectedDemoAction != null) {
      selectedDemoAction = null;
      Array.from(el.demoGrid.children).forEach((c) => c.classList.remove("active"));
    }
  }

  function initHandlers() {
    el.btnConnect.onclick = connectWS;
    el.btnSensors.onclick = startSensors;
    el.btnStop.onclick = stopSensors;
    el.btnSttStart.onclick = startSTT;
    el.btnSttStop.onclick = stopSTT;
    el.btnSendText.onclick = () => {
      const txt = String(el.typedInput.value || "").trim();
      if (!txt) return;
      pendingTypedText = txt;
      transcriptLatest = txt;
      el.heard.textContent = `heard: ${txt}`;
      el.typedInput.value = "";
    };
    rewardButtons.forEach((btn) => {
      btn.onclick = () => sendReward(btn.dataset.reward);
    });
    el.btnSave.onclick = () => send({ type: "save" });
    el.btnReset.onclick = () => send({ type: "reset" });
  }

  initHandlers();
  setupSpeechRecognition();
})();

