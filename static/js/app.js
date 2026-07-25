(() => {
  "use strict";

  // Clases del modelo activo. Se piden a /classes (Reconocimiento.py) para
  // que el abecedario mostrado siempre coincida con el modelo cargado,
  // sin depender de que la plantilla las inyecte en el HTML.
  let CLASS_NAMES = [];

  const el = (id) => document.getElementById(id);

  const tabUpload = el("tabUpload");
  const tabCamera = el("tabCamera");
  const viewUpload = el("viewUpload");
  const viewCamera = el("viewCamera");

  const dropzone = el("dropzone");
  const fileInput = el("fileInput");
  const previewImg = el("previewImg");

  const video = el("video");
  const liveBadge = el("liveBadge");
  const btnCameraToggle = el("btnCameraToggle");

  const btnClear = el("btnClear");
  const btnPredict = el("btnPredict");
  const captureCanvas = el("captureCanvas");

  const resultEmpty = el("resultEmpty");
  const resultContent = el("resultContent");
  const resultWarning = el("resultWarning");
  const warningText = el("warningText");
  const resultLetter = el("resultLetter");
  const confidenceValue = el("confidenceValue");
  const confidenceFill = el("confidenceFill");
  const top5List = el("top5List");

  const statusPill = el("statusPill");
  const statusDot = el("statusDot");
  const statusText = el("statusText");

  const alphabetGrid = el("alphabetGrid");
  const alphabetCount = el("alphabetCount");

  let mode = "upload";        // 'upload' | 'realtime'
  let currentImageData = null; // dataURL lista para enviar
  let cameraStream = null;
  let realtimeTimer = null;

  // ---------------------------------------------------------------------
  // Abecedario de referencia
  // ---------------------------------------------------------------------
  function buildAlphabet() {
    alphabetCount.textContent = `(${CLASS_NAMES.length} letras)`;
    alphabetGrid.innerHTML = "";
    CLASS_NAMES.forEach((letter) => {
      const div = document.createElement("div");
      div.className = "alphabet-letter";
      div.textContent = letter;
      div.dataset.letter = letter;
      alphabetGrid.appendChild(div);
    });
  }

  function highlightLetter(letter) {
    alphabetGrid.querySelectorAll(".alphabet-letter").forEach((n) => {
      n.classList.toggle("is-active", n.dataset.letter === letter);
    });
  }

  // ---------------------------------------------------------------------
  // Clases del modelo
  // ---------------------------------------------------------------------
  async function loadClasses() {
    try {
      const res = await fetch("/classes");
      const data = await res.json();
      CLASS_NAMES = data.class_names || [];
    } catch (e) {
      CLASS_NAMES = [];
    }
    buildAlphabet();
  }

  // ---------------------------------------------------------------------
  // Estado del servidor
  // ---------------------------------------------------------------------
  async function checkHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      if (data.model_loaded) {
        statusPill.dataset.state = "ok";
        statusText.textContent = `Modelo listo (${data.num_classes} clases · ${data.device})`;
      } else {
        statusPill.dataset.state = "error";
        statusText.textContent = "Modelo no cargado en el servidor";
      }
    } catch (e) {
      statusPill.dataset.state = "error";
      statusText.textContent = "Sin conexión con el servidor";
    }
  }

  // ---------------------------------------------------------------------
  // Tabs de modo
  // ---------------------------------------------------------------------
  function setMode(newMode) {
    mode = newMode;
    const isUpload = mode === "upload";

    tabUpload.classList.toggle("is-active", isUpload);
    tabUpload.setAttribute("aria-selected", isUpload);
    tabCamera.classList.toggle("is-active", !isUpload);
    tabCamera.setAttribute("aria-selected", !isUpload);

    viewUpload.hidden = !isUpload;
    viewCamera.hidden = isUpload;
    btnCameraToggle.hidden = isUpload;
    btnPredict.hidden = false;

    if (isUpload) {
      stopCamera();
    }
    resetResult();
  }

  tabUpload.addEventListener("click", () => setMode("upload"));
  tabCamera.addEventListener("click", () => setMode("realtime"));

  // ---------------------------------------------------------------------
  // Subida de imagen
  // ---------------------------------------------------------------------
  dropzone.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      loadFile(fileInput.files[0]);
    }
  });

  ["dragover", "dragenter"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) loadFile(file);
  });

  function loadFile(file) {
    if (!file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = () => {
      currentImageData = reader.result;
      previewImg.src = currentImageData;
      previewImg.hidden = false;
      dropzone.hidden = true;
      btnPredict.disabled = false;
      resetResult();
    };
    reader.readAsDataURL(file);
  }

  // ---------------------------------------------------------------------
  // Cámara en vivo
  // ---------------------------------------------------------------------
  btnCameraToggle.addEventListener("click", async () => {
    if (cameraStream) {
      stopCamera();
    } else {
      await startCamera();
    }
  });

  async function startCamera() {
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });
      video.srcObject = cameraStream;
      liveBadge.hidden = false;
      btnCameraToggle.textContent = "Detener cámara";
      btnPredict.disabled = false;
    } catch (e) {
      statusPill.dataset.state = "error";
      statusText.textContent = "No se pudo acceder a la cámara";
    }
  }

  function stopCamera() {
    if (cameraStream) {
      cameraStream.getTracks().forEach((t) => t.stop());
      cameraStream = null;
    }
    video.srcObject = null;
    liveBadge.hidden = true;
    btnCameraToggle.textContent = "Iniciar cámara";
    btnPredict.disabled = true;
    clearInterval(realtimeTimer);
  }

  function captureFrameFromVideo() {
    const w = video.videoWidth || 640;
    const h = video.videoHeight || 480;
    captureCanvas.width = w;
    captureCanvas.height = h;
    const ctx = captureCanvas.getContext("2d");
    ctx.drawImage(video, 0, 0, w, h);
    return captureCanvas.toDataURL("image/jpeg", 0.85);
  }

  // ---------------------------------------------------------------------
  // Predicción
  // ---------------------------------------------------------------------
  btnPredict.addEventListener("click", () => {
    const imageData = mode === "upload" ? currentImageData : captureFrameFromVideo();
    if (!imageData) return;
    runPrediction(imageData);
  });

  async function runPrediction(imageData) {
    btnPredict.disabled = true;
    btnPredict.textContent = "Analizando…";

    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: imageData, mode }),
      });
      const data = await res.json();
      renderResult(data);
    } catch (e) {
      showWarning("No se pudo contactar al servidor de reconocimiento.");
    } finally {
      btnPredict.disabled = false;
      btnPredict.textContent = "Reconocer seña";
    }
  }

  function renderResult(data) {
    if (data.error) {
      showWarning(data.error);
      return;
    }
    if (!data.has_hand) {
      showWarning(data.message || "No se detectó una mano válida en la imagen.");
      return;
    }

    resultEmpty.hidden = true;
    resultWarning.hidden = true;
    resultContent.hidden = false;

    resultLetter.textContent = data.class;
    const pct = Math.round(data.confidence * 100);
    confidenceValue.textContent = `${pct}%`;
    confidenceFill.style.width = `${pct}%`;

    top5List.innerHTML = "";
    (data.top5 || []).forEach((item) => {
      const li = document.createElement("li");
      const itemPct = Math.round(item.probability * 100);
      li.innerHTML = `
        <span class="top5-letter">${item.class}</span>
        <span class="top5-track"><span class="top5-fill" style="width:${itemPct}%"></span></span>
        <span class="top5-pct">${itemPct}%</span>
      `;
      top5List.appendChild(li);
    });

    highlightLetter(data.class);
  }

  function showWarning(message) {
    resultEmpty.hidden = true;
    resultContent.hidden = true;
    resultWarning.hidden = false;
    warningText.textContent = message;
    highlightLetter(null);
  }

  function resetResult() {
    resultEmpty.hidden = false;
    resultContent.hidden = true;
    resultWarning.hidden = true;
    highlightLetter(null);
  }

  // ---------------------------------------------------------------------
  // Limpiar
  // ---------------------------------------------------------------------
  btnClear.addEventListener("click", () => {
    currentImageData = null;
    previewImg.src = "";
    previewImg.hidden = true;
    dropzone.hidden = false;
    fileInput.value = "";
    btnPredict.disabled = mode === "upload" ? true : !cameraStream;
    resetResult();
  });

  // ---------------------------------------------------------------------
  // Init
  // ---------------------------------------------------------------------
  loadClasses();
  checkHealth();
})();