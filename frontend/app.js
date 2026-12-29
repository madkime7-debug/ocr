(() => {
  "use strict";

  const DELIMITER_BYTES = 9; // len("###END###")

  const state = {
    activeTab: "ocr",
    ocrMode: "upload",
    ocrFile: null,
    ocrLastResult: null,
    ocrActiveView: "type",
    ocrGroupModel: "svm",
    ocrCharFilter: "all",
    ocrSelectedChar: null,

    embedFile: null,
    embedCapacity: null,
    embedLastResult: null,

    extractFile: null,
    extractLastResult: null,

    metrics: null,
    evalFilter: "all",
    canvasHistory: [],
    canvasHasInk: false,
    modelsReady: false,
  };

  // ---------- Helpers ----------
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg, type = "info") {
    const box = $("toastContainer");
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(8px)";
      el.style.transition = "all 0.2s ease";
      setTimeout(() => el.remove(), 220);
    }, 2800);
  }

  async function copyText(text, label = "Teks") {
    if (!text) return showToast("Tidak ada teks untuk disalin.", "info");
    try {
      await navigator.clipboard.writeText(text);
      showToast(`${label} berhasil disalin!`, "success");
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      showToast(`${label} berhasil disalin!`, "success");
    }
  }

  function speakText(text) {
    if (!text) return showToast("Tidak ada teks untuk dibacakan.", "info");
    if (!("speechSynthesis" in window)) {
      return showToast("Browser tidak mendukung fitur baca suara (TTS).", "error");
    }
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text.replace(/\n/g, ". "));
    utter.lang = "id-ID";
    utter.rate = 0.95;
    window.speechSynthesis.speak(utter);
    showToast("Membacakan teks...", "info");
  }

  function setButtonLoading(btn, isLoading, loadingLabel, normalHtml) {
    if (isLoading) {
      if (!btn.dataset.origHtml) btn.dataset.origHtml = btn.innerHTML;
      btn.disabled = true;
      btn.innerHTML = `<span class="loading-bar"></span><span>${loadingLabel}</span>`;
    } else {
      btn.disabled = false;
      btn.innerHTML = normalHtml || btn.dataset.origHtml || btn.innerHTML;
    }
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function dataUrlToBlob(dataUrl) {
    const parts = dataUrl.split(",");
    const mime = parts[0].match(/:(.*?);/)[1];
    const bstr = atob(parts[1]);
    const u8 = new Uint8Array(bstr.length);
    for (let i = 0; i < bstr.length; i++) u8[i] = bstr.charCodeAt(i);
    return new Blob([u8], { type: mime });
  }

  function formatBitsGrouped(bits) {
    return (bits || "").replace(/(.{8})/g, "$1 ").trim();
  }

  // ---------- Theme Toggle ----------
  function initTheme() {
    const saved = localStorage.getItem("polalab_theme") || "light";
    applyTheme(saved);
    $("themeToggle").addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(current === "light" ? "dark" : "light");
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("polalab_theme", theme);
    $("themeIconSun").classList.toggle("hidden", theme === "dark");
    $("themeIconMoon").classList.toggle("hidden", theme !== "dark");
  }

  // ---------- Navigation Tabs ----------
  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "eval" && !state.metrics) {
      loadMetrics();
    }
    if (tabName === "ocr" && state.ocrMode === "draw") {
      // Ensure canvas is crisp
      if (!state.canvasHasInk) clearCanvas(false);
    }
  }

  function initTabs() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
  }

  // ---------- Dropzone Helper ----------
  function bindDropzone(dropEl, inputEl, onFile) {
    dropEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropEl.classList.add("dragover");
    });
    dropEl.addEventListener("dragleave", () => dropEl.classList.remove("dragover"));
    dropEl.addEventListener("drop", (e) => {
      e.preventDefault();
      dropEl.classList.remove("dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file && file.type.startsWith("image/")) {
        onFile(file);
      } else {
        showToast("Mohon lepaskan file gambar yang valid.", "error");
      }
    });
    inputEl.addEventListener("change", () => {
      const file = inputEl.files?.[0];
      if (file) onFile(file);
    });
  }

  // ---------- Status & Samples ----------
  async function loadStatus() {
    const pill = $("modelStatusPill");
    const txt = $("modelStatusText");
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      const ocr = data.ocr;
      state.modelsReady = Boolean(ocr.loaded);

      if (ocr.loaded) {
        pill.className = "status-pill ready";
        txt.textContent = "SVM & KNN Siap";
        $("modelWarningBanner").classList.add("hidden");
        if (ocr.svm_accuracy != null) {
          $("chipSvmAcc").textContent = `SVM RBF • ${ocr.svm_accuracy}%`;
        }
        if (ocr.knn_accuracy != null) {
          $("chipKnnAcc").textContent = `KNN k=3 • ${ocr.knn_accuracy}%`;
        }
      } else {
        pill.className = "status-pill error";
        txt.textContent = "Model Belum Siap";
        $("modelWarningBanner").classList.remove("hidden");
        $("modelWarningText").textContent = ocr.error || "File model belum ditemukan.";
      }
    } catch {
      pill.className = "status-pill error";
      txt.textContent = "Server Offline";
    }
  }

  async function reloadModels() {
    const btn = $("btnReloadModels");
    setButtonLoading(btn, true, "Memuat...");
    try {
      const res = await fetch("/api/models/reload", { method: "POST" });
      const data = await res.json();
      await loadStatus();
      if (data.ok) {
        showToast("Model SVM & KNN berhasil dimuat!", "success");
        loadMetrics();
      } else {
        showToast(data.ocr?.error || "Model masih belum tersedia.", "error");
      }
    } catch {
      showToast("Gagal menghubungi server.", "error");
    } finally {
      setButtonLoading(btn, false, "", "Muat Ulang Model");
    }
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();

      const ocrGrid = $("ocrSampleGrid");
      ocrGrid.innerHTML = (data.ocr || [])
        .map(
          (s) => `
          <button class="sample-btn" type="button" data-sample-url="${escapeHtml(s.url)}" data-sample-name="${escapeHtml(s.id)}">
            <img class="sample-thumb contain" src="${escapeHtml(s.url)}" alt="${escapeHtml(s.title)}" />
            <div class="sample-name">${escapeHtml(s.title)}</div>
            <div class="sample-desc">${escapeHtml(s.desc)}</div>
          </button>`
        )
        .join("");

      ocrGrid.querySelectorAll(".sample-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const url = btn.dataset.sampleUrl;
          const name = btn.dataset.sampleName;
          const blob = await (await fetch(url)).blob();
          const file = new File([blob], name, { type: "image/png" });
          setOcrFile(file);
          runOcr();
        });
      });

      const coverGrid = $("coverSampleGrid");
      coverGrid.innerHTML = (data.cover || [])
        .map(
          (s) => `
          <button class="sample-btn" type="button" data-sample-url="${escapeHtml(s.url)}" data-sample-name="${escapeHtml(s.id)}">
            <img class="sample-thumb" src="${escapeHtml(s.url)}" alt="${escapeHtml(s.title)}" />
            <div class="sample-name">${escapeHtml(s.title)}</div>
            <div class="sample-desc">${escapeHtml(s.desc)}</div>
          </button>`
        )
        .join("");

      coverGrid.querySelectorAll(".sample-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const url = btn.dataset.sampleUrl;
          const name = btn.dataset.sampleName;
          const blob = await (await fetch(url)).blob();
          const file = new File([blob], name, { type: "image/png" });
          await setEmbedFile(file);
          showToast(`Sampul '${name}' dipilih.`, "info");
        });
      });
    } catch (err) {
      console.error("Failed loading samples:", err);
    }
  }

  // ---------- OCR Canvas ----------
  let drawCtx = null;
  let isDrawing = false;
  let lastX = 0;
  let lastY = 0;

  function initCanvas() {
    const canvas = $("drawCanvas");
    drawCtx = canvas.getContext("2d");
    clearCanvas(false);

    const getPos = (e) => {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      const clientY = e.touches ? e.touches[0].clientY : e.clientY;
      return { x: (clientX - rect.left) * scaleX, y: (clientY - rect.top) * scaleY };
    };

    const startDraw = (e) => {
      e.preventDefault();
      saveCanvasSnapshot();
      isDrawing = true;
      const pos = getPos(e);
      lastX = pos.x;
      lastY = pos.y;
      drawCtx.fillStyle = "#0f172a";
      drawCtx.beginPath();
      drawCtx.arc(pos.x, pos.y, Number($("brushSize").value) / 2, 0, Math.PI * 2);
      drawCtx.fill();
      state.canvasHasInk = true;
    };

    const moveDraw = (e) => {
      if (!isDrawing) return;
      e.preventDefault();
      const pos = getPos(e);
      drawCtx.strokeStyle = "#0f172a";
      drawCtx.lineWidth = Number($("brushSize").value);
      drawCtx.lineCap = "round";
      drawCtx.lineJoin = "round";
      drawCtx.beginPath();
      drawCtx.moveTo(lastX, lastY);
      drawCtx.lineTo(pos.x, pos.y);
      drawCtx.stroke();
      lastX = pos.x;
      lastY = pos.y;
    };

    const endDraw = () => { isDrawing = false; };

    canvas.addEventListener("mousedown", startDraw);
    canvas.addEventListener("mousemove", moveDraw);
    window.addEventListener("mouseup", endDraw);

    canvas.addEventListener("touchstart", startDraw, { passive: false });
    canvas.addEventListener("touchmove", moveDraw, { passive: false });
    canvas.addEventListener("touchend", endDraw);

    $("brushSize").addEventListener("input", (e) => {
      $("brushSizeVal").textContent = e.target.value;
    });

    $("btnCanvasClear").addEventListener("click", () => clearCanvas(true));
    $("btnCanvasUndo").addEventListener("click", undoCanvas);
  }

  function saveCanvasSnapshot() {
    const canvas = $("drawCanvas");
    state.canvasHistory.push(drawCtx.getImageData(0, 0, canvas.width, canvas.height));
    if (state.canvasHistory.length > 20) state.canvasHistory.shift();
  }

  function undoCanvas() {
    if (!state.canvasHistory.length) return;
    const prev = state.canvasHistory.pop();
    drawCtx.putImageData(prev, 0, 0);
  }

  function clearCanvas(saveUndo = false) {
    const canvas = $("drawCanvas");
    if (saveUndo) saveCanvasSnapshot();
    drawCtx.fillStyle = "#ffffff";
    drawCtx.fillRect(0, 0, canvas.width, canvas.height);
    state.canvasHasInk = false;
  }

  function canvasToBlob() {
    return new Promise((resolve) => {
      $("drawCanvas").toBlob((blob) => resolve(blob), "image/png");
    });
  }

  // ---------- TAB 1: OCR Logic ----------
  function setOcrFile(file) {
    state.ocrFile = file;
    const url = URL.createObjectURL(file);
    $("ocrPreviewImg").src = url;
    $("ocrFileMeta").textContent = `${file.name} • ${formatBytes(file.size)}`;
    $("ocrDropEmpty").classList.add("hidden");
    $("ocrDropPreview").classList.remove("hidden");
    $("ocrDropzone").classList.add("has-file");
    $("btnUseOcrCover").classList.remove("hidden");
  }

  function initOcrTab() {
    // Segmented input modes
    document.querySelectorAll("[data-ocr-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.ocrMode = btn.dataset.ocrMode;
        document.querySelectorAll("[data-ocr-mode]").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        document.querySelectorAll(".input-mode").forEach((m) =>
          m.classList.toggle("active", m.id === `ocr-mode-${state.ocrMode}`)
        );
      });
    });

    bindDropzone($("ocrDropzone"), $("ocrFileInput"), setOcrFile);

    $("ocrGenSize").addEventListener("input", (e) => {
      $("ocrGenSizeVal").textContent = e.target.value;
    });
    $("ocrMinHeight").addEventListener("input", (e) => {
      $("ocrMinHeightVal").textContent = `${e.target.value}px`;
    });

    document.querySelectorAll("[data-gen-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("ocrGenText").value = btn.dataset.genPreset;
      });
    });

    $("btnRunOcr").addEventListener("click", runOcr);

    // View pills
    $("ocrViewPills").querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.ocrActiveView = pill.dataset.view;
        $("ocrViewPills").querySelectorAll(".view-pill").forEach((p) =>
          p.classList.toggle("active", p === pill)
        );
        renderOcrStageImage();
      });
    });

    $("btnCopySvm").addEventListener("click", () => copyText(state.ocrLastResult?.svm_text, "Hasil SVM"));
    $("btnCopyKnn").addEventListener("click", () => copyText(state.ocrLastResult?.knn_text, "Hasil KNN"));
    $("btnSpeakSvm").addEventListener("click", () => speakText(state.ocrLastResult?.svm_text));
    $("btnSpeakKnn").addEventListener("click", () => speakText(state.ocrLastResult?.knn_text));

    // Pengelompokan Huruf vs Angka pills & copy buttons
    $("groupModelPills").querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.ocrGroupModel = pill.dataset.gmodel;
        $("groupModelPills").querySelectorAll(".view-pill").forEach((p) =>
          p.classList.toggle("active", p === pill)
        );
        if (state.ocrLastResult) renderCharGroups(state.ocrLastResult);
      });
    });

    $("btnCopyLetters").addEventListener("click", () => {
      const grp = getGroups(state.ocrLastResult, state.ocrGroupModel);
      copyText(grp.letters_text, "Daftar huruf");
    });
    $("btnCopyDigits").addEventListener("click", () => {
      const grp = getGroups(state.ocrLastResult, state.ocrGroupModel);
      copyText(grp.digits_text, "Daftar angka");
    });

    // Character breakdown filter pills
    $("charFilterPills").querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.ocrCharFilter = pill.dataset.cfilter;
        $("charFilterPills").querySelectorAll(".view-pill").forEach((p) =>
          p.classList.toggle("active", p === pill)
        );
        if (state.ocrLastResult) renderCharGrid(state.ocrLastResult.characters || []);
      });
    });

    $("btnSendOcrToStego").addEventListener("click", async () => {
      if (!state.ocrLastResult) return;
      const bestText = state.ocrLastResult.knn_text || state.ocrLastResult.svm_text || "";
      $("secretMessageInput").value = bestText;
      updateCapacityMeter();
      switchTab("embed");
      // If user also wants the image, make shortcut visible
      if (state.ocrLastResult.original_b64 && !state.embedFile) {
        const blob = dataUrlToBlob(state.ocrLastResult.original_b64);
        const file = new File([blob], "gambar_ocr.png", { type: "image/png" });
        await setEmbedFile(file);
      }
      showToast("Hasil OCR dikirim ke tab Sisipkan Pesan!", "success");
    });

    initCanvas();
  }

  async function runOcr() {
    if (!state.modelsReady) {
      return showToast("Model OCR belum siap. Tunggu atau muat ulang model.", "error");
    }

    const btn = $("btnRunOcr");
    setButtonLoading(btn, true, "Mendeteksi...");

    try {
      let fileToSend = null;

      if (state.ocrMode === "upload") {
        if (!state.ocrFile) {
          showToast("Silakan unggah gambar atau pilih gambar contoh dulu.", "error");
          return;
        }
        fileToSend = state.ocrFile;
      } else if (state.ocrMode === "draw") {
        if (!state.canvasHasInk) {
          showToast("Kanvas masih kosong. Silakan tulis huruf/angka dulu.", "error");
          return;
        }
        const blob = await canvasToBlob();
        fileToSend = new File([blob], "kanvas_tulis.png", { type: "image/png" });
      } else {
        const text = $("ocrGenText").value.trim();
        if (!text) {
          showToast("Masukkan karakter atau kalimat terlebih dahulu.", "error");
          return;
        }
        const genRes = await fetch("/api/ocr/generate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            text,
            font_size: Number($("ocrGenSize").value),
            dark_mode: $("ocrGenDark").checked,
            auto_detect: false,
            detect_spaces: $("ocrDetectSpaces").checked,
          }),
        });
        if (!genRes.ok) {
          const err = await genRes.json();
          throw new Error(err.detail || "Gagal membuat gambar teks.");
        }
        const genData = await genRes.json();
        const blob = dataUrlToBlob(genData.image_b64);
        fileToSend = new File([blob], "teks_uji.png", { type: "image/png" });
      }

      const fd = new FormData();
      fd.append("file", fileToSend);
      fd.append("polarity", $("ocrPolarity").value);
      fd.append("denoise", $("ocrDenoise").checked ? "true" : "false");
      fd.append("detect_spaces", $("ocrDetectSpaces").checked ? "true" : "false");
      fd.append("min_height", $("ocrMinHeight").value);

      const res = await fetch("/api/ocr/predict", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal mendeteksi karakter.");

      state.ocrLastResult = data;
      renderOcrResult(data);
      showToast(
        data.total_chars > 0
          ? `Berhasil mendeteksi ${data.total_chars} karakter!`
          : "Tidak ada karakter terdeteksi. Coba ubah opsi polaritas.",
        data.total_chars > 0 ? "success" : "info"
      );
    } catch (err) {
      showToast(err.message || "Terjadi kesalahan saat deteksi.", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  }

  function renderOcrResult(data) {
    $("ocrEmptyCard").classList.add("hidden");
    $("ocrResultWrap").classList.remove("hidden");
    $("btnUseOcrCover").classList.remove("hidden");

    $("ocrMetaSummary").textContent =
      `${data.filename || "citra"} • ${data.width}×${data.height}px • ${data.total_chars} karakter • ${data.line_count} baris`;

    $("ocrSvmText").innerHTML = renderColorizedText(data.svm_text);
    $("ocrKnnText").innerHTML = renderColorizedText(data.knn_text);
    $("ocrSvmConf").textContent = `Rata-rata ${data.avg_svm_confidence}%`;
    $("ocrKnnConf").textContent = `Rata-rata ${data.avg_knn_confidence}%`;

    const strip = $("ocrAgreementStrip");
    if (data.total_chars === 0) {
      strip.className = "agreement-strip diff";
      $("ocrAgreementText").textContent = "Tidak ada kontur karakter yang terdeteksi pada gambar ini.";
      $("ocrAgreementRate").textContent = "0%";
    } else if (data.agreement) {
      strip.className = "agreement-strip same";
      $("ocrAgreementText").textContent = "Status: Kedua model menghasilkan tebakan yang SAMA.";
      $("ocrAgreementRate").textContent = `${data.agreement_count}/${data.total_chars} (100%)`;
    } else {
      strip.className = "agreement-strip diff";
      $("ocrAgreementText").textContent = "Status: Hasil kedua model BERBEDA pada beberapa karakter.";
      $("ocrAgreementRate").textContent = `${data.agreement_count}/${data.total_chars} (${data.agreement_rate}%)`;
    }

    renderOcrStageImage();
    renderCharGroups(data);
    renderCharGrid(data.characters || []);
  }

  function renderColorizedText(text) {
    if (!text) return `<span style="color:var(--text-muted)">(kosong)</span>`;
    return Array.from(text)
      .map((ch) => {
        if (ch === "\n") return "\n";
        if (/[0-9]/.test(ch)) return `<span class="tok-digit">${escapeHtml(ch)}</span>`;
        if (/[A-Za-z]/.test(ch)) return `<span class="tok-letter">${escapeHtml(ch)}</span>`;
        return escapeHtml(ch);
      })
      .join("");
  }

  function getGroups(data, modelKey) {
    if (data?.groups?.[modelKey]) return data.groups[modelKey];
    const chars = data?.characters || [];
    const letters = [];
    const digits = [];
    chars.forEach((c) => {
      const ch = modelKey === "knn" ? c.knn_pred : c.svm_pred;
      if (/^[0-9]$/.test(ch)) digits.push(ch);
      else letters.push(ch);
    });
    return {
      letters,
      digits,
      letters_text: letters.join(""),
      digits_text: digits.join(""),
      letter_count: letters.length,
      digit_count: digits.length,
    };
  }

  function renderCharGroups(data) {
    const grp = getGroups(data, state.ocrGroupModel);
    $("groupLetterCount").textContent = `${grp.letter_count} huruf`;
    $("groupDigitCount").textContent = `${grp.digit_count} angka`;

    $("groupLetterText").textContent = grp.letters_text || "(tidak ada huruf)";
    $("groupDigitText").textContent = grp.digits_text || "(tidak ada angka)";

    $("groupLetterChips").innerHTML = grp.letters.length
      ? grp.letters.map((ch) => `<span class="type-chip letter">${escapeHtml(ch)}</span>`).join("")
      : `<span class="card-subtitle">—</span>`;

    $("groupDigitChips").innerHTML = grp.digits.length
      ? grp.digits.map((ch) => `<span class="type-chip digit">${escapeHtml(ch)}</span>`).join("")
      : `<span class="card-subtitle">—</span>`;
  }

  function renderOcrStageImage() {
    const data = state.ocrLastResult;
    if (!data) return;
    const map = {
      type: { src: data.annotated_type_b64 || data.annotated_compare_b64, legend: "Biru (H:) = Huruf (A–Z) • Oranye (A:) = Angka (0–9)" },
      compare: { src: data.annotated_compare_b64, legend: "Hijau = Kedua model sama • Oranye = Berbeda (SVM|KNN)" },
      svm: { src: data.annotated_svm_b64, legend: "Bounding box & prediksi model SVM (RBF)" },
      knn: { src: data.annotated_knn_b64, legend: "Bounding box & prediksi model KNN (k=3)" },
      binary: { src: data.binary_b64, legend: "Hasil binarisasi Otsu (input untuk segmentasi kontur)" },
      original: { src: data.original_b64, legend: "Gambar input asli sebelum prapemrosesan" },
    };
    const item = map[state.ocrActiveView] || map.type;
    $("ocrStageImg").src = item.src;
    $("ocrViewLegend").textContent = item.legend;
  }

  function renderCharGrid(chars) {
    const grid = $("ocrCharGrid");
    const inspector = $("ocrCharInspector");
    if (!chars.length) {
      grid.innerHTML = `<div class="card-subtitle">Tidak ada karakter untuk ditampilkan.</div>`;
      inspector.classList.add("hidden");
      return;
    }

    const filter = state.ocrCharFilter || "all";
    const indexed = chars
      .map((c, i) => ({ c, i, cType: c.svm_type || (/^[0-9]$/.test(c.svm_pred) ? "angka" : "huruf") }))
      .filter(({ c, cType }) => {
        if (filter === "huruf") return cType === "huruf";
        if (filter === "angka") return cType === "angka";
        if (filter === "diff") return !c.match;
        return true;
      });

    if (!indexed.length) {
      grid.innerHTML = `<div class="card-subtitle">Tidak ada karakter pada kategori filter ini.</div>`;
      inspector.classList.add("hidden");
      return;
    }

    grid.innerHTML = indexed
      .map(({ c, i, cType }) => {
        const isDigit = cType === "angka";
        const typeCls = isDigit ? "digit" : "letter";
        const typeLabel = isDigit ? "ANGKA" : "HURUF";
        return `
        <button type="button" class="char-tile is-${typeCls} ${c.match ? "" : "diff"}" data-char-idx="${i}">
          <span class="type-tag ${typeCls}">${typeLabel}</span>
          <div class="char-tile-imgs">
            <img src="${c.roi_b64}" alt="ROI ${escapeHtml(c.svm_pred)}" />
            <img src="${c.hog_b64}" alt="HOG ${escapeHtml(c.svm_pred)}" />
          </div>
          <div class="char-tile-preds">
            <span class="p-svm">${escapeHtml(c.svm_pred)}</span>
            <span style="color:var(--text-muted);font-weight:500">|</span>
            <span class="p-knn">${escapeHtml(c.knn_pred)}</span>
          </div>
          <div class="char-tile-sub">#${i + 1} • B${c.line}</div>
        </button>`;
      })
      .join("");

    grid.querySelectorAll(".char-tile").forEach((tile) => {
      tile.addEventListener("click", () => {
        const idx = Number(tile.dataset.charIdx);
        selectCharInspector(idx);
      });
    });

    const firstDiff = indexed.find(({ c }) => !c.match);
    selectCharInspector(firstDiff ? firstDiff.i : indexed[0].i);
  }

  function selectCharInspector(idx) {
    const chars = state.ocrLastResult?.characters || [];
    const c = chars[idx];
    if (!c) return;
    state.ocrSelectedChar = idx;

    $("ocrCharGrid").querySelectorAll(".char-tile").forEach((t) => {
      t.classList.toggle("active", Number(t.dataset.charIdx) === idx);
    });

    const svmType = c.svm_type || (/^[0-9]$/.test(c.svm_pred) ? "angka" : "huruf");
    const knnType = c.knn_type || (/^[0-9]$/.test(c.knn_pred) ? "angka" : "huruf");
    const sCls = svmType === "angka" ? "digit" : "letter";
    const kCls = knnType === "angka" ? "digit" : "letter";
    const sameType = svmType === knnType;
    $("inspMetaBar").innerHTML = `
      <span>Karakter #${idx + 1} (Baris ${c.line})</span>
      <span class="type-tag ${sCls}" style="margin:0">SVM: ${svmType === "angka" ? "ANGKA" : "HURUF"} (${escapeHtml(c.svm_pred)})</span>
      ${sameType ? "" : `<span class="type-tag ${kCls}" style="margin:0">KNN: ${knnType === "angka" ? "ANGKA" : "HURUF"} (${escapeHtml(c.knn_pred)})</span>`}
    `;

    $("ocrCharInspector").classList.remove("hidden");
    $("inspRoiImg").src = c.roi_b64;
    $("inspHogImg").src = c.hog_b64;

    const renderTop3 = (list, color) =>
      (list || [])
        .map(
          (item) => `
          <div class="top3-row">
            <strong>${escapeHtml(item.label)}</strong>
            <div class="top3-bar"><span style="width:${Math.max(2, item.confidence)}%;background:${color}"></span></div>
            <span style="text-align:right;color:var(--text-secondary)">${item.confidence.toFixed(1)}%</span>
          </div>`
        )
        .join("");

    $("inspSvmTop3").innerHTML = renderTop3(c.svm_top3, "var(--svm)");
    $("inspKnnTop3").innerHTML = renderTop3(c.knn_top3, "var(--knn)");
  }

  // ---------- TAB 2: Stego Embed Logic ----------
  async function setEmbedFile(file) {
    state.embedFile = file;
    const url = URL.createObjectURL(file);
    $("embedPreviewImg").src = url;
    $("embedFileMeta").textContent = `${file.name} • ${formatBytes(file.size)}`;
    $("embedDropEmpty").classList.add("hidden");
    $("embedDropPreview").classList.remove("hidden");
    $("embedDropzone").classList.add("has-file");

    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/stego/capacity", { method: "POST", body: fd });
      const info = await res.json();
      if (res.ok) {
        state.embedCapacity = info;
        $("embedFileMeta").textContent = `${file.name} • ${info.width}×${info.height}px (${info.format})`;
        updateCapacityMeter();
      }
    } catch {
      state.embedCapacity = null;
    }
  }

  function updateCapacityMeter() {
    const msg = $("secretMessageInput").value;
    const encoder = new TextEncoder();
    const msgBytes = encoder.encode(msg).length;
    $("msgCharCount").textContent = `${msg.length} karakter • ${msgBytes} byte`;
    $("capUsedBytes").textContent = `${msgBytes} byte + ${DELIMITER_BYTES} byte delimiter`;

    const bar = $("capProgressBar");
    if (!state.embedCapacity) {
      $("capMaxBytes").textContent = "Maks: pilih gambar";
      $("capPercentLabel").textContent = "0%";
      bar.style.width = "0%";
      bar.className = "progress-fill";
      return;
    }

    const maxBytes = state.embedCapacity.max_message_bytes;
    const totalMax = maxBytes + DELIMITER_BYTES;
    const usedTotal = msgBytes + DELIMITER_BYTES;
    const pct = totalMax > 0 ? Math.min(100, (usedTotal / totalMax) * 100) : 100;

    $("capMaxBytes").textContent = `Maks: ${maxBytes.toLocaleString("id-ID")} byte`;
    $("capPercentLabel").textContent = msgBytes > maxBytes ? "MELEBIHI!" : `${pct < 0.01 && msgBytes > 0 ? "<0.01" : pct.toFixed(2)}%`;
    bar.style.width = `${msgBytes === 0 ? 0 : Math.max(2, pct)}%`;
    bar.className =
      msgBytes > maxBytes
        ? "progress-fill danger"
        : pct > 75
        ? "progress-fill warn"
        : "progress-fill";
  }

  function initEmbedTab() {
    bindDropzone($("embedDropzone"), $("embedFileInput"), setEmbedFile);
    $("secretMessageInput").addEventListener("input", updateCapacityMeter);

    document.querySelectorAll("[data-msg-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("secretMessageInput").value = btn.dataset.msgPreset;
        updateCapacityMeter();
      });
    });

    $("btnUseOcrCover").addEventListener("click", async () => {
      const src = state.ocrLastResult?.original_b64;
      if (src) {
        const file = new File([dataUrlToBlob(src)], "gambar_ocr.png", { type: "image/png" });
        await setEmbedFile(file);
        showToast("Gambar dari tab OCR digunakan sebagai sampul.", "info");
      } else if (state.ocrFile) {
        await setEmbedFile(state.ocrFile);
      }
    });

    $("btnRunEmbed").addEventListener("click", runEmbed);

    // Comparison view switcher
    $("embedViewPills").querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        const mode = pill.dataset.eview;
        $("embedViewPills").querySelectorAll(".view-pill").forEach((p) =>
          p.classList.toggle("active", p === pill)
        );
        $("embedViewSlider").classList.toggle("hidden", mode !== "slider");
        $("embedViewSide").classList.toggle("hidden", mode !== "side");
        $("embedViewDiff").classList.toggle("hidden", mode !== "diff");
        const hints = {
          slider: "Geser garis untuk membandingkan Asli vs Stego",
          side: "Perbandingan berdampingan Citra Asli dan Citra Stego",
          diff: "Area emerald/cyan adalah lokasi piksel yang bit LSB-nya dimodifikasi",
        };
        $("embedViewHint").textContent = hints[mode] || "";
        if (mode === "slider") syncCompareSlider();
      });
    });

    // Before/After Slider
    const range = $("cmpRange");
    range.addEventListener("input", syncCompareSlider);
    window.addEventListener("resize", () => {
      if (!$("embedViewSlider").classList.contains("hidden")) syncCompareSlider();
    });

    $("btnDownloadStego").addEventListener("click", () => {
      const res = state.embedLastResult;
      if (!res) return;
      const a = document.createElement("a");
      a.href = res.stego_image_b64;
      a.download = res.output_filename || "stego_image.png";
      a.click();
      showToast(`Mengunduh ${res.output_filename}...`, "success");
    });

    $("btnTestExtract").addEventListener("click", async () => {
      const res = state.embedLastResult;
      if (!res) return;
      const blob = dataUrlToBlob(res.stego_image_b64);
      const file = new File([blob], res.output_filename || "stego_image.png", { type: "image/png" });
      setExtractFile(file);
      switchTab("extract");
      await runExtract();
    });
  }

  function syncCompareSlider() {
    const val = Number($("cmpRange").value);
    const slider = $("embedViewSlider");
    const stegoImg = $("cmpStegoImg");
    const origImg = $("cmpOrigImg");
    const overlay = $("cmpOverlay");
    const handle = $("cmpHandle");

    if (!stegoImg.clientWidth) return;
    overlay.style.width = `${val}%`;
    handle.style.left = `${val}%`;
    origImg.style.width = `${stegoImg.clientWidth}px`;
    origImg.style.height = `${stegoImg.clientHeight}px`;
    origImg.style.position = "absolute";
    origImg.style.left = "0px";
    origImg.style.top = "0px";
  }

  async function runEmbed() {
    if (!state.embedFile) {
      return showToast("Pilih gambar sampul terlebih dahulu.", "error");
    }
    const message = $("secretMessageInput").value;
    if (!message.trim()) {
      return showToast("Masukkan karakter atau kalimat rahasia.", "error");
    }

    const btn = $("btnRunEmbed");
    setButtonLoading(btn, true, "Menyisipkan...");
    try {
      const fd = new FormData();
      fd.append("file", state.embedFile);
      fd.append("message", message);

      const res = await fetch("/api/stego/embed", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal menyisipkan pesan.");

      state.embedLastResult = data;
      renderEmbedResult(data);
      showToast("Pesan berhasil disisipkan ke dalam gambar!", "success");
    } catch (err) {
      showToast(err.message || "Gagal menyisipkan pesan.", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  }

  function renderEmbedResult(data) {
    $("embedEmptyCard").classList.add("hidden");
    $("embedResultWrap").classList.remove("hidden");

    $("embedResultFilename").textContent =
      `${data.output_filename} • ${data.width}×${data.height}px • Kapasitas terpakai ${data.capacity_used_percent}%`;

    const banner = $("embedRoundtripBanner");
    if (data.roundtrip_ok) {
      banner.className = "alert success";
      $("embedRoundtripText").innerHTML =
        `<strong>Verifikasi Baca Ulang: BERHASIL.</strong> Pesan asli dan pesan terbaca identik sempurna.`;
    } else {
      banner.className = "alert warn";
      $("embedRoundtripText").innerHTML =
        `<strong>Perhatian:</strong> Pesan baca ulang berbeda dari pesan asli.`;
    }

    $("embedKpiPsnr").textContent = data.psnr_db != null ? `${data.psnr_db} dB` : "∞ dB";
    $("embedKpiMse").textContent = data.mse.toFixed(6);
    $("embedKpiPixels").textContent = `${data.modified_pixels.toLocaleString("id-ID")} px`;
    $("embedKpiBits").textContent = `${data.total_bits_embedded.toLocaleString("id-ID")} bit`;

    $("cmpStegoImg").src = data.stego_image_b64;
    $("cmpOrigImg").src = data.original_image_b64;
    $("sbsOrigImg").src = data.original_image_b64;
    $("sbsStegoImg").src = data.stego_image_b64;
    $("diffMapImg").src = data.diff_map_b64;
    $("embedBitsPreview").textContent = formatBitsGrouped(data.binary_preview);

    $("cmpRange").value = "50";
    $("cmpStegoImg").onload = () => setTimeout(syncCompareSlider, 30);
    setTimeout(syncCompareSlider, 80);
  }

  // ---------- TAB 3: Stego Extract Logic ----------
  function setExtractFile(file) {
    state.extractFile = file;
    const url = URL.createObjectURL(file);
    $("extractPreviewImg").src = url;
    $("extractFileMeta").textContent = `${file.name} • ${formatBytes(file.size)}`;
    $("extractDropEmpty").classList.add("hidden");
    $("extractDropPreview").classList.remove("hidden");
    $("extractDropzone").classList.add("has-file");
  }

  function initExtractTab() {
    bindDropzone($("extractDropzone"), $("extractFileInput"), setExtractFile);
    $("btnRunExtract").addEventListener("click", runExtract);

    $("btnCopyExtracted").addEventListener("click", () =>
      copyText(state.extractLastResult?.message, "Pesan rahasia")
    );
    $("btnSpeakExtracted").addEventListener("click", () =>
      speakText(state.extractLastResult?.message)
    );
    $("btnDownloadTxt").addEventListener("click", () => {
      const msg = state.extractLastResult?.message;
      if (!msg) return showToast("Tidak ada pesan untuk diunduh.", "info");
      const blob = new Blob([msg], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "pesan_terbaca.txt";
      a.click();
    });
    $("btnExtractedToOcr").addEventListener("click", () => {
      const msg = state.extractLastResult?.message;
      if (!msg) return showToast("Belum ada pesan terbaca.", "info");
      $("ocrGenText").value = msg.toUpperCase();
      switchTab("ocr");
      document.querySelector('[data-ocr-mode="type"]').click();
      showToast("Pesan dipindahkan ke tab Ketik → Gambar OCR!", "info");
    });
  }

  async function runExtract() {
    if (!state.extractFile) {
      return showToast("Unggah file citra stego (.png) terlebih dahulu.", "error");
    }

    const btn = $("btnRunExtract");
    setButtonLoading(btn, true, "Membaca LSB...");
    try {
      const fd = new FormData();
      fd.append("file", state.extractFile);
      const res = await fetch("/api/stego/extract", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Gagal membaca citra stego.");

      state.extractLastResult = data;
      renderExtractResult(data);
      showToast(
        data.found ? "Pesan rahasia berhasil ditemukan!" : "Delimiter ###END### tidak ditemukan.",
        data.found ? "success" : "info"
      );
    } catch (err) {
      showToast(err.message || "Gagal mengekstrak pesan.", "error");
    } finally {
      setButtonLoading(btn, false);
    }
  }

  function renderExtractResult(data) {
    $("extractEmptyCard").classList.add("hidden");
    $("extractResultWrap").classList.remove("hidden");

    const warnBox = $("extractWarningBox");
    if (data.warning) {
      warnBox.classList.remove("hidden");
      warnBox.textContent = data.warning;
    } else {
      warnBox.classList.add("hidden");
    }

    const box = $("extractDecodedBox");
    if (data.found) {
      box.className = "decoded-box";
      $("extractStatusLabel").textContent = `Pesan Ditemukan (Delimiter ${data.delimiter} Valid)`;
      $("extractDecodedText").textContent = data.message;
    } else {
      box.className = "decoded-box empty";
      $("extractStatusLabel").textContent = "Pesan Tidak Ditemukan";
      $("extractDecodedText").textContent = data.fallback_text;
    }

    $("extKpiChars").textContent = data.char_count;
    $("extKpiWords").textContent = data.word_count;
    $("extKpiBytes").textContent = data.message_bytes;
    $("extKpiDim").textContent = `${data.format} • ${data.width}×${data.height}`;
    $("extractBitsPreview").textContent = formatBitsGrouped(data.lsb_sample_bits);
  }

  // ---------- TAB 4: Evaluation & Architecture ----------
  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics");
      if (!res.ok) {
        $("evalUnavailableAlert").classList.remove("hidden");
        $("evalContent").classList.add("hidden");
        return;
      }
      const m = await res.json();
      state.metrics = m;
      $("evalUnavailableAlert").classList.add("hidden");
      $("evalContent").classList.remove("hidden");
      renderEvaluation(m);
    } catch {
      $("evalUnavailableAlert").classList.remove("hidden");
      $("evalContent").classList.add("hidden");
    }
  }

  function renderEvaluation(m) {
    $("evalSvmAcc").textContent = `${m.svm.accuracy}%`;
    $("evalKnnAcc").textContent = `${m.knn.accuracy}%`;
    $("evalSamples").textContent = `${m.train_samples.toLocaleString("id-ID")} / ${m.test_samples.toLocaleString("id-ID")}`;
    $("evalHogDim").textContent = `${m.num_classes} kelas • ${m.hog_params.feature_dim} dim`;

    if (m.dataset_source) {
      $("evalDatasetChipRow").innerHTML = `
        <span class="chip">${escapeHtml(m.dataset_source)}</span>
        <span class="chip">Dilatih: ${escapeHtml((m.trained_at || "").replace("T", " "))}</span>
      `;
    }

    renderBarChart(m);
    renderConfusions(m);
    renderClassTable(m);
  }

  function renderBarChart(m) {
    const svg = $("evalBarChart");
    const groups = [
      { label: "Akurasi", svm: m.svm.accuracy, knn: m.knn.accuracy },
      { label: "Macro F1", svm: m.svm.macro_f1, knn: m.knn.macro_f1 },
      { label: "Weighted F1", svm: m.svm.weighted_f1, knn: m.knn.weighted_f1 },
    ];

    const allVals = groups.flatMap((g) => [g.svm, g.knn]);
    const minVal = Math.min(...allVals);
    const yMin = minVal >= 91 ? 90 : Math.max(0, Math.floor((minVal - 4) / 5) * 5);
    const yMax = 100;
    const chartTop = 28;
    const chartBottom = 200;
    const chartH = chartBottom - chartTop;
    const mapY = (val) => {
      const clamped = Math.max(yMin, Math.min(yMax, val));
      return chartBottom - ((clamped - yMin) / (yMax - yMin)) * chartH;
    };

    const step = (yMax - yMin) <= 12 ? 2 : 5;
    let grid = "";
    for (let v = yMin; v <= yMax; v += step) {
      const y = mapY(v);
      grid += `
        <line x1="44" y1="${y}" x2="438" y2="${y}" stroke="var(--border)" stroke-dasharray="${v === yMin ? "" : "3,3"}" />
        <text x="36" y="${y + 4}" text-anchor="end" font-size="11" fill="var(--text-muted)" font-family="var(--font-mono)">${v}%</text>
      `;
    }

    let bars = "";
    groups.forEach((g, idx) => {
      const cx = 115 + idx * 128;
      const bw = 36;
      const ySvm = mapY(g.svm);
      const yKnn = mapY(g.knn);
      bars += `
        <rect x="${cx - bw - 3}" y="${ySvm}" width="${bw}" height="${chartBottom - ySvm}" rx="6" fill="var(--svm)" />
        <text x="${cx - bw / 2 - 3}" y="${ySvm - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--svm)" font-family="var(--font-mono)">${g.svm.toFixed(2)}%</text>
        <rect x="${cx + 3}" y="${yKnn}" width="${bw}" height="${chartBottom - yKnn}" rx="6" fill="var(--knn)" />
        <text x="${cx + bw / 2 + 3}" y="${yKnn - 6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="var(--knn)" font-family="var(--font-mono)">${g.knn.toFixed(2)}%</text>
        <text x="${cx}" y="${chartBottom + 20}" text-anchor="middle" font-size="12" font-weight="700" fill="var(--text)">${g.label}</text>
      `;
    });

    const legend = `
      <rect x="148" y="232" width="12" height="12" rx="3" fill="var(--svm)" />
      <text x="165" y="242" font-size="11.5" font-weight="600" fill="var(--text-secondary)">SVM (RBF) • ${m.svm.train_time_sec}s</text>
      <rect x="276" y="232" width="12" height="12" rx="3" fill="var(--knn)" />
      <text x="293" y="242" font-size="11.5" font-weight="600" fill="var(--text-secondary)">KNN (k=3) • ${m.knn.train_time_sec}s</text>
    `;

    svg.innerHTML = grid + bars + legend;
  }

  function renderConfusions(m) {
    const svmTop = (m.svm.top_confusions || []).slice(0, 3);
    const knnTop = (m.knn.top_confusions || []).slice(0, 3);
    const rows = [];
    svmTop.forEach((p) => {
      rows.push(`
        <div class="confusion-row">
          <span class="confusion-pair"><span class="chip svm">SVM</span> ${escapeHtml(p.actual)} → ${escapeHtml(p.predicted)}</span>
          <span style="font-family:var(--font-mono);color:var(--text-secondary)">${p.count} kesalahan</span>
        </div>`);
    });
    knnTop.forEach((p) => {
      rows.push(`
        <div class="confusion-row">
          <span class="confusion-pair"><span class="chip knn">KNN</span> ${escapeHtml(p.actual)} → ${escapeHtml(p.predicted)}</span>
          <span style="font-family:var(--font-mono);color:var(--text-secondary)">${p.count} kesalahan</span>
        </div>`);
    });
    $("evalConfusionList").innerHTML =
      rows.join("") || `<div class="card-subtitle">Tidak ada kesalahan klasifikasi pada data uji!</div>`;
  }

  function renderClassTable(m) {
    const knnMap = new Map((m.knn.per_class || []).map((r) => [r.label, r]));
    const filter = state.evalFilter;
    const rows = (m.svm.per_class || []).filter((s) => {
      const k = knnMap.get(s.label) || s;
      if (filter === "digits") return /^[0-9]$/.test(s.label);
      if (filter === "letters") return /^[A-Z]$/.test(s.label);
      if (filter === "imperfect") return s.f1 < 100 || k.f1 < 100;
      return true;
    });

    const bar = (val, color) =>
      `<span class="mini-bar"><span style="width:${val}%;background:${color}"></span></span>`;

    $("evalTableBody").innerHTML = rows
      .map((s) => {
        const k = knnMap.get(s.label) || { precision: 0, recall: 0, f1: 0 };
        const imperfect = s.f1 < 100 || k.f1 < 100;
        return `
          <tr class="${imperfect ? "warn-row" : ""}">
            <td><strong>${escapeHtml(s.label)}</strong></td>
            <td>${s.support}</td>
            <td>${s.precision.toFixed(1)}%</td>
            <td>${s.recall.toFixed(1)}%</td>
            <td>${s.f1.toFixed(1)}% ${bar(s.f1, "var(--svm)")}</td>
            <td>${k.precision.toFixed(1)}%</td>
            <td>${k.recall.toFixed(1)}%</td>
            <td>${k.f1.toFixed(1)}% ${bar(k.f1, "var(--knn)")}</td>
          </tr>`;
      })
      .join("");
  }

  function initEvalTab() {
    $("evalClassFilter").querySelectorAll(".view-pill").forEach((pill) => {
      pill.addEventListener("click", () => {
        state.evalFilter = pill.dataset.filter;
        $("evalClassFilter").querySelectorAll(".view-pill").forEach((p) =>
          p.classList.toggle("active", p === pill)
        );
        if (state.metrics) renderClassTable(state.metrics);
      });
    });
  }

  // ---------- Clipboard Image Paste Support ----------
  function initPasteSupport() {
    window.addEventListener("paste", (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (!file) return;
          if (state.activeTab === "ocr") {
            document.querySelector('[data-ocr-mode="upload"]').click();
            setOcrFile(file);
            showToast("Gambar ditempel dari clipboard!", "success");
          } else if (state.activeTab === "embed") {
            setEmbedFile(file);
            showToast("Gambar sampul ditempel dari clipboard!", "success");
          } else if (state.activeTab === "extract") {
            setExtractFile(file);
            showToast("Citra stego ditempel dari clipboard!", "success");
          }
          break;
        }
      }
    });
  }

  // ---------- Bootstrap ----------
  function init() {
    initTheme();
    initTabs();
    initOcrTab();
    initEmbedTab();
    initExtractTab();
    initEvalTab();
    initPasteSupport();
    $("btnReloadModels").addEventListener("click", reloadModels);
    loadStatus();
    loadSamples();
  }

  document.addEventListener("DOMContentLoaded", init);
})();
