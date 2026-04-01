// main.js - ASL Smart Learning Platform

// ===================== Theme Manager =====================
class ThemeManager {
  constructor() {
    this.theme = localStorage.getItem("theme") || "light"
    this.init()
  }

  init() {
    this.applyTheme()
    this.bindEvents()
  }

  applyTheme() {
    document.documentElement.setAttribute("data-theme", this.theme);

    const themeToggle = document.getElementById("themeToggle");
    if (themeToggle) {
        const icon = themeToggle.querySelector("i");
        if (icon) {
            icon.className = this.theme === "dark"
                ? "fas fa-sun"
                : "fas fa-moon";
        }
    }
}

  toggleTheme() {
    this.theme = this.theme === "light" ? "dark" : "light"
    localStorage.setItem("theme", this.theme)
    this.applyTheme()
  }

  bindEvents() {
    const themeToggle = document.getElementById("themeToggle")
    if (themeToggle) themeToggle.addEventListener("click", () => this.toggleTheme())
  }
}

// ===================== Navigation Manager =====================
class NavigationManager {
  constructor() { this.init() }

  init() {
    this.bindEvents()
    this.setActiveLink()
  }

  bindEvents() {
    const hamburger = document.getElementById("hamburger")
    const navMenu = document.querySelector(".nav-menu")
    if (hamburger && navMenu) {
      hamburger.addEventListener("click", () => {
        navMenu.classList.toggle("active")
        hamburger.classList.toggle("active")
      })
    }
    document.addEventListener("click", (e) => {
      if (navMenu && !navMenu.contains(e.target) && !hamburger.contains(e.target)) {
        navMenu.classList.remove("active")
        hamburger.classList.remove("active")
      }
    })
  }

  setActiveLink() {
    const currentPath = window.location.pathname
    document.querySelectorAll(".nav-link").forEach((link) => {
      link.classList.remove("active")
      if (link.getAttribute("href") === currentPath) link.classList.add("active")
    })
  }
}

// ===================== Camera Manager =====================
class CameraManager {
  constructor() {
    this.stream = null
    this.interval = null
    this.history = []
    this.init()
  }

  init() {
    const startCamera = document.getElementById("startCamera")
    const stopCamera = document.getElementById("stopCamera")
    if (startCamera) startCamera.addEventListener("click", () => this.startCamera("webcam"))
    if (stopCamera) stopCamera.addEventListener("click", () => this.stopCamera())
  }

  async startCamera(videoElementId) {
    const video = document.getElementById(videoElementId)
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video: true })
      video.srcObject = this.stream
      video.play()
      document.getElementById("startCamera").style.display = "none"
      document.getElementById("stopCamera").style.display = "inline-flex"
      this.updateStatus("Recording", "success")
      this.startDetectionLoop(videoElementId)
    } catch (err) {
      console.error("Camera error:", err)
      this.updateStatus("Camera Error", "error")
      alert("Unable to access camera. Please check permissions.")
    }
  }

  stopCamera() {
    if (this.stream) this.stream.getTracks().forEach(track => track.stop())
    this.stream = null
    if (this.interval) clearInterval(this.interval)
    this.interval = null

    document.querySelectorAll("video").forEach(v => v.srcObject = null)
    document.getElementById("startCamera").style.display = "inline-flex"
    document.getElementById("stopCamera").style.display = "none"
    this.updateStatus("Stopped", "warning")
  }

  updateStatus(text, type) {
    const statusIndicator = document.getElementById("statusIndicator")
    if (statusIndicator) {
      statusIndicator.innerHTML = `<i class="fas fa-circle"></i> ${text}`
      statusIndicator.className = `status-indicator ${type}`
    }
  }

  startDetectionLoop(videoElementId) {
    const video = document.getElementById(videoElementId);
    const translatedText = document.getElementById("translatedText");

    let isProcessing = false;

    this.interval = setInterval(async () => {
        if (isProcessing) return;
        isProcessing = true;

        try {
            // ✅ Stop if stream not available
            if (!this.stream) {
                clearInterval(this.interval);
                return;
            }

            // ✅ CRITICAL FIX: Check video readiness
            if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
                isProcessing = false;
                return;
            }

            // ✅ Create canvas safely
            const canvas = document.createElement("canvas");
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;

            const ctx = canvas.getContext("2d");
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

            const dataURL = canvas.toDataURL("image/jpeg");

            // ✅ API call
            const res = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ image: dataURL }),
            });

            const result = await res.json();

            // ✅ Safe DOM update
            if (result.prediction && translatedText) {
                translatedText.innerHTML = `<p>${result.prediction}</p>`;
                this.updateConfidence(Math.round(result.confidence));
                this.addToHistory(result.prediction);
            }

        } catch (err) {
            console.error("Prediction error:", err);
        }

        isProcessing = false;

    }, 1500); // ✅ stable interval
}

updateConfidence(value) {
    const bar = document.getElementById("confidenceBar")
    const text = document.getElementById("confidenceText")
    if (bar) bar.style.width = value + "%"
    if (text) text.textContent = value + "%"
}

addToHistory(prediction) {
    const historyList = document.getElementById("historyList")
    if (!historyList) return
    const li = document.createElement("div")
    li.className = "history-item"
    li.innerHTML = `<span class="history-text">${prediction}</span><span class="history-time">Just now</span>`
    historyList.insertBefore(li, historyList.firstChild)

    while (historyList.children.length > 5)
        historyList.removeChild(historyList.lastChild)
}

// ===================== Voice Manager =====================
class VoiceManager {
  constructor() { this.init() }

  init() {
    const playVoice = document.getElementById("playVoice")
    const copyText = document.getElementById("copyText")
    if (playVoice) playVoice.addEventListener("click", () => this.playVoice())
    if (copyText) copyText.addEventListener("click", () => this.copyText())
  }

  playVoice() {
    const translatedText = document.getElementById("translatedText")
    if (!translatedText || !("speechSynthesis" in window)) return
    const text = translatedText.textContent.trim()
    if (!text || text === "Start signing to see translation here...") return
    const utter = new SpeechSynthesisUtterance(text)
    utter.rate = 0.8
    utter.pitch = 1
    window.speechSynthesis.speak(utter)
  }

  copyText() {
    const translatedText = document.getElementById("translatedText")
    if (!translatedText) return
    const text = translatedText.textContent.trim()
    if (!text || text === "Start signing to see translation here...") return
    navigator.clipboard.writeText(text).then(() => {
      const copyBtn = document.getElementById("copyText")
      const orig = copyBtn.innerHTML
      copyBtn.innerHTML = '<i class="fas fa-check"></i> Copied!'
      setTimeout(() => { copyBtn.innerHTML = orig }, 2000)
    })
  }
}

// ===================== Initialize Platform =====================
document.addEventListener("DOMContentLoaded", () => {
  new ThemeManager()
  new NavigationManager()
  if (document.getElementById("webcam")) {
    new CameraManager();
  }
  new VoiceManager()
})
