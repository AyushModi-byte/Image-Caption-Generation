const fileInput      = document.getElementById("fileInput");
const dropArea       = document.getElementById("dropArea");
const uploadZone     = document.getElementById("uploadZone");
const previewSection = document.getElementById("previewSection");
const previewImg     = document.getElementById("previewImg");
const emotionBadge   = document.getElementById("emotionBadge");
const generateBtn    = document.getElementById("generateBtn");
const resetBtn       = document.getElementById("resetBtn");
const resultSection  = document.getElementById("resultSection");
const loader         = document.getElementById("loader");
const captionCards   = document.getElementById("captionCards");
const rawCaption     = document.getElementById("rawCaption");
const emotionCaption = document.getElementById("emotionCaption");
const emotionLabel   = document.getElementById("emotionLabel");
const cardEmotion    = document.querySelector(".card--emotion");

let selectedFile = null;

// ── File selection ────────────────────────────────────────────────────────────
fileInput.addEventListener("change", e => handleFile(e.target.files[0]));

dropArea.addEventListener("click", () => fileInput.click());

dropArea.addEventListener("dragover",  e => { e.preventDefault(); dropArea.classList.add("drag-over"); });
dropArea.addEventListener("dragleave", ()  => dropArea.classList.remove("drag-over"));
dropArea.addEventListener("drop", e => {
  e.preventDefault();
  dropArea.classList.remove("drag-over");
  handleFile(e.dataTransfer.files[0]);
});

function handleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  selectedFile = file;
  previewImg.src = URL.createObjectURL(file);
  uploadZone.classList.add("hidden");
  previewSection.classList.remove("hidden");
  resultSection.classList.add("hidden");
  captionCards.classList.add("hidden");
  emotionBadge.className = "emotion-badge";
}

// ── Reset ─────────────────────────────────────────────────────────────────────
resetBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewSection.classList.add("hidden");
  resultSection.classList.add("hidden");
  uploadZone.classList.remove("hidden");
});

// ── Generate ──────────────────────────────────────────────────────────────────
generateBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  generateBtn.disabled = true;
  resultSection.classList.remove("hidden");
  loader.classList.remove("hidden");
  captionCards.classList.add("hidden");

  const form = new FormData();
  form.append("image", selectedFile);

  try {
    const res  = await fetch("/caption", { method: "POST", body: form });
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    showResult(data);
  } catch (err) {
    loader.classList.add("hidden");
    alert("Error: " + err.message);
  } finally {
    generateBtn.disabled = false;
  }
});

function showResult({ raw_caption, emotion, emotion_caption }) {
  // Set captions
  rawCaption.textContent     = raw_caption     || "—";
  emotionCaption.textContent = emotion_caption || "—";

  // Emotion badge
  emotionBadge.textContent = emotion;
  emotionBadge.className   = `emotion-badge show ${emotion}`;

  // Emotion card styling
  cardEmotion.className    = `card card--emotion ${emotion}`;
  emotionLabel.textContent = `${capitalize(emotion)} Caption`;

  // Show
  loader.classList.add("hidden");
  captionCards.classList.remove("hidden");
}

function capitalize(s) { return s.charAt(0).toUpperCase() + s.slice(1); }
