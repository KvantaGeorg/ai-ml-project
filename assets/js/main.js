// Mobile nav
const toggle = document.querySelector(".nav-toggle");
const links = document.querySelector(".nav-links");
toggle.addEventListener("click", () => {
  const open = links.classList.toggle("open");
  toggle.setAttribute("aria-expanded", open);
});
links.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => links.classList.remove("open")));

// ---- OCR demo ----
// Baseline: Tesseract.js running in the browser.
// To use your own model, replace `recognize()` with a fetch() to your API, e.g.:
//   const form = new FormData(); form.append("image", file);
//   const res = await fetch("http://localhost:8000/predict", { method: "POST", body: form });
//   return await res.json(); // { text, confidence }

const fileInput = document.getElementById("file");
const dropzone = document.getElementById("dropzone");
const preview = document.getElementById("preview");
const hint = document.getElementById("drop-hint");
const runBtn = document.getElementById("run");
const output = document.getElementById("output");
const status = document.getElementById("status");
const meta = document.getElementById("meta");
const progress = document.querySelector(".progress");
const bar = document.getElementById("bar");
const lang = document.getElementById("lang");

let currentFile = null;

function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  currentFile = file;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  hint.hidden = true;
  runBtn.disabled = false;
  status.textContent = `Ready: ${file.name}`;
}

fileInput.addEventListener("change", (e) => loadFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); })
);
dropzone.addEventListener("drop", (e) => loadFile(e.dataTransfer.files[0]));

async function recognize(file, language) {
  const { data } = await Tesseract.recognize(file, language, {
    logger: (m) => {
      status.textContent = m.status;
      if (m.status === "recognizing text") bar.style.width = `${Math.round(m.progress * 100)}%`;
    },
  });
  return { text: data.text, confidence: data.confidence / 100 };
}

runBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  runBtn.disabled = true;
  progress.hidden = false;
  bar.style.width = "0";
  output.value = "";
  meta.textContent = "";
  const t0 = performance.now();
  try {
    const { text, confidence } = await recognize(currentFile, lang.value);
    const ms = Math.round(performance.now() - t0);
    output.value = text.trim() || "(no text found)";
    status.textContent = "Done ✓";
    meta.textContent = `confidence: ${(confidence * 100).toFixed(1)}% · time: ${ms} ms · chars: ${text.trim().length}`;
  } catch (err) {
    console.error(err);
    status.textContent = "Error: " + err.message;
  } finally {
    runBtn.disabled = false;
    progress.hidden = true;
  }
});
