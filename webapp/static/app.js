const form = document.getElementById("predict-form");
const input = document.getElementById("image-input");
const dropZone = document.getElementById("drop-zone");
const uploadText = document.getElementById("upload-text");
const statusEl = document.getElementById("status");
const resultGrid = document.getElementById("result-grid");
const previewEl = document.getElementById("preview");
const predictionsList = document.getElementById("predictions-list");
const button = document.getElementById("predict-btn");

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.style.color = isError ? "#8a1a1a" : "#274737";
}

function renderPredictions(predictions) {
  predictionsList.innerHTML = "";
  predictions.forEach((item, idx) => {
    const li = document.createElement("li");
    const rank = document.createElement("span");
    rank.textContent = `#${idx + 1} ${item.class_name}`;

    const prob = document.createElement("span");
    prob.className = "prob";
    prob.textContent = `${(item.probability * 100).toFixed(2)}%`;

    li.appendChild(rank);
    li.appendChild(prob);
    predictionsList.appendChild(li);
  });
}

input.addEventListener("change", () => {
  const file = input.files?.[0];
  uploadText.textContent = file ? file.name : "Drop image here or click to browse";
});

["dragenter", "dragover"].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  });
});

dropZone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  const dt = new DataTransfer();
  dt.items.add(file);
  input.files = dt.files;
  uploadText.textContent = file.name;
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const file = input.files?.[0];
  if (!file) {
    setStatus("Please choose an image first.", true);
    return;
  }

  const formData = new FormData();
  formData.append("image", file);

  button.disabled = true;
  setStatus("Running prediction...");

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    previewEl.src = data.preview;
    renderPredictions(data.predictions);
    resultGrid.classList.remove("hidden");
    setStatus("Prediction complete.");
  } catch (err) {
    setStatus(err.message || "Prediction failed.", true);
  } finally {
    button.disabled = false;
  }
});
