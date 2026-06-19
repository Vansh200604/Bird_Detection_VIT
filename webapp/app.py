from __future__ import annotations

import base64
import io
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image
import torch
import timm
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
PHASE2_CKPT = CHECKPOINT_DIR / "vit_main_phase2_best.pth"
PHASE1_CKPT = CHECKPOINT_DIR / "vit_main_phase1_best.pth"


def _resolve_checkpoint() -> Path:
    if PHASE2_CKPT.exists():
        return PHASE2_CKPT
    if PHASE1_CKPT.exists():
        return PHASE1_CKPT
    raise FileNotFoundError(
        "No checkpoint found. Expected one of: "
        f"{PHASE2_CKPT.name}, {PHASE1_CKPT.name} in {CHECKPOINT_DIR}"
    )


class BirdPredictor:
    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = _resolve_checkpoint()
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        class_to_idx = self.checkpoint.get("class_to_idx")
        if not class_to_idx:
            raise KeyError("Checkpoint missing 'class_to_idx'.")

        self.idx_to_class = {v: k for k, v in class_to_idx.items()}
        self.model_name = self.checkpoint.get("model_name", "vit_tiny_patch16_224")
        self.image_size = int(self.checkpoint.get("image_size", 224))

        self.model = timm.create_model(
            self.model_name,
            pretrained=False,
            num_classes=len(self.idx_to_class),
        )
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def predict_topk(self, image_bytes: bytes, top_k: int = 3) -> list[dict[str, float | str]]:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        x = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1).squeeze(0)

        top_probs, top_idxs = torch.topk(probs, k=min(top_k, len(self.idx_to_class)))
        results: list[dict[str, float | str]] = []
        for p, i in zip(top_probs.cpu().tolist(), top_idxs.cpu().tolist()):
            results.append(
                {
                    "class_name": self.idx_to_class[int(i)],
                    "probability": float(p),
                }
            )
        return results


app = Flask(__name__)
predictor = BirdPredictor()


@app.route("/")
def index() -> str:
    return render_template(
        "index.html",
        model_name=predictor.model_name,
        checkpoint_name=predictor.checkpoint_path.name,
        image_size=predictor.image_size,
        device=str(predictor.device),
    )


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model": predictor.model_name,
            "checkpoint": predictor.checkpoint_path.name,
            "image_size": predictor.image_size,
            "device": str(predictor.device),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded."}), 400

    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    image_bytes = image_file.read()
    if not image_bytes:
        return jsonify({"error": "Uploaded image is empty."}), 400

    try:
        predictions = predictor.predict_topk(image_bytes=image_bytes, top_k=3)
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500

    image_b64 = base64.b64encode(image_bytes).decode("utf-8")
    return jsonify(
        {
            "predictions": predictions,
            "preview": f"data:image/jpeg;base64,{image_b64}",
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
