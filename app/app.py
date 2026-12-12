import io, json, os
import torch
from flask import Flask, request, jsonify
from PIL import Image
from torchvision import models, transforms

BASE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(2)

with open(os.path.join(BASE, "metrics.json")) as f:
    METRICS = json.load(f)

ckpt = torch.load(os.path.join(BASE, "model.pt"), map_location="cpu")
CLASSES = ckpt["classes"]
model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(2048, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

tf = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = Flask(__name__)

@app.get("/accuracy")
def accuracy():
    keys = ["accuracy", "model_version", "trained_on_batch",
            "gpus", "train_minutes", "student_id"]
    return jsonify({k: METRICS[k] for k in keys})

@app.post("/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "send file in field 'image'"}), 400
    try:
        img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
    except Exception:
        return jsonify({"error": "invalid image"}), 400
    with torch.no_grad():
        p = torch.softmax(model(tf(img).unsqueeze(0)), dim=1)[0]
    conf, idx = p.max(0)
    return jsonify({"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)})

@app.get("/")
def home():
    return jsonify({"status": "ok"})
