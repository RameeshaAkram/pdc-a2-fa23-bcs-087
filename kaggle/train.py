import os, json, time, random, csv, fnmatch
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

QUICK = False        # True = chhota smoke test, False = asli run
STUDENT_ID = "FA23-BCS-087"
FIRST_EPOCHS, RETRAIN_EPOCHS, EXTRA_TRAIN = 16, 5, 30000
OUT = "/kaggle/working"
T_START = time.time()

def find_files(pattern):
    """/kaggle/input mein file dhoondo (images/ aur meta/ folders skip)."""
    hits = []
    for d, dirs, files in os.walk("/kaggle/input"):
        if "images" in dirs: dirs.remove("images")
        if os.path.basename(d) == "meta": dirs[:] = []; continue
        hits += [os.path.join(d, f) for f in files if fnmatch.fnmatch(f, pattern)]
    return sorted(hits)

IMG_DIR = next(os.path.join(d, "images") for d, dirs, _ in os.walk("/kaggle/input")
               if "images" in dirs and "__MACOSX" not in d)

train_ids = open(find_files("train.txt")[0]).read().split()
test_ids  = open(find_files("test.txt")[0]).read().split()
classes   = sorted({i.split("/")[0] for i in train_ids})
cls2idx   = {c: i for i, c in enumerate(classes)}
assert len(classes) == 101

ckpts   = find_files("model.pt")
RETRAIN = len(ckpts) > 0
n_gpus  = torch.cuda.device_count()
print("GPUs:", n_gpus, "| mode:", "RETRAIN" if RETRAIN else "FIRST RUN")

# ---------- data ----------
if RETRAIN:
    batch_file = find_files("batch_*.csv")[-1]
    batch_name = os.path.splitext(os.path.basename(batch_file))[0]
    with open(batch_file) as f:
        batch = [(r["image_id"].strip(), cls2idx[r["label"].strip()]) for r in csv.DictReader(f)]
    extra = random.sample(train_ids, EXTRA_TRAIN)
    train_s = batch + [(i, cls2idx[i.split("/")[0]]) for i in extra]
    epochs, lr = RETRAIN_EPOCHS, 0.005
    print(f"batch {batch_name}: {len(batch)} rows + {len(extra)} from train.txt")
else:
    batch_name = "none"
    train_s = [(i, cls2idx[i.split("/")[0]]) for i in train_ids]
    epochs, lr = FIRST_EPOCHS, 0.02
test_s = [(i, cls2idx[i.split("/")[0]]) for i in test_ids]

if QUICK:
    train_s = random.sample(train_s, 2000); test_s = random.sample(test_s, 1000); epochs = 1

norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_train = transforms.Compose([transforms.RandomResizedCrop(224),
                               transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
tf_eval  = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                               transforms.ToTensor(), norm])

class Food(Dataset):
    def __init__(self, samples, tf): self.s, self.tf = samples, tf
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        iid, y = self.s[i]
        return self.tf(Image.open(f"{IMG_DIR}/{iid}.jpg").convert("RGB")), y

BS = 64 * max(n_gpus, 1)
dl_train = DataLoader(Food(train_s, tf_train), batch_size=BS, shuffle=True, num_workers=4,
                      pin_memory=True, drop_last=True, persistent_workers=True)
dl_test  = DataLoader(Food(test_s, tf_eval), batch_size=BS * 2, shuffle=False,
                      num_workers=4, pin_memory=True)

# ---------- model ----------
model = models.resnet50(weights=None if RETRAIN else models.ResNet50_Weights.IMAGENET1K_V2)
model.fc = nn.Linear(2048, len(classes))
if RETRAIN:
    model.load_state_dict(torch.load(ckpts[0], map_location="cpu")["state_dict"])
model = model.cuda().to(memory_format=torch.channels_last)
net = nn.DataParallel(model) if n_gpus > 1 else model

opt   = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(dl_train),
                                            pct_start=0.15 if not RETRAIN else 0.1)
scaler = torch.amp.GradScaler("cuda")
crit   = nn.CrossEntropyLoss(label_smoothing=0.1)

def evaluate():
    net.eval(); ok = n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for x, y in dl_test:
            x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
            ok += (net(x).argmax(1).cpu() == y).sum().item(); n += len(y)
    return ok / n

# ---------- train ----------
epoch_secs = []
for ep in range(epochs):
    net.train(); t0 = time.time(); tot = 0.0; k = 0
    for x, y in dl_train:
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = crit(net(x), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item(); k += 1
    epoch_secs.append(round(time.time() - t0, 1))
    print(f"epoch {ep+1}/{epochs}  loss {tot/k:.3f}  time {epoch_secs[-1]}s", flush=True)

acc = evaluate()
minutes = round((time.time() - T_START) / 60, 1)
print(f"TOP-1 ACCURACY on test.txt: {acc:.4f}   total {minutes} min")

# ---------- save ----------
torch.save({"state_dict": model.state_dict(), "classes": classes}, f"{OUT}/model.pt")
print("model.pt saved", flush=True)

if RETRAIN:
    with open(find_files("metrics.json")[0]) as f:
        metrics = json.load(f)   # gpus, train_minutes same rahenge
    metrics.update(accuracy=round(acc, 4), trained_on_batch=batch_name, student_id=STUDENT_ID)
    # model_version Jenkins set karega (build-$BUILD_NUMBER)
else:
    metrics = dict(accuracy=round(acc, 4), model_version="build-1", trained_on_batch="none",
                   gpus=n_gpus, train_minutes=minutes, student_id=STUDENT_ID,
                   epoch_seconds=epoch_secs)

with open(f"{OUT}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print("metrics.json saved:", metrics, flush=True)
