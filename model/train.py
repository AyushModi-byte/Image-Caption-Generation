"""
Step 2: Train the CNN+LSTM model
Run: python train.py
"""

import os, pickle, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from model import ImageCaptioningModel

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_SIZE  = 256
HIDDEN_SIZE = 512
NUM_EPOCHS  = 10
BATCH_SIZE  = 32
LR          = 3e-4
MAX_LEN     = 30
DATA_DIR    = "./data"
IMAGES_DIR  = "./flickr8k/Images"
SAVE_PATH   = "./data/model.pth"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Dataset ───────────────────────────────────────────────────────────────────
class Flickr8kDataset(Dataset):
    def __init__(self, captions, word2idx, images_dir, transform, max_len=MAX_LEN):
        self.transform  = transform
        self.word2idx   = word2idx
        self.images_dir = images_dir
        self.data = []
        for img_name, caps in captions.items():
            for cap in caps:
                self.data.append((img_name, cap))

    def __len__(self): return len(self.data)

    def __getitem__(self, idx):
        img_name, cap = self.data[idx]
        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        tokens = ["<start>"] + cap.split() + ["<end>"]
        ids    = [self.word2idx.get(t, self.word2idx["<unk>"]) for t in tokens]
        ids    = ids[:MAX_LEN] + [0] * max(0, MAX_LEN - len(ids))
        return image, torch.tensor(ids, dtype=torch.long)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    with open(f"{DATA_DIR}/word2idx.pkl", "rb") as f: word2idx = pickle.load(f)
    with open(f"{DATA_DIR}/idx2word.pkl", "rb") as f: idx2word = pickle.load(f)
    with open(f"{DATA_DIR}/captions.pkl", "rb") as f: captions = pickle.load(f)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset    = Flickr8kDataset(captions, word2idx, IMAGES_DIR, transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                            num_workers=2, pin_memory=True)

    model     = ImageCaptioningModel(EMBED_SIZE, HIDDEN_SIZE, len(word2idx)).to(DEVICE)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print(f"Training on {len(dataset)} samples...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        for i, (images, captions_t) in enumerate(dataloader):
            images, captions_t = images.to(DEVICE), captions_t.to(DEVICE)
            outputs = model(images, captions_t)       # (B, seq, vocab)
            loss    = criterion(
                outputs.reshape(-1, len(word2idx)),
                captions_t.reshape(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()
            if (i + 1) % 100 == 0:
                print(f"  Epoch [{epoch+1}/{NUM_EPOCHS}] Step [{i+1}/{len(dataloader)}] "
                      f"Loss: {loss.item():.4f}")

        scheduler.step()
        avg = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{NUM_EPOCHS}] Avg Loss: {avg:.4f}")

    torch.save({
        "model_state": model.state_dict(),
        "word2idx":    word2idx,
        "idx2word":    idx2word,
        "embed_size":  EMBED_SIZE,
        "hidden_size": HIDDEN_SIZE,
    }, SAVE_PATH)
    print(f"Model saved to {SAVE_PATH}")

if __name__ == "__main__":
    main()
