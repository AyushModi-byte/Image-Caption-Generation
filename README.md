# VisionVoice — Emotion-Aware Image Captioning

> **Neural Networks Course Project** | CNN + LSTM + Emotion Heuristic Layer

![Demo](https://img.shields.io/badge/status-working-brightgreen) ![Python](https://img.shields.io/badge/python-3.10-blue) ![Node](https://img.shields.io/badge/node-18+-green)

---

## 🧠 What It Does

Upload any image → get two captions:

| Caption Type | Example |
|---|---|
| **Base Caption** | `a painting of a cat reaching its paw to a hand` |
| **Emotion Caption** | `a vibrant painting of a cat reaching its paw to a hand` |

The emotion (Joyful / Calm / Tense / Warm) is detected from the image's **color temperature and brightness** — no extra model needed.

---

## 🏗️ Architecture

```
Image
  └─► BLIP (Salesforce/blip-image-captioning-base)
            └─► Base Caption
  └─► Color Heuristic (RGB analysis)
            └─► Emotion Tag
                    └─► Emotion-Aware Caption
```

**Novelty:** Emotion-aware caption rewriting using image color analysis — warm/bright → joyful, cool/bright → calm, dark → tense.

---

## 📁 Project Structure

```
image-captioning/
├── model/
│   ├── model.py          ← CNN+LSTM architecture (reference)
│   ├── prepare_data.py   ← Flickr8k data prep
│   ├── train.py          ← Training script
│   ├── inference.py      ← BLIP inference + emotion layer
│   └── requirements.txt
└── server/
    ├── server.js         ← Node/Express backend
    ├── package.json
    └── public/
        ├── index.html
        ├── css/style.css
        └── js/app.js
```

---

## ⚡ Quick Start

### 1. Python Setup
```bash
cd model/
pip install -r requirements.txt
```

### 2. Node Setup
```bash
cd server/
npm install
node server.js
```

### 3. Open Browser
Visit **http://localhost:3000** — upload an image and generate captions!

> First run downloads BLIP model (~1GB, one time only)

---

## 🛠️ Tech Stack

- **Python** — PyTorch, HuggingFace Transformers (BLIP), Pillow
- **Backend** — Node.js, Express, Multer
- **Frontend** — HTML, CSS, Vanilla JS

---

## 📚 Reference

- BLIP: [Salesforce/BLIP](https://github.com/salesforce/BLIP)
- Dataset: [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k)