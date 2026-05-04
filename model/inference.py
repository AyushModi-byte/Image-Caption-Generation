"""
Inference — BLIP pretrained captioning + Emotion-Aware layer
Used by Node backend via: python inference.py <image_path>
"""

import sys, json, re, random
import numpy as np
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration

DEVICE     = torch.device("cpu")
MODEL_NAME = "Salesforce/blip-image-captioning-base"

# ── Emotion Word Bank (adjectives, not adverbs) ───────────────────────────────
EMOTION_WORDS = {
    "joyful": ["joyful", "cheerful", "vibrant"],
    "calm":   ["serene", "peaceful", "tranquil"],
    "tense":  ["dramatic", "intense", "striking"],
    "warm":   ["warm", "cozy", "gentle"],
}

# ── Emotion Detection ─────────────────────────────────────────────────────────
def detect_emotion(image: Image.Image) -> str:
    img_rgb    = np.array(image.resize((64, 64)).convert("RGB"), dtype=float)
    warmth     = img_rgb[..., 0].mean() - img_rgb[..., 2].mean()
    brightness = img_rgb.mean() / 255.0

    if warmth > 20 and brightness > 0.45:
        return "joyful"
    elif warmth > 10 and brightness <= 0.45:
        return "warm"
    elif warmth <= 20 and brightness > 0.45:
        return "calm"
    else:
        return "tense"

# ── Emotion Injection (grammatically correct) ─────────────────────────────────
def inject_emotion(caption: str, emotion: str) -> str:
    adj     = random.choice(EMOTION_WORDS[emotion])
    caption = caption.strip().rstrip(".")

    # "a painting of X"  →  "a vibrant painting of X"
    # "a cat on a mat"   →  "a serene cat on a mat"
    match = re.match(r'^(a\s+)(\w+)(\s+.+)$', caption, re.IGNORECASE)
    if match:
        return f"{match.group(1)}{adj} {match.group(2)}{match.group(3)}."

    # "two dogs playing" → "two dogs playing, in a joyful scene"
    return f"{caption}, in a {adj} scene."

# ── Load BLIP ─────────────────────────────────────────────────────────────────
def load_model():
    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model     = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()
    return processor, model

# ── Predict ───────────────────────────────────────────────────────────────────
def predict(image_path: str):
    processor, model = load_model()

    image  = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        out     = model.generate(**inputs, max_new_tokens=30)
        raw_cap = processor.decode(out[0], skip_special_tokens=True)

    emotion     = detect_emotion(image)
    emotion_cap = inject_emotion(raw_cap, emotion)

    print(json.dumps({
        "raw_caption":     raw_cap,
        "emotion":         emotion,
        "emotion_caption": emotion_cap,
    }))

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "No image path provided"}))
        sys.exit(1)
    predict(sys.argv[1])
