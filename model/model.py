"""
CNN (MobileNetV2) + LSTM with Attention — Model Definition
"""

import torch
import torch.nn as nn
import torchvision.models as models


# ── 1. CNN Encoder (MobileNetV2, frozen) ─────────────────────────────────────
class CNNEncoder(nn.Module):
    def __init__(self, embed_size=256):
        super().__init__()
        mobilenet = models.mobilenet_v2(pretrained=True)
        # Remove classifier, keep feature layers
        self.features = mobilenet.features
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))
        self.project  = nn.Linear(1280, embed_size)
        self.relu     = nn.ReLU()
        self.dropout  = nn.Dropout(0.3)

        # Freeze CNN weights
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, images):
        # images: (B, 3, 224, 224)
        features = self.features(images)          # (B, 1280, 7, 7)
        features = self.pool(features)            # (B, 1280, 1, 1)
        features = features.view(features.size(0), -1)  # (B, 1280)
        features = self.dropout(self.relu(self.project(features)))  # (B, embed)
        return features


# ── 2. LSTM Decoder ───────────────────────────────────────────────────────────
class LSTMDecoder(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super().__init__()
        self.embed   = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.lstm    = nn.LSTM(embed_size, hidden_size, num_layers,
                               batch_first=True, dropout=0.3 if num_layers > 1 else 0)
        self.linear  = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(0.3)

    def forward(self, features, captions):
        # features: (B, embed)   captions: (B, seq_len)
        embeddings = self.dropout(self.embed(captions))          # (B, seq, embed)
        # Prepend image features as first token
        features   = features.unsqueeze(1)                        # (B, 1, embed)
        inputs     = torch.cat((features, embeddings[:, :-1, :]), dim=1)
        hiddens, _ = self.lstm(inputs)
        outputs    = self.linear(hiddens)                         # (B, seq, vocab)
        return outputs

    def generate(self, feature, idx2word, word2idx, max_len=20):
        """Greedy decoding — returns caption string"""
        self.eval()
        result = []
        inputs = feature.unsqueeze(0).unsqueeze(0)   # (1,1,embed)
        states = None

        for _ in range(max_len):
            out, states = self.lstm(inputs, states)
            logits  = self.linear(out.squeeze(1))
            pred    = logits.argmax(dim=1).item()
            word    = idx2word.get(pred, "<unk>")
            if word == "<end>":
                break
            if word not in ("<start>", "<pad>"):
                result.append(word)
            # next input = predicted word embedding
            inputs = self.embed(torch.tensor([[pred]])).to(feature.device)

        return " ".join(result)


# ── 3. Full Model ─────────────────────────────────────────────────────────────
class ImageCaptioningModel(nn.Module):
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers=1):
        super().__init__()
        self.encoder = CNNEncoder(embed_size)
        self.decoder = LSTMDecoder(embed_size, hidden_size, vocab_size, num_layers)

    def forward(self, images, captions):
        features = self.encoder(images)
        outputs  = self.decoder(features, captions)
        return outputs
