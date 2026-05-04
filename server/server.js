const express  = require("express");
const multer   = require("multer");
const path     = require("path");
const fs       = require("fs");
const { exec } = require("child_process");

const app    = express();
const PORT   = 3000;
const UPLOAD = path.join(__dirname, "uploads");

if (!fs.existsSync(UPLOAD)) fs.mkdirSync(UPLOAD);

// ── Static files ──────────────────────────────────────────────────────────────
app.use(express.static(path.join(__dirname, "public")));
app.use("/uploads", express.static(UPLOAD));

// ── Multer config ─────────────────────────────────────────────────────────────
const storage = multer.diskStorage({
  destination: (_, __, cb) => cb(null, UPLOAD),
  filename:    (_, file, cb) => cb(null, `${Date.now()}${path.extname(file.originalname)}`),
});
const upload = multer({
  storage,
  fileFilter: (_, file, cb) => {
    const allowed = /jpeg|jpg|png|gif/;
    cb(null, allowed.test(path.extname(file.originalname).toLowerCase()));
  },
  limits: { fileSize: 10 * 1024 * 1024 }, // 10MB
});

// ── Caption route ─────────────────────────────────────────────────────────────
app.post("/caption", upload.single("image"), (req, res) => {
  if (!req.file) return res.status(400).json({ error: "No image uploaded" });

  const imgPath = req.file.path;
  // Call Python inference script
  const cmd = `python ../model/inference.py "${imgPath}"`;

  exec(cmd, { cwd: __dirname }, (err, stdout, stderr) => {
    // Cleanup uploaded file after inference
    fs.unlink(imgPath, () => {});

    if (err) {
      console.error("Python error:", stderr);
      return res.status(500).json({ error: "Model inference failed", detail: stderr });
    }

    try {
      const result = JSON.parse(stdout.trim());
      res.json(result);
    } catch (e) {
      res.status(500).json({ error: "Failed to parse model output", raw: stdout });
    }
  });
});

// ── Health check ──────────────────────────────────────────────────────────────
app.get("/health", (_, res) => res.json({ status: "ok" }));

app.listen(PORT, () => console.log(`Server running at http://localhost:${PORT}`));
