# Projects
All the projects that I have developed

# Neon Caption Studio

A Flask-based image captioning app with a unique neon UI and production-oriented features.

## Features

- Top-3 AI captions for each image.
- Style modes: `plain`, `formal`, `social`, `seo`.
- Detail modes: `short`, `detailed`.
- Drag-and-drop uploads with preview.
- Share / copy / download caption output.
- SQLite-backed caption history (survives restarts).
- Request timeout, rate limiting, and content validation.
- Upload file size limit and periodic upload cleanup.
- Model warmup on startup for faster first request.

## Local Run

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app. If you do not yet have Flickr8k data or model weights, the app will still run and produce a placeholder caption.

On PowerShell:

```powershell
$env:FLICKR8K_CAPTIONS_FILE = 'C:\path\to\Flickr8k.token.txt'
python app.py
```

On Command Prompt:

```cmd
set FLICKR8K_CAPTIONS_FILE=C:\path\to\Flickr8k.token.txt
python app.py
```

4. Open:

`http://127.0.0.1:5000`

## Docker Run

Build:

```bash
docker build -t neon-caption-studio .
```

Run:

```bash
docker run --rm -p 5000:5000 neon-caption-studio
```

Open:

`http://127.0.0.1:5000`

## Deployment Notes

- Use `gunicorn` behind a reverse proxy (Nginx/Caddy) for VM deployments.
- For Render or Railway:
  - Build command: `pip install -r requirements.txt`
  - Start command: `gunicorn --bind 0.0.0.0:$PORT app:app`
- Persist storage if you need long-term uploaded image retention.

## Stronger Model Evaluation (Next Step)

For quality benchmarking later, compare current model against:

- `Salesforce/blip-image-captioning-large`
- `microsoft/git-large-coco`

Track:

- caption relevance
- object accuracy
- hallucination rate
- inference latency
