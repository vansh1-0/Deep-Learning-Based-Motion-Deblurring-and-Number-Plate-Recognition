from __future__ import annotations

from pathlib import Path
import json
import uuid

from flask import Flask, render_template, request, send_file
from werkzeug.utils import secure_filename

from src.image_pipeline import ANPRImagePipeline
from src.pipeline import ANPRPipeline


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "outputs"
UPLOAD_ROOT = OUTPUT_ROOT / "web_uploads"
ALLOWED_EXTENSIONS = {
    "jpg", "jpeg", "png", "bmp", "webp",
    "mp4", "avi", "mov", "mkv", "webm",
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024


def is_allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def output_url(path: str | None) -> str | None:
    if not path:
        return None
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(ROOT)
    except ValueError:
        return None
    return "/files/" + relative.as_posix()


def prepare_results(results: list[dict]) -> list[dict]:
    prepared = []
    for result in results:
        item = dict(result)
        item["paths"] = {
            name: output_url(path)
            for name, path in (result.get("paths") or {}).items()
        }
        prepared.append(item)
    return prepared


@app.route("/", methods=["GET", "POST"])
def index():
    results = None
    error = None
    filename = None
    if request.method == "POST":
        uploaded = request.files.get("media")
        if uploaded is None or not uploaded.filename:
            error = "Choose an image or video first."
        elif not is_allowed(uploaded.filename):
            error = "Unsupported file type. Use an image or video file."
        else:
            extension = Path(uploaded.filename).suffix.lower()
            name = secure_filename(Path(uploaded.filename).stem) or "upload"
            filename = f"{name}_{uuid.uuid4().hex[:8]}{extension}"
            UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
            input_path = UPLOAD_ROOT / filename
            uploaded.save(input_path)
            try:
                weights = ROOT / "models" / "detector" / "best.pt"
                if extension in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    pipeline = ANPRImagePipeline(weights=str(weights))
                else:
                    pipeline = ANPRPipeline(weights=str(weights))
                results = prepare_results(pipeline.run(str(input_path)))
            except Exception as exc:
                error = str(exc)
    return render_template("index.html", results=results, error=error, filename=filename)


@app.route("/files/<path:relative_path>")
def files(relative_path: str):
    target = (ROOT / relative_path).resolve()
    try:
        target.relative_to(ROOT)
    except ValueError:
        return "Not found", 404
    if not target.is_file():
        return "Not found", 404
    return send_file(target)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
