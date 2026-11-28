from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from pathlib import Path
import uuid
from model_utils import load_trained_model, predict_logo, MODEL_PATH

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = Path("uploads")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "gif"}
app.config["UPLOAD_FOLDER"].mkdir(exist_ok=True)

model = None

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    global model
    result = None
    error = None
    image_url = None

    if request.method == "POST":
        file = request.files.get("logo")
        if not file or not file.filename:
            error = "Please choose a logo image."
        elif not allowed_file(file.filename):
            error = "Unsupported file type. Use PNG, JPG, JPEG, BMP, or GIF."
        elif not MODEL_PATH.exists():
            error = "The trained model was not found. First add your dataset and run: python train.py"
        else:
            try:
                if model is None:
                    model = load_trained_model()
                suffix = Path(secure_filename(file.filename)).suffix.lower()
                saved_name = f"{uuid.uuid4().hex}{suffix}"
                saved_path = app.config["UPLOAD_FOLDER"] / saved_name
                file.save(saved_path)
                label, confidence = predict_logo(model, saved_path)
                result = {
                    "label": label,
                    "confidence": round(confidence * 100, 2),
                    "message": (
                        "The model classified this image as genuine."
                        if label == "Genuine"
                        else "The model classified this image as fake."
                    )
                }
                image_url = f"/uploads/{saved_name}"
            except Exception as exc:
                error = f"Prediction failed: {exc}"

    return render_template("index.html", result=result, error=error, image_url=image_url)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="Image is too large. Maximum upload size is 10 MB."), 413

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
