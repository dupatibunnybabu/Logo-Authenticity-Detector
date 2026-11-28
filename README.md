# Logo Detection Using CNN (VGG16)

A local Python project based on the supplied project report. It trains a VGG16 transfer-learning model to classify logo images as **Fake** or **Genuine**, then provides a small Flask web page for uploading and predicting images.

## 1. Requirements

- Python 3.10 or 3.11 recommended
- Visual Studio Code
- Internet connection for the first VGG16 ImageNet weights download
- A labeled image dataset

## 2. Project structure

```text
Logo_Detection_CNN/
├── app.py
├── train.py
├── model_utils.py
├── requirements.txt
├── README.md
├── dataset/
│   ├── fake/
│   └── genuine/
├── models/
├── uploads/
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## 3. Add your dataset

Put your training images into the correct folders:

- `dataset/fake/` — fake or altered logo images
- `dataset/genuine/` — genuine logo images

Supported training formats: JPG, JPEG, PNG and BMP. Both folders must contain images. The report recommends at least 20 images total; in practice, use many more balanced, correctly labeled images for meaningful results.

## 4. Open in VS Code

1. Extract the ZIP file.
2. In VS Code choose **File → Open Folder** and select `Logo_Detection_CNN`.
3. Open **Terminal → New Terminal**.

## 5. Create a virtual environment

Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.venv\\Scripts\\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\\Scripts\\activate.bat
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Train the model

After adding images to both dataset folders, run:

```bash
python train.py
```

The trained model is saved as:

`models/vgg_logo_model.keras`

The first training run may download VGG16 ImageNet weights and can take time. Training needs a working TensorFlow-compatible Python environment.

## 7. Start the web application

```bash
python app.py
```

Open this address in your browser:

`http://127.0.0.1:5000`

Choose a logo image and click **Analyze logo**.

## Notes

- The model uses the label mapping `fake = 0`, `genuine = 1`.
- A sigmoid output of 0.5 or higher is classified as Genuine.
- The confidence displayed is the model's confidence in its selected class; it is not proof that a brand or product is authentic.
- Prediction requires a trained model. If the model file is missing, train it first.
- The source report's sample had a few code issues (including a missing validation-label split variable and an incomplete VGG16 input shape). This folder uses corrected local equivalents and replaces Google Colab upload/Drive code with local folders and a browser upload page.
- Do not commit your dataset, uploaded images, virtual environment, or trained model to a public repository unless you have permission to share them.
