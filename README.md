# 🚗 AI-Enhanced Car Damage Detection & Cost Estimation

![Python](https://img.shields.io/badge/Python-3.10-blue?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Object%20Detection-00FFFF?style=flat-square)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> Upload a car photo → the app detects visible damage, classifies severity, and estimates repair or replacement cost. Built as an MCA mini project.

---

## 🧠 How It Works

1. **Upload car images** — one or multiple photos of the damaged vehicle
2. **YOLO detects damage** — locates damaged parts (bonnet, bumper, door, fender etc.) with bounding boxes
3. **CNN classifies severity** — each detected damage is classified as Minor, Moderate, or Severe
4. **Cost is estimated** — rule-based logic maps damage type + severity to repair/replacement cost
5. **Internal damage** — user can describe internal damage (engine, brakes, airbags etc.) in text, which is parsed and costed separately

---

## ✨ Features

- Upload multiple car images for analysis
- YOLO-based external damage detection with bounding box overlay
- CNN-based severity classification (Minor / Moderate / Severe)
- Rule-based cost estimation for 13 popular Indian car models
- Internal damage analysis via text input
- Vehicle history analysis
- Heatmap overlay showing damage zones
- Total estimated repair/replacement cost summary

---

## 🚘 Supported Vehicles

Honda City · Suzuki Swift · Hyundai i20 · Tata Nexon · Mahindra XUV300 · Hyundai Creta · Toyota Corolla · Ford EcoSport · Hyundai Venue · Maruti Dzire · Tata Altroz · Kia Sonet · Renault Triber

---

## 🗂️ Project Structure

```
ai-car-damage-detection/
├── app.py                        # Main Streamlit app
├── run_app.py                    # App runner
├── trainingmodel.py              # YOLO model training
├── models/
│   ├── imagebest.pt              # Trained YOLO model
│   ├── severity_classifier.keras # Trained CNN severity model
│   └── evaluate_severity_model.py
├── scripts/
│   ├── text_damage_extractor.py  # Internal damage text parser
│   └── history_analyzer.py      # Vehicle history analyser
└── .gitignore
```

---

## 🚀 Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/aparnna-c/AI-Enhanced-Car-Damage-Detection-Cost-Estimation.git
cd AI-Enhanced-Car-Damage-Detection-Cost-Estimation
```

**2. Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 🛠️ Tech Stack

- **Python 3.10**
- **Streamlit** — web app framework
- **YOLOv8 (Ultralytics)** — external damage detection
- **TensorFlow / Keras** — CNN severity classifier
- **OpenCV** — image processing and heatmap overlay
- **PIL** — image handling

---

## 👩‍💻 Author

**Aparnna C**
MCA Student — Government Engineering College, Thrissur
[LinkedIn](https://linkedin.com/in/aparnna-c) · [GitHub](https://github.com/aparnna-c)

---

## 📄 License

This project is licensed under the MIT License.
