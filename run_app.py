import streamlit as st
from PIL import Image
import numpy as np
import cv2
import os
import sys
from ultralytics import YOLO
from tensorflow.keras.models import load_model# history_analyzer.py
import re

# List of all external and internal parts
PARTS = [
    "bonnet", "bumper", "dickey", "door", "fender", "light", "windshield",
    "engine", "gearbox", "radiator", "battery", "suspension",
    "airbags", "brakes", "transmission", "fuel pump", "alternator",
    "clutch", "axle", "coolant", "steering", "piston", "valve"
]

def extract_history_issues(history_text):
    """
    Parses vehicle history text and extracts issues per part.
    
    Returns:
        dict: {part_name: issue_description}
        
    Rules:
        - Only returns parts in the PARTS list
        - Captures the first relevant sentence mentioning the part
        - Case-insensitive
        - Ignores parts not mentioned
    """
    history_text = history_text.lower()
    issues = {}

    # Split into sentences for finer-grain extraction
    sentences = re.split(r'[.!?]', history_text)
    for part in PARTS:
        for sent in sentences:
            if part in sent:
                # Save the sentence as the issue description
                issues[part] = sent.strip()
                break  # only first mention per part
    return issues

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader # <-- Added for PDF image handling

# --- Add scripts folder ---
sys.path.append(os.path.join(os.path.dirname(__file__), "scripts"))
from text_damage_extractor import extract_internal_damage
from history_analyzer import extract_history_issues

# --- Force CPU ---
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# --- Streamlit config ---
st.set_page_config(page_title="AI Car Damage Detection", layout="wide")
st.title("🚗 AI-Powered Car Damage Detection & Cost Estimation")

# --- Sidebar ---
st.sidebar.header("Vehicle Details")
vehicle_type = st.sidebar.selectbox("Select Vehicle", [
    "Honda City", "Suzuki Swift", "Hyundai i20", "Tata Nexon", "Mahindra XUV300",
    "Hyundai Creta", "Toyota Corolla", "Ford EcoSport", "Hyundai Venue",
    "Maruti Dzire", "Tata Altroz", "Kia Sonet", "Renault Triber"
])
vehicle_history = st.sidebar.text_area("Vehicle History (previous accidents, repairs, mileage)")
internal_damage_input = st.sidebar.text_area("Internal Damage Details (engine, brakes, airbags, etc.)")
uploaded_images = st.file_uploader("Upload Car Images", type=['jpg','jpeg','png'], accept_multiple_files=True)

# --- Load models ---
@st.cache_resource
def load_models():
    yolo_model = YOLO("models/imagebest.pt")
    severity_path = "models/severity_classifier.keras"
    if os.path.exists(severity_path):
        severity_model = load_model(severity_path)
    else:
        st.warning("⚠️ severity_classifier.keras not found. Using random severity fallback.")
        severity_model = None
    return yolo_model, severity_model

yolo_model, severity_model = load_models()
severity_classes = ["Minor", "Moderate", "Severe"]

# --- Vehicle cost data ---
# THIS IS THE UPDATED AND EXPANDED DICTIONARY
cost_data = {
    "Honda City": {
        'bonnet': {'repair': 8000, 'replacement': 22000}, 'bumper': {'repair': 5000, 'replacement': 12000},
        'dickey': {'repair': 7000, 'replacement': 18000}, 'door': {'repair': 9000, 'replacement': 25000},
        'fender': {'repair': 4000, 'replacement': 9000}, 'light': {'repair': 3000, 'replacement': 15000},
        'windshield': {'repair': 2500, 'replacement': 14000}, 'engine': {'repair': 60000, 'replacement': 190000},
        'gearbox': {'repair': 45000, 'replacement': 130000}, 'radiator': {'repair': 6000, 'replacement': 16000},
        'battery': {'repair': 1000, 'replacement': 6000}, 'suspension': {'repair': 12000, 'replacement': 35000},
        'airbags': {'repair': 15000, 'replacement': 50000}, 'brakes': {'repair': 5000, 'replacement': 15000},
        'transmission': {'repair': 50000, 'replacement': 140000}, 'fuel pump': {'repair': 4000, 'replacement': 12000},
        'alternator': {'repair': 6000, 'replacement': 18000}, 'clutch': {'repair': 8000, 'replacement': 20000},
        'axle': {'repair': 7000, 'replacement': 22000}, 'coolant': {'repair': 500, 'replacement': 2000},
        'steering': {'repair': 15000, 'replacement': 45000}, 'piston': {'repair': 10000, 'replacement': 30000},
        'valve': {'repair': 4000, 'replacement': 12000}
    },
    "Suzuki Swift": {
        'bonnet': {'repair': 6000, 'replacement': 15000}, 'bumper': {'repair': 3500, 'replacement': 8000},
        'dickey': {'repair': 5000, 'replacement': 12000}, 'door': {'repair': 6500, 'replacement': 18000},
        'fender': {'repair': 2500, 'replacement': 6000}, 'light': {'repair': 2000, 'replacement': 9000},
        'windshield': {'repair': 2000, 'replacement': 9000}, 'engine': {'repair': 45000, 'replacement': 130000},
        'gearbox': {'repair': 35000, 'replacement': 95000}, 'radiator': {'repair': 4000, 'replacement': 10000},
        'battery': {'repair': 800, 'replacement': 4500}, 'suspension': {'repair': 8000, 'replacement': 25000},
        'airbags': {'repair': 12000, 'replacement': 38000}, 'brakes': {'repair': 3500, 'replacement': 10000},
        'transmission': {'repair': 40000, 'replacement': 110000}, 'fuel pump': {'repair': 3000, 'replacement': 9000},
        'alternator': {'repair': 4500, 'replacement': 13000}, 'clutch': {'repair': 6000, 'replacement': 15000},
        'axle': {'repair': 5000, 'replacement': 16000}, 'coolant': {'repair': 400, 'replacement': 1500},
        'steering': {'repair': 10000, 'replacement': 30000}, 'piston': {'repair': 7000, 'replacement': 22000},
        'valve': {'repair': 3000, 'replacement': 9000}
    },
    "Hyundai i20": {
        'bonnet': {'repair': 7000, 'replacement': 18000}, 'bumper': {'repair': 4000, 'replacement': 10000},
        'dickey': {'repair': 6000, 'replacement': 15000}, 'door': {'repair': 8000, 'replacement': 22000},
        'fender': {'repair': 3500, 'replacement': 8000}, 'light': {'repair': 2500, 'replacement': 12000},
        'windshield': {'repair': 2200, 'replacement': 11000}, 'engine': {'repair': 50000, 'replacement': 150000},
        'gearbox': {'repair': 40000, 'replacement': 110000}, 'radiator': {'repair': 5000, 'replacement': 13000},
        'battery': {'repair': 900, 'replacement': 5500}, 'suspension': {'repair': 10000, 'replacement': 30000},
        'airbags': {'repair': 14000, 'replacement': 45000}, 'brakes': {'repair': 4000, 'replacement': 12000},
        'transmission': {'repair': 45000, 'replacement': 125000}, 'fuel pump': {'repair': 3500, 'replacement': 10000},
        'alternator': {'repair': 5500, 'replacement': 16000}, 'clutch': {'repair': 7000, 'replacement': 18000},
        'axle': {'repair': 6000, 'replacement': 19000}, 'coolant': {'repair': 500, 'replacement': 1800},
        'steering': {'repair': 12000, 'replacement': 38000}, 'piston': {'repair': 8000, 'replacement': 25000},
        'valve': {'repair': 3500, 'replacement': 10000}
    },
    "Tata Nexon": {
        'bonnet': {'repair': 7500, 'replacement': 20000}, 'bumper': {'repair': 4500, 'replacement': 11000},
        'dickey': {'repair': 6500, 'replacement': 16000}, 'door': {'repair': 8500, 'replacement': 24000},
        'fender': {'repair': 3800, 'replacement': 8500}, 'light': {'repair': 2800, 'replacement': 13000},
        'windshield': {'repair': 2400, 'replacement': 12000}, 'engine': {'repair': 55000, 'replacement': 160000},
        'gearbox': {'repair': 42000, 'replacement': 115000}, 'radiator': {'repair': 5500, 'replacement': 14000},
        'battery': {'repair': 1000, 'replacement': 5800}, 'suspension': {'repair': 11000, 'replacement': 32000},
        'airbags': {'repair': 15000, 'replacement': 48000}, 'brakes': {'repair': 4500, 'replacement': 13000},
        'transmission': {'repair': 48000, 'replacement': 130000}, 'fuel pump': {'repair': 3800, 'replacement': 11000},
        'alternator': {'repair': 5800, 'replacement': 17000}, 'clutch': {'repair': 7500, 'replacement': 19000},
        'axle': {'repair': 6500, 'replacement': 20000}, 'coolant': {'repair': 500, 'replacement': 1900},
        'steering': {'repair': 13000, 'replacement': 40000}, 'piston': {'repair': 9000, 'replacement': 28000},
        'valve': {'repair': 3800, 'replacement': 11000}
    },
    "Mahindra XUV300": {
        'bonnet': {'repair': 8500, 'replacement': 23000}, 'bumper': {'repair': 5500, 'replacement': 13000},
        'dickey': {'repair': 7500, 'replacement': 19000}, 'door': {'repair': 9500, 'replacement': 27000},
        'fender': {'repair': 4500, 'replacement': 9500}, 'light': {'repair': 3200, 'replacement': 16000},
        'windshield': {'repair': 2800, 'replacement': 15000}, 'engine': {'repair': 65000, 'replacement': 200000},
        'gearbox': {'repair': 50000, 'replacement': 140000}, 'radiator': {'repair': 6500, 'replacement': 18000},
        'battery': {'repair': 1200, 'replacement': 6500}, 'suspension': {'repair': 13000, 'replacement': 38000},
        'airbags': {'repair': 16000, 'replacement': 55000}, 'brakes': {'repair': 5500, 'replacement': 16000},
        'transmission': {'repair': 55000, 'replacement': 150000}, 'fuel pump': {'repair': 4500, 'replacement': 13000},
        'alternator': {'repair': 6500, 'replacement': 20000}, 'clutch': {'repair': 8500, 'replacement': 22000},
        'axle': {'repair': 7500, 'replacement': 24000}, 'coolant': {'repair': 600, 'replacement': 2200},
        'steering': {'repair': 16000, 'replacement': 50000}, 'piston': {'repair': 11000, 'replacement': 32000},
        'valve': {'repair': 4500, 'replacement': 13000}
    },
    "Hyundai Creta": {
        'bonnet': {'repair': 9000, 'replacement': 25000}, 'bumper': {'repair': 6000, 'replacement': 15000},
        'dickey': {'repair': 8000, 'replacement': 20000}, 'door': {'repair': 10000, 'replacement': 30000},
        'fender': {'repair': 5000, 'replacement': 10000}, 'light': {'repair': 3500, 'replacement': 18000},
        'windshield': {'repair': 3000, 'replacement': 16000}, 'engine': {'repair': 70000, 'replacement': 220000},
        'gearbox': {'repair': 55000, 'replacement': 150000}, 'radiator': {'repair': 7000, 'replacement': 20000},
        'battery': {'repair': 1500, 'replacement': 7000}, 'suspension': {'repair': 14000, 'replacement': 40000},
        'airbags': {'repair': 18000, 'replacement': 60000}, 'brakes': {'repair': 6000, 'replacement': 18000},
        'transmission': {'repair': 60000, 'replacement': 160000}, 'fuel pump': {'repair': 5000, 'replacement': 15000},
        'alternator': {'repair': 7000, 'replacement': 22000}, 'clutch': {'repair': 9000, 'replacement': 25000},
        'axle': {'repair': 8000, 'replacement': 26000}, 'coolant': {'repair': 700, 'replacement': 2500},
        'steering': {'repair': 18000, 'replacement': 55000}, 'piston': {'repair': 12000, 'replacement': 35000},
        'valve': {'repair': 5000, 'replacement': 15000}
    },
    "Toyota Corolla": {
        'bonnet': {'repair': 10000, 'replacement': 30000}, 'bumper': {'repair': 7000, 'replacement': 18000},
        'dickey': {'repair': 9000, 'replacement': 25000}, 'door': {'repair': 12000, 'replacement': 35000},
        'fender': {'repair': 6000, 'replacement': 12000}, 'light': {'repair': 4000, 'replacement': 22000},
        'windshield': {'repair': 3500, 'replacement': 20000}, 'engine': {'repair': 80000, 'replacement': 250000},
        'gearbox': {'repair': 60000, 'replacement': 180000}, 'radiator': {'repair': 8000, 'replacement': 25000},
        'battery': {'repair': 1800, 'replacement': 8000}, 'suspension': {'repair': 16000, 'replacement': 45000},
        'airbags': {'repair': 20000, 'replacement': 70000}, 'brakes': {'repair': 7000, 'replacement': 20000},
        'transmission': {'repair': 70000, 'replacement': 190000}, 'fuel pump': {'repair': 6000, 'replacement': 18000},
        'alternator': {'repair': 8000, 'replacement': 25000}, 'clutch': {'repair': 10000, 'replacement': 28000},
        'axle': {'repair': 9000, 'replacement': 30000}, 'coolant': {'repair': 800, 'replacement': 3000},
        'steering': {'repair': 20000, 'replacement': 60000}, 'piston': {'repair': 14000, 'replacement': 40000},
        'valve': {'repair': 6000, 'replacement': 18000}
    },
    "Ford EcoSport": {
        'bonnet': {'repair': 7800, 'replacement': 21000}, 'bumper': {'repair': 4800, 'replacement': 11500},
        'dickey': {'repair': 6800, 'replacement': 17000}, 'door': {'repair': 8800, 'replacement': 24500},
        'fender': {'repair': 4200, 'replacement': 8800}, 'light': {'repair': 3000, 'replacement': 14000},
        'windshield': {'repair': 2600, 'replacement': 13000}, 'engine': {'repair': 58000, 'replacement': 170000},
        'gearbox': {'repair': 44000, 'replacement': 120000}, 'radiator': {'repair': 5800, 'replacement': 15000},
        'battery': {'repair': 1100, 'replacement': 6000}, 'suspension': {'repair': 11500, 'replacement': 33000},
        'airbags': {'repair': 15500, 'replacement': 49000}, 'brakes': {'repair': 4800, 'replacement': 14000},
        'transmission': {'repair': 50000, 'replacement': 135000}, 'fuel pump': {'repair': 4200, 'replacement': 11500},
        'alternator': {'repair': 6000, 'replacement': 18000}, 'clutch': {'repair': 7800, 'replacement': 20000},
        'axle': {'repair': 6800, 'replacement': 21000}, 'coolant': {'repair': 550, 'replacement': 2000},
        'steering': {'repair': 14000, 'replacement': 42000}, 'piston': {'repair': 9500, 'replacement': 29000},
        'valve': {'repair': 4200, 'replacement': 11500}
    },
    "Hyundai Venue": {
        'bonnet': {'repair': 7200, 'replacement': 19000}, 'bumper': {'repair': 4200, 'replacement': 10500},
        'dickey': {'repair': 6200, 'replacement': 15500}, 'door': {'repair': 8200, 'replacement': 22500},
        'fender': {'repair': 3600, 'replacement': 8200}, 'light': {'repair': 2600, 'replacement': 12500},
        'windshield': {'repair': 2300, 'replacement': 11500}, 'engine': {'repair': 52000, 'replacement': 155000},
        'gearbox': {'repair': 41000, 'replacement': 112000}, 'radiator': {'repair': 5200, 'replacement': 13500},
        'battery': {'repair': 950, 'replacement': 5600}, 'suspension': {'repair': 10500, 'replacement': 31000},
        'airbags': {'repair': 14500, 'replacement': 46000}, 'brakes': {'repair': 4200, 'replacement': 12500},
        'transmission': {'repair': 46000, 'replacement': 128000}, 'fuel pump': {'repair': 3600, 'replacement': 10500},
        'alternator': {'repair': 5600, 'replacement': 16500}, 'clutch': {'repair': 7200, 'replacement': 18500},
        'axle': {'repair': 6200, 'replacement': 19500}, 'coolant': {'repair': 500, 'replacement': 1800},
        'steering': {'repair': 12500, 'replacement': 39000}, 'piston': {'repair': 8500, 'replacement': 26000},
        'valve': {'repair': 3600, 'replacement': 10500}
    },
    "Maruti Dzire": {
        'bonnet': {'repair': 6200, 'replacement': 15500}, 'bumper': {'repair': 3600, 'replacement': 8500},
        'dickey': {'repair': 5200, 'replacement': 12500}, 'door': {'repair': 6800, 'replacement': 18500},
        'fender': {'repair': 2600, 'replacement': 6200}, 'light': {'repair': 2100, 'replacement': 9500},
        'windshield': {'repair': 2100, 'replacement': 9500}, 'engine': {'repair': 46000, 'replacement': 135000},
        'gearbox': {'repair': 36000, 'replacement': 98000}, 'radiator': {'repair': 4200, 'replacement': 10500},
        'battery': {'repair': 850, 'replacement': 4800}, 'suspension': {'repair': 8500, 'replacement': 26000},
        'airbags': {'repair': 12500, 'replacement': 39000}, 'brakes': {'repair': 3600, 'replacement': 10500},
        'transmission': {'repair': 41000, 'replacement': 115000}, 'fuel pump': {'repair': 3100, 'replacement': 9200},
        'alternator': {'repair': 4600, 'replacement': 13500}, 'clutch': {'repair': 6200, 'replacement': 15500},
        'axle': {'repair': 5200, 'replacement': 16500}, 'coolant': {'repair': 450, 'replacement': 1600},
        'steering': {'repair': 10500, 'replacement': 31000}, 'piston': {'repair': 7200, 'replacement': 23000},
        'valve': {'repair': 3100, 'replacement': 9200}
    },
    "Tata Altroz": {
        'bonnet': {'repair': 6800, 'replacement': 17000}, 'bumper': {'repair': 3800, 'replacement': 9000},
        'dickey': {'repair': 5800, 'replacement': 14000}, 'door': {'repair': 7500, 'replacement': 20000},
        'fender': {'repair': 3000, 'replacement': 7000}, 'light': {'repair': 2400, 'replacement': 11000},
        'windshield': {'repair': 2200, 'replacement': 10000}, 'engine': {'repair': 48000, 'replacement': 140000},
        'gearbox': {'repair': 38000, 'replacement': 100000}, 'radiator': {'repair': 4800, 'replacement': 12000},
        'battery': {'repair': 900, 'replacement': 5000}, 'suspension': {'repair': 9000, 'replacement': 28000},
        'airbags': {'repair': 13000, 'replacement': 42000}, 'brakes': {'repair': 3800, 'replacement': 11000},
        'transmission': {'repair': 42000, 'replacement': 120000}, 'fuel pump': {'repair': 3300, 'replacement': 9500},
        'alternator': {'repair': 5000, 'replacement': 14000}, 'clutch': {'repair': 6800, 'replacement': 16000},
        'axle': {'repair': 5800, 'replacement': 18000}, 'coolant': {'repair': 480, 'replacement': 1700},
        'steering': {'repair': 11000, 'replacement': 33000}, 'piston': {'repair': 7800, 'replacement': 24000},
        'valve': {'repair': 3300, 'replacement': 9800}
    },
    "Kia Sonet": {
        'bonnet': {'repair': 8200, 'replacement': 22000}, 'bumper': {'repair': 5200, 'replacement': 12500},
        'dickey': {'repair': 7200, 'replacement': 18000}, 'door': {'repair': 9200, 'replacement': 26000},
        'fender': {'repair': 4200, 'replacement': 9200}, 'light': {'repair': 3100, 'replacement': 15500},
        'windshield': {'repair': 2700, 'replacement': 14500}, 'engine': {'repair': 62000, 'replacement': 180000},
        'gearbox': {'repair': 48000, 'replacement': 135000}, 'radiator': {'repair': 6200, 'replacement': 17000},
        'battery': {'repair': 1100, 'replacement': 6200}, 'suspension': {'repair': 12500, 'replacement': 36000},
        'airbags': {'repair': 15500, 'replacement': 52000}, 'brakes': {'repair': 5200, 'replacement': 15500},
        'transmission': {'repair': 52000, 'replacement': 145000}, 'fuel pump': {'repair': 4800, 'replacement': 12500},
        'alternator': {'repair': 6200, 'replacement': 19000}, 'clutch': {'repair': 8200, 'replacement': 21000},
        'axle': {'repair': 7200, 'replacement': 23000}, 'coolant': {'repair': 650, 'replacement': 2300},
        'steering': {'repair': 15000, 'replacement': 48000}, 'piston': {'repair': 10000, 'replacement': 31000},
        'valve': {'repair': 4800, 'replacement': 12500}
    },
    "Renault Triber": {
        'bonnet': {'repair': 6500, 'replacement': 16000}, 'bumper': {'repair': 3700, 'replacement': 8800},
        'dickey': {'repair': 5500, 'replacement': 13000}, 'door': {'repair': 7000, 'replacement': 19000},
        'fender': {'repair': 2800, 'replacement': 6800}, 'light': {'repair': 2200, 'replacement': 10000},
        'windshield': {'repair': 2200, 'replacement': 9800}, 'engine': {'repair': 47000, 'replacement': 138000},
        'gearbox': {'repair': 37000, 'replacement': 99000}, 'radiator': {'repair': 4500, 'replacement': 11000},
        'battery': {'repair': 880, 'replacement': 4900}, 'suspension': {'repair': 8800, 'replacement': 27000},
        'airbags': {'repair': 12800, 'replacement': 40000}, 'brakes': {'repair': 3700, 'replacement': 11000},
        'transmission': {'repair': 42000, 'replacement': 118000}, 'fuel pump': {'repair': 3200, 'replacement': 9400},
        'alternator': {'repair': 4800, 'replacement': 13800}, 'clutch': {'repair': 6500, 'replacement': 16000},
        'axle': {'repair': 5500, 'replacement': 17000}, 'coolant': {'repair': 460, 'replacement': 1650},
        'steering': {'repair': 10800, 'replacement': 32000}, 'piston': {'repair': 7500, 'replacement': 23500},
        'valve': {'repair': 3200, 'replacement': 9400}
    }
}


# --- Session state ---
for key in ['analysis_complete','external_detections','internal_detections','processed_images','aggregated_heatmap']:
    if key not in st.session_state:
        st.session_state[key] = [] if 'detections' in key or 'images' in key else None if key=='aggregated_heatmap' else False

# --- Helper functions ---
def preprocess_for_severity(cropped_img):
    img = cv2.resize(cropped_img, (224,224))
    img = img.astype("float32")/255.0
    return np.expand_dims(img, axis=0)

def predict_severity(cropped_img):
    if severity_model is None:
        prob = np.random.rand(3)
        prob = prob / prob.sum()
        return severity_classes[np.argmax(prob)], prob
    preds = severity_model.predict(cropped_img, verbose=0)[0]
    return severity_classes[np.argmax(preds)], preds

def estimate_cost(part, severity, action):
    # Default cost if a part is not found in the dictionary for a specific car
    default_part_cost = {"repair": 10000, "replacement": 20000}
    
    base = cost_data.get(vehicle_type, {}).get(part.lower(), default_part_cost)
    sev_factor = {"Minor":0.5,"Moderate":1.0,"Severe":1.5}
    action_factor = {"Repair":0.7,"Replacement":1.0}
    return int(base[action.lower()] * sev_factor[severity] * action_factor[action])

# --- Analyze button ---
if st.button("Analyze Inputs"):
    st.session_state.analysis_complete = False
    st.session_state.external_detections.clear()
    st.session_state.internal_detections.clear()
    st.session_state.processed_images.clear()
    st.session_state.aggregated_heatmap = None

    history_issues = extract_history_issues(vehicle_history.lower())
    agg_heatmap = None

    # --- External Images ---
    if uploaded_images:
        for i, img_file in enumerate(uploaded_images):
            image = Image.open(img_file).convert("RGB")
            img_np = np.array(image)
            img_draw = cv2.resize(img_np, (600, int(600*img_np.shape[0]/img_np.shape[1])))
            heatmap = np.zeros(img_draw.shape[:2], dtype=np.float32)

            results = yolo_model(img_np, device='cpu')
            if hasattr(results[0], 'boxes') and len(results[0].boxes) > 0:
                for j, (box, cls, conf) in enumerate(zip(results[0].boxes.xyxy, results[0].boxes.cls, results[0].boxes.conf)):
                    label = results[0].names[int(cls)].lower()
                    x1, y1, x2, y2 = map(int, box.tolist())
                    scale_x = img_draw.shape[1] / img_np.shape[1]
                    scale_y = img_draw.shape[0] / img_np.shape[0]
                    x1, x2 = int(x1*scale_x), int(x2*scale_x)
                    y1, y2 = int(y1*scale_y), int(y2*scale_y)

                    cropped = img_np[int(y1/scale_y):int(y2/scale_y), int(x1/scale_x):int(x2/scale_x)]
                    severity, prob = predict_severity(preprocess_for_severity(cropped))

                    heatmap[y1:y2, x1:x2] += 1.0

                    st.session_state.external_detections.append({
                        "part": label, "severity": severity, "confidence": float(conf),
                        "severity_prob": prob, "key": f"ext_{i}_{j}"
                    })

                    cv2.rectangle(img_draw, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.putText(img_draw, f"{label} ({severity})", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

            if heatmap.max() > 0:
                heatmap_uint8 = np.uint8(255*(heatmap/heatmap.max()))
                heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
                img_overlay = cv2.addWeighted(img_draw, 0.7, heatmap_color, 0.3, 0)
            else:
                img_overlay = img_draw

            st.session_state.processed_images.append(img_overlay)
            agg_heatmap = heatmap if agg_heatmap is None else agg_heatmap + heatmap

    # --- Internal Damage ---
    if internal_damage_input:
        damage_dict = extract_internal_damage(internal_damage_input.lower())
        for k, (part, status) in enumerate(damage_dict.items()):
            st.session_state.internal_detections.append({"part": part.lower(), "severity": "Moderate", "status": status, "key": f"int_{k}"})

    st.session_state.analysis_complete = True
    st.session_state.aggregated_heatmap = agg_heatmap
    st.success("✅ Analysis Complete!")

# --- Display results & PDF generation ---
display_width = 600
total_cost = 0

if st.session_state.analysis_complete:
    # Processed images
    for i, img_draw in enumerate(st.session_state.processed_images):
        st.image(img_draw, caption=f"Processed Image #{i+1}", width=display_width)

    # External damage
    if st.session_state.external_detections:
        st.subheader("External Damage Choices, Confidence & Cost")
        for det in st.session_state.external_detections:
            part, severity, conf, prob = det['part'], det['severity'], det['confidence'], det['severity_prob']
            st.markdown("---")
            st.markdown(f"**Part:** `{part.capitalize()}` | **Severity:** `{severity}` | **YOLO Confidence:** {conf*100:.2f}% | **Severity Prob:** {np.max(prob)*100:.2f}%")
            suggestion = "Repair" if severity=="Minor" else "Replacement"
            est_cost = estimate_cost(part, severity, suggestion)
            st.write(f"**Suggestion:** {suggestion}")
            st.write(f"**Estimated Cost:** ₹{est_cost:,}")
            total_cost += est_cost

    # Internal damage
    if st.session_state.internal_detections:
        st.subheader("Internal Damage Choices & Cost")
        for det in st.session_state.internal_detections:
            part, severity, status = det['part'], det['severity'], det['status']
            st.markdown("---")
            st.markdown(f"**Part:** `{part.capitalize()}` | Reported Status: `{status}`")
            suggestion = "Repair" if severity=="Minor" else "Replacement"
            est_cost = estimate_cost(part, severity, suggestion)
            st.write(f"**Suggestion:** {suggestion}")
            st.write(f"**Estimated Cost:** ₹{est_cost:,}")
            total_cost += est_cost

    st.markdown("---")
    st.metric("Total Estimated Cost", f"₹{total_cost:,}")

    # --- PDF generation with reportlab ---
    def generate_pdf_report():
        pdf_file = "car_damage_report.pdf"
        temp_dir = "temp_pdf_images"
        os.makedirs(temp_dir, exist_ok=True)
        image_paths = []

        try:
            # --- Save processed images to a temporary directory ---
            for i, img_array in enumerate(st.session_state.processed_images):
                path = os.path.join(temp_dir, f"processed_image_{i}.png")
                # Convert from BGR (OpenCV default) to RGB for correct color in PDF
                img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
                cv2.imwrite(path, img_rgb)
                image_paths.append(path)

            c = canvas.Canvas(pdf_file, pagesize=A4)
            width, height = A4
            y = height - 2*cm

            # Title
            c.setFont("Helvetica-Bold", 18)
            c.drawCentredString(width/2, y, "AI Car Damage & Cost Report")
            y -= 2*cm

            # Vehicle info
            c.setFont("Helvetica", 12)
            c.drawString(2*cm, y, f"Vehicle Type: {vehicle_type}")
            y -= 1*cm
            c.drawString(2*cm, y, f"Vehicle History: {vehicle_history}")
            y -= 1*cm
            c.drawString(2*cm, y, f"Internal Damage Details: {internal_damage_input}")
            y -= 1.5*cm

            # --- Add Processed Images to the PDF ---
            if image_paths:
                c.setFont("Helvetica-Bold", 14)
                c.drawString(2*cm, y, "Processed Images with Damage Overlay")
                y -= 1*cm

                for i, img_path in enumerate(image_paths):
                    img_reader = ImageReader(img_path)
                    img_w, img_h = img_reader.getSize()
                    aspect = img_h / float(img_w)
                    draw_width = 16 * cm
                    draw_height = draw_width * aspect

                    if y < (draw_height + 2*cm): # Check if image fits on current page
                        c.showPage()
                        y = height - 2*cm
                        c.setFont("Helvetica-Bold", 14)
                        c.drawString(2*cm, y, "Processed Images (Continued)")
                        y -= 1*cm
                    
                    c.setFont("Helvetica", 12)
                    c.drawString(3*cm, y, f"Image #{i+1}")
                    y -= draw_height
                    c.drawImage(img_path, 2.5*cm, y, width=draw_width, height=draw_height)
                    y -= 1*cm
            
            # Start a new page for text details for a clean layout
            c.showPage()
            y = height - 2*cm
            
            # External damage
            c.setFont("Helvetica-Bold", 14)
            c.drawString(2*cm, y, "External Damage Details")
            y -= 1*cm
            c.setFont("Helvetica", 12)
            for det in st.session_state.external_detections:
                part, severity, conf, prob = det['part'], det['severity'], det['confidence'], det['severity_prob']
                suggestion = "Repair" if severity=="Minor" else "Replacement"
                est_cost = estimate_cost(part, severity, suggestion)
                line = f"Part: {part.capitalize()} | Severity: {severity} | YOLO Confidence: {conf*100:.1f}% | Suggestion: {suggestion} | Cost: ₹{est_cost:,}"
                c.drawString(2*cm, y, line)
                y -= 0.8*cm
                if y < 3*cm:
                    c.showPage()
                    y = height - 2*cm
                    c.setFont("Helvetica", 12)

            # Internal damage
            if st.session_state.internal_detections:
                y -= 0.5 * cm # Add space before next section
                if y < 5 * cm: # Check if there is enough space for the next section
                    c.showPage()
                    y = height - 2*cm
                
                c.setFont("Helvetica-Bold", 14)
                c.drawString(2*cm, y, "Internal Damage Details")
                y -= 1*cm
                c.setFont("Helvetica", 12)
                for det in st.session_state.internal_detections:
                    part, severity, status = det['part'], det['severity'], det['status']
                    suggestion = "Repair" if severity=="Minor" else "Replacement"
                    est_cost = estimate_cost(part, severity, suggestion)
                    line = f"Part: {part.capitalize()} | Status: {status} | Suggestion: {suggestion} | Cost: ₹{est_cost:,}"
                    c.drawString(2*cm, y, line)
                    y -= 0.8*cm
                    if y < 3*cm:
                        c.showPage()
                        y = height - 2*cm
                        c.setFont("Helvetica", 12)

            # Total Cost
            y -= 0.5 * cm
            if y < 5 * cm:
                c.showPage()
                y = height - 2*cm

            c.setFont("Helvetica-Bold", 14)
            c.drawString(2*cm, y, f"Total Estimated Cost: ₹{total_cost:,}")
            c.save()
            return pdf_file
        
        finally:
            # --- Clean up the temporary image files and directory ---
            for path in image_paths:
                if os.path.exists(path):
                    os.remove(path)
            if os.path.exists(temp_dir):
                try:
                    os.rmdir(temp_dir)
                except OSError as e:
                    print(f"Error removing temp directory {temp_dir}: {e}")

    # PDF download button
    pdf_file = generate_pdf_report()
    with open(pdf_file, "rb") as f:
        st.download_button(
            label="📄 Download Damage Report (PDF)",
            data=f,
            file_name="car_damage_report.pdf",
            mime="application/pdf"
        )
    st.success("✅ PDF report generated successfully!")
