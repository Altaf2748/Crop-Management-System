from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import sys

app = FastAPI(title="Crop Management API")

# Add CORS middleware to allow requests from any origin (e.g. Android apps)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Request Models ---
class CropRequest(BaseModel):
    state: str
    district: str
    season: str

class FertilizerRequest(BaseModel):
    crop: str
    soil_type: str

# --- Classes for Crop Prediction Model ---
header = ['State_Name', 'District_Name', 'Season', 'Crop']

class Question:
    def __init__(self, column, value):
        self.column = column
        self.value = value
    def match(self, example):
        val = example[self.column]
        return val == self.value
    def match2(self, example):
        if example in ['True', 'true', '1']:
            return True
        return False
    def __repr__(self):
        return "Is %s %s %s?" % (header[self.column], "==", str(self.value))

def class_counts(Data):
    counts = {}
    for row in Data:
        label = row[-1]
        if label not in counts:
             counts[label] = 0
        counts[label] += 1
    return counts

class Leaf:
    def __init__(self, Data):
        self.predictions = class_counts(Data)

class Decision_Node:
    def __init__(self, question, true_branch, false_branch):
        self.question = question
        self.true_branch = true_branch
        self.false_branch = false_branch

# Map classes to __main__ so joblib can unpickle the crop model correctly
sys.modules['__main__'].Question = Question
sys.modules['__main__'].Leaf = Leaf
sys.modules['__main__'].Decision_Node = Decision_Node

def classify(row, node):
    if isinstance(node, Leaf):
        return node.predictions
    if node.question.match(row):
        return classify(row, node.true_branch)
    else:
        return classify(row, node.false_branch)

# --- Load ML Models ---
try:
    crop_model = joblib.load('ML/crop_prediction/filetest2.pkl')
    print("Crop model loaded successfully.")
except Exception as e:
    print(f"Error loading crop model: {e}")
    crop_model = None

try:
    fert_data = joblib.load('fertilizer.pkl')
    fert_model = fert_data['model']
    le_soil = fert_data['le_soil']
    le_crop = fert_data['le_crop']
    print("Fertilizer model loaded successfully.")
except Exception as e:
    print(f"Error loading fertilizer model: {e}")
    fert_model = None

# --- API Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/recommend-crop")
def recommend_crop(request: CropRequest):
    if crop_model is None:
        raise HTTPException(status_code=500, detail="Crop model not loaded")
        
    row = [request.state, request.district, request.season]
    counts = classify(row, crop_model)
    
    if not counts:
        raise HTTPException(status_code=404, detail="No crop recommendation found for given inputs")
        
    # Return the crop with the highest prediction count
    best_crop = max(counts, key=counts.get)
    return {"recommended_crop": best_crop}

@app.post("/recommend-fertilizer")
def recommend_fertilizer(request: FertilizerRequest):
    if fert_model is None:
        raise HTTPException(status_code=500, detail="Fertilizer model not loaded")
        
    try:
        soil_enc = le_soil.transform([request.soil_type])[0]
        crop_enc = le_crop.transform([request.crop])[0]
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid input: {e}")
        
    # Model expects [Crop Type, Soil Type] as trained in train_fertilizer.py
    # NOTE: The warning about missing feature names can be ignored since we pass a 2D array.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = fert_model.predict([[crop_enc, soil_enc]])[0]
    
    return {
        "fertilizer": pred,
        "quantity": "Not specified in dataset"
    }
