import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

def train_and_save():
    # Load the dataset
    data = pd.read_csv("ML/fertilizer_recommendation/fertilizer_recommendation.csv")
    
    le_soil = LabelEncoder()
    data['Soil Type'] = le_soil.fit_transform(data['Soil Type'])
    
    le_crop = LabelEncoder()
    data['Crop Type'] = le_crop.fit_transform(data['Crop Type'])
    
    # We only use crop and soil_type for this simple model
    X = data[['Crop Type', 'Soil Type']]
    y = data['Fertilizer Name']
    
    dtc = DecisionTreeClassifier(random_state=0)
    dtc.fit(X, y)
    
    # Save the model and encoders
    joblib.dump({'model': dtc, 'le_soil': le_soil, 'le_crop': le_crop}, 'fertilizer.pkl')
    print("fertilizer.pkl created.")

if __name__ == "__main__":
    train_and_save()
