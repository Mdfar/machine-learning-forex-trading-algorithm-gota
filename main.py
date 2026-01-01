from data.preprocessing import get_stationary_features from models.tft_model import TemporalForexTransformer import torch

def run_inference(live_data_stream): """ Main entry point for real-time directional prediction """ # Preprocess incoming M5/M15 bars features = get_stationary_features(live_data_stream)

model = TemporalForexTransformer(input_dim=15, hidden_dim=64, n_heads=4)
model.load_state_dict(torch.load('weights/usdjpy_v1.pth'))
model.eval()

with torch.no_grad():
    probabilities = model(features)
    confidence, prediction = torch.max(probabilities, dim=1)
    
if confidence > 0.65:
    return {"action": prediction, "confidence": confidence}
return {"action": "HOLD", "confidence": confidence}


if name == "main": print("Forex Alpha Engine Initialized...")