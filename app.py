
import os
import torch
import streamlit as st
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE" #allows duplicate OpenMP
os.environ["OMP_NUM_THREADS"] = "1" # safer, limits threading
from torchvision import transforms
from PIL import Image
from models import BIDClassifierCNN, BIDTamperCNN # import your model class

st.title("BID Classification and Tamper Detection")
uploaded_file = st.file_uploader("Upload an Image",type=['jpg','jpeg','png'])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class_names = ["CNH_Back", "CNH_Front", "CNH_Full", "CPF_Back", "CPF_Front", "RG_Back", "RG_Front", "RG_Full"]
# Load classification model
model_cl = BIDClassifierCNN().to(device)
model_cl.load_state_dict(torch.load("BID_classifier_2.pth"))
model_cl.eval()

# Load tamper detection model
model_tamper = BIDTamperCNN().to(device)
model_tamper.load_state_dict(torch.load("BID_tamper_detector_2.pth"))
model_tamper.eval()

# Define transform (same as training)
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])



if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img = transform(image).unsqueeze(0).to(device)
    st.image(image, caption="Uploaded Document", use_container_width=True)
else:
    st.error("Please re upload the file")
if st.button("Predict"):
   with st.spinner():
        with torch.no_grad():
            # Classification
            output_cl = model_cl(img)
            pred_idx_cl = output_cl.argmax(dim=1).item()
            print(f'pred_idx_cl: {pred_idx_cl}')
            pred_class = class_names[pred_idx_cl]

            # Tamper detection
            output_tamper = model_tamper(img)
            print(f'output_tamper: {output_tamper}')
            pred_idx_tamper = output_tamper.argmax(dim=1).item()
            print(f'pred_idx_tamper: {pred_idx_tamper}')
            if pred_idx_tamper == 1:
                tamper_class = 'Tampered' 
            else:
                tamper_class = "Real"

        st.write(f'classification: {pred_class}')
        st.write(f'tamper_detection: {tamper_class}')
            


