# BID-Classifier-n-Tamper-Detector
Document Classifier and Tamper Detector

This repository contains a Streamlit web application and PyTorch models for classifying Brazilian identity documents (BID) and detecting tampering in uploaded images. The solution leverages deep learning to automate document class prediction and assess potential alterations on document images.

## Features
* Upload JPEG/PNG images of Brazilian identity documents (CNH, CPF, RG)

* Automatic classification of document type and side (front/back/full)

* Tamper detection: identifies if an image is real or altered

* Simple Streamlit UI interface for predictions.

## Requirements
* Python 3.8+

* PyTorch

* Streamlit

* torchvision

* Pillow

Install dependencies with:

`text
pip install -r requirements.txt`
## Installation
1. Clone this repository:

`text
git clone https://github.com/yourusername/bid-classification.git
cd bid-classification`

2. Ensure model weights (`BIDclassifier2.pth`, `BIDtamperdetector2.pth`) are placed in the project root directory.

3. Install requirements as described above.

## Usage
Run the app with Streamlit:

`text
streamlit run app.py`

- Upload a document image (JPG, JPEG, PNG) using the provided uploader

- The app will display the classification result and tamper detection status.

## Model Details
- **BIDClassifierCNN**: Classifies the input image into document type/side (“CNHBack”, “CNHFront”, “CNHFull”, “CPFBack”, “CPFFront”, “RGBack”, “RGFront”, “RGFull”).

- **BIDTamperCNN**: Detects whether the document is “Real” or “Tampered”.

Both models are defined in `models.py` and initialized in `app.py`.

## File Structure
- `app.py`: Streamlit interface and inference logic

- `models.py`: CNN model definitions for classification and tamper detection

- Model weights (`.pth` files) required for predictions

## Example
Upload a sample image via the UI. The system will output the document class and tamper status below the image preview.

## Contributing
Pull requests are welcome. For major changes, please open an issue first to discuss your ideas.

## License
This project is open-source under the MIT License.

For more details, see code comments in `app.py` and `models.py`.
