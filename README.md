# Supermarket-Analysis

Overview

This project predicts whether a product has a high discount based on its current price, old price, and category.
It includes:

Machine Learning model (Random Forest) trained on supermarket product data

FastAPI backend for prediction API

Streamlit frontend for user-friendly interaction

Visualization tools to explore predictions

 Features

Upload or input product details and get:

High discount prediction ✅ / ❌

Discount percentage

Model confidence

Visualize predictions with bar charts

Save predictions for later analysis

 Project Structure
.
├── main.py                  # FastAPI backend
├── app.py                   # Streamlit frontend
├── supermarket.py           # EDA & ML pipeline class
├── discount_classifier.pkl  # Saved ML model
├── combined_products_with_category.csv # Dataset
├── requirements.txt         # Dependencies
└── README.md                # Project documentation

Installation

Clone the repository:

git clone https://github.com/yourusername/discount-prediction.git
cd discount-prediction


Create a virtual environment and install dependencies:

conda create -n discount-env python=3.10
conda activate discount-env
pip install -r requirements.txt

▶️ Running the Project
Run the FastAPI backend
uvicorn main:app --reload


API will be available at:
http://127.0.0.1:8000/docs (Swagger UI)

Run the Streamlit frontend
streamlit run app.py


Frontend will be available at:
http://localhost:8501

 Example API Request
{
  "Product_Name": "Avena Vegetable Oil 5L",
  "Current_Price": 1275,
  "Old_Price": 1610,
  "Category": "Cooking Oil"
}


Response:

{
  "product": "Avena Vegetable Oil 5L",
  "high_discount": true,
  "discount_percentage": 20.81,
  "confidence": 0.99
}

📈 Sample Visualization

The Streamlit app generates bar charts showing the frequency of high vs low discounts for entered products.

📌 Future Improvements

Deploy to Render or Railway so anyone can access it online

Add authentication for API usage

Support batch predictions via CSV uploads

👩‍💻 Author

Judy – Data enthusiast building tools for smarter shopping decisions.
