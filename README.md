# 🚦 Smart City Traffic Congestion Prediction

🔗 **Live Application**  
https://traffic-congestion-app-dfbskziururacpuzyzj3qt.streamlit.app/

---

## 📌 Project Overview
Traffic congestion leads to time loss, fuel waste, pollution, and reduced productivity in urban areas.  
This project builds an **end-to-end machine learning system** to predict **traffic congestion levels** and presents results through a **production-style, mobile-friendly web application**.

---

## 🎯 Problem Statement
Predict **traffic congestion levels (Low / Medium / High)** based on time and road-related factors to support **smart city traffic management and decision-making**.

---

## 📊 Dataset
- **Type:** Synthetic (realistic traffic simulation)
- **Size:** 5,000 samples
- **Key Features:**
  - Hour of day
  - Day of week
  - Road capacity
  - Average vehicle speed
  - Peak-hour indicator
  - Engineered traffic load
- **Target Variable:**
  - `0` → Low congestion  
  - `1` → Medium congestion  
  - `2` → High congestion  

Synthetic data was used to ensure reproducibility and controlled experimentation.

---

## ⚙️ Approach
1. **Data Generation**
   - Created realistic traffic patterns using domain logic

2. **Feature Engineering**
   - Cyclical encoding for time features (hour, day)
   - Peak-hour detection
   - Traffic load calculation

3. **Model Training**
   - Train–test split
   - Feature scaling
   - Random Forest Classifier for non-linear traffic patterns

4. **Evaluation**
   - Accuracy, Precision, Recall, F1-score
   - Emphasis on **recall for high congestion cases**

5. **Deployment**
   - Saved trained model and scaler (`.pkl`)
   - Built an interactive Streamlit web app
   - Deployed on Streamlit Cloud

---

## 🤖 Model Used
- **Random Forest Classifier**
  - Handles non-linear relationships
  - Robust for tabular data
  - Performs well for congestion-heavy scenarios

---

## 📈 Results
- Strong overall predictive performance
- High recall for **high congestion** cases
- Most influential features:
  - Average speed
  - Traffic load
  - Peak hours

---

## ✨ Application Features
- Interactive, input-based traffic prediction
- Prediction **confidence scores (%)**
- Actionable **traffic advice** based on congestion level
- **Simulated traffic density map** visualization
- Clean, production-style UI
- Mobile and desktop friendly layout (no sidebar dependency)
- Dark mode support
- Results displayed **only after user input** (product-like behavior)

---

## 🖥️ Web Application
The deployed app allows users to:
- Provide traffic and road conditions
- Receive congestion predictions with confidence
- Visualize traffic density and indicators
- Get practical travel advice

🔗 **Live Demo:**  
https://traffic-congestion-app-dfbskziururacpuzyzj3qt.streamlit.app/

---

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Joblib

---

## 📂 Project Structure
