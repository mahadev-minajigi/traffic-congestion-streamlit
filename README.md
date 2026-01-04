# 🚦 Smart City Traffic Congestion Prediction

🔗 **Live App:**  
https://traffic-congestion-app-dfbskziururacpuzyzj3qt.streamlit.app/

---

## 📌 Project Overview
Traffic congestion leads to time loss, fuel waste, pollution, and reduced productivity in urban areas.  
This project builds an **end-to-end machine learning system** to predict **traffic congestion levels** using time, road, and traffic-related features and deploys it as a **live web application**.

---

## 🎯 Problem Statement
Predict the **traffic congestion level (Low / Medium / High)** based on real-world factors such as:
- Time of day
- Day of week
- Road capacity
- Average vehicle speed

The goal is to help **smart cities and traffic management systems** make proactive decisions.

---

## 📊 Dataset
- **Type:** Synthetic (realistic traffic simulation)
- **Size:** 5,000 samples
- **Features:**
  - Hour of day
  - Day of week
  - Road capacity
  - Average speed
  - Peak-hour indicator
  - Engineered traffic load
- **Target:**
  - `0` → Low congestion  
  - `1` → Medium congestion  
  - `2` → High congestion  

Synthetic data was used to ensure reproducibility and controlled experimentation.

---

## ⚙️ Approach
1. **Data Generation**
   - Created realistic traffic patterns based on domain logic

2. **Feature Engineering**
   - Cyclical encoding for time features
   - Peak-hour detection
   - Traffic load calculation

3. **Model Training**
   - Train-test split
   - Feature scaling
   - Random Forest Classifier

4. **Evaluation**
   - Accuracy
   - Precision, Recall, F1-score
   - Focus on recall for high congestion cases

5. **Deployment**
   - Saved trained model (`.pkl`)
   - Built interactive web app using Streamlit
   - Deployed on Streamlit Cloud

---

## 🤖 Model Used
- **Random Forest Classifier**
  - Handles non-linear traffic patterns
  - Robust for tabular data
  - Strong performance for high-congestion detection

---

## 📈 Results
- Achieved strong overall accuracy
- High recall for **high congestion scenarios**, which is critical for real-world traffic management
- Key influential features:
  - Average speed
  - Traffic load
  - Peak hours

---

## 🖥️ Web Application
The deployed Streamlit app allows users to:
- Input traffic and road conditions
- Get real-time congestion predictions
- View results in an easy-to-understand format

🔗 **Live Demo:**  
https://traffic-congestion-app-dfbskziururacpuzyzj3qt.streamlit.app/

---

## 🛠️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib

---

## 📂 Project Structure
