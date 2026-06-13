# 📊 Customer Segmentation App

A machine learning web app that segments customers into value-based groups (Low, Medium, High Value) using **K-Means clustering**, built with **Streamlit**, **scikit-learn**, and **Plotly**.

🔗 **Live Demo:** https://customer-segmentation-app-kc4punyxkcbpbnksnwcylv.streamlit.app

---

## 🧠 Overview

This project demonstrates an end-to-end machine learning workflow:
- Feature scaling with `StandardScaler`
- Unsupervised clustering with `KMeans`
- Data-driven cluster labeling (segments are ranked and named based on cluster centroids — not hardcoded)
- An interactive dashboard for predicting and visualizing customer segments

Given a customer's **annual income**, **purchase amount**, **purchase frequency**, and **loyalty score**, the app predicts which segment they belong to and visualizes how they compare to typical customers in that segment.

---

## ✨ Features

- **🔮 Prediction Tab** — Input a customer profile and get an instant segment prediction with a confidence score, plus a radar chart comparing the customer to their segment's average profile.
- **📈 Segment Profiles Tab** — View cluster centroids in real-world units and compare average feature values across segments with a grouped bar chart.
- **🧬 Cluster Visualization Tab** — Explore a 2D scatter plot of cluster centers across any two selected features, with the current customer's input plotted alongside them.

---

## 🛠️ Tech Stack

- Python
- Streamlit (web app framework)
- scikit-learn (KMeans, StandardScaler)
- Pandas / NumPy
- Plotly (interactive visualizations)

---

## 🚀 Running Locally

1. Clone the repository
   ```bash
   git clone https://github.com/kevinlobo06/customer-segmentation-app.git
   cd customer-segmentation-app
   ```

2. (Recommended) Create a virtual environment
   ```bash
   python -m venv myenv
   myenv\Scripts\activate      # Windows
   source myenv/bin/activate   # macOS/Linux
   ```

3. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

4. Run the app
   ```bash
   streamlit run app.py
   ```

---

## 📁 Project Structure

```
customer-segmentation-app/
├── app.py              # Streamlit application
├── kmeans_model.pkl     # Trained KMeans model
├── scaler.pkl           # Fitted StandardScaler
├── requirements.txt     # Python dependencies
└── README.md
```

---

## 📌 How It Works

1. **Input** — User enters customer details (income, spending, frequency, loyalty).
2. **Scaling** — Inputs are scaled using the same `StandardScaler` fitted during training, ensuring features are on a comparable scale.
3. **Prediction** — The scaled input is passed to the trained `KMeans` model, which assigns it to the nearest cluster.
4. **Labeling** — Cluster centroids are ranked by a composite "value score," so segment labels (Low/Medium/High Value) are derived from the data rather than assumed.
5. **Visualization** — The app generates radar charts, bar charts, and scatter plots to show how the customer compares to each segment.

---

## 📈 Future Improvements

- Train on a larger, more realistic dataset (e.g., RFM features from real transaction data)
- Compare KMeans against other clustering methods (DBSCAN, hierarchical clustering)
- Add silhouette score / elbow plot to justify the choice of K
- Plot full training data distribution alongside cluster centers
