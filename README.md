# 🚌 CrowdSense – AI-Based Public Transport Crowd Prediction System

**CrowdSense** is a Machine Learning-based web application designed to predict passenger crowd levels at public transport stops based on the selected bus stop, day, and time.

The system helps passengers understand expected crowd conditions before reaching their destination.

## 🌟 Features

- Predicts expected passenger count.
- Displays crowd levels such as Low, Medium, and High.
- Allows users to select bus stops, days, and times.
- Displays prediction results through an interactive dashboard.
- Maintains prediction history using SQLite.
- Provides a simple and user-friendly interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Flask | Web application framework |
| Scikit-learn | Machine Learning |
| Pandas | Data processing |
| HTML | Frontend structure |
| CSS | Dashboard styling |
| SQLite | Database management |
| Render | Cloud deployment |
| GitHub | Source code management |

## 🤖 Machine Learning

The application uses a trained Machine Learning model to estimate passenger counts using historical passenger data.

**Input features:**
- Bus stop
- Day of the week
- Time

**Output:**
- Expected passenger count
- Predicted crowd level

## 📂 Project Structure

```text
CrowdSense/
│
├── app.py
├── train_model.py
├── requirements.txt
│
├── dataset/
│   └── crowd_data.csv
│
├── model/
│   ├── crowd_model.pkl
│   ├── model_columns.pkl
│   └── model_metrics.pkl
│
└── templates/
    └── index.html
```

## 🚀 Live Demo

[Open CrowdSense Application](https://crowdsense-jpuv.onrender.com)

## ⚙️ How to Run Locally

1. Clone the repository:

```bash
git clone https://github.com/shaikfarhath124/CrowdSense.git
```

2. Open the project directory:

```bash
cd CrowdSense
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start the application:

```bash
python app.py
```

5. Open your browser:

```text
http://127.0.0.1:5000
```

## 🎯 Project Objective

The main objective of CrowdSense is to help passengers make better travel decisions by providing estimated public transport crowd information in advance.

## 👩‍💻 Developed By

**Shaik Farhath**

GitHub: [shaikfarhath124](https://github.com/shaikfarhath124)

LinkedIn: [View LinkedIn Profile](https://www.linkedin.com/in/shaik-farhath-8024473a7)

---

⭐ If you find this project interesting, feel free to explore the repository!
