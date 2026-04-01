# 🚀 ASL Smart Translator & Learning Platform

<p align="center">
  <b>Real-time Sign Language → Text + Speech using AI & Computer Vision</b><br>
  Making communication more accessible and inclusive ❤️
</p>

---

## 🏷️ Badges

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" />
  <img src="https://img.shields.io/badge/Framework-Flask-black.svg" />
  <img src="https://img.shields.io/badge/ML-Scikit--Learn-orange.svg" />
  <img src="https://img.shields.io/badge/CV-MediaPipe-green.svg" />
  <img src="https://img.shields.io/badge/License-MIT-yellow.svg" />
  <img src="https://img.shields.io/badge/Status-Active-success.svg" />
</p>

---

## 🎥 Demo

<p align="center">
  <img src="assets/demo.gif" alt="ASL Demo" width="700"/>
</p>

<p align="center">
  <img src="assets/demo1.gif" alt="ASL Demo" width="700"/>
</p>

---

## 🧠 Problem Statement

Communication barriers exist for the **deaf and hard-of-hearing community**, especially in real-time conversations.

This project solves that by enabling:
➡️ Instant translation of **ASL gestures into text & speech**
➡️ An **interactive learning platform** for ASL beginners

---

## 💡 Solution

A **real-time AI-powered system** that:

* Detects hand gestures using **MediaPipe**
* Classifies gestures using a trained ML model
* Converts predictions into **words & sentences**
* Outputs **text + speech in real-time**

---

## 🏗️ System Architecture

<p align="center">
  <img src="assets/architecture.png" width="700"/>
</p>

---

## ✨ Key Features

### 🔥 Core Features

✔ Real-time ASL gesture recognition
✔ Text + Speech output (gTTS + pygame)
✔ Smart sentence formation
✔ Prediction smoothing using buffer

### 🌐 Web Features

✔ Flask-based web application
✔ User authentication (Login/Signup)
✔ Multi-language support (Flask-Babel)
✔ Interactive UI with live webcam feed

### 🎓 Learning Features

✔ ASL learning module
✔ Progress tracking system

---

## 🧪 Tech Stack

| Layer            | Technologies Used           |
| ---------------- | --------------------------- |
| Frontend         | HTML, CSS, JavaScript       |
| Backend          | Flask                       |
| Computer Vision  | OpenCV, MediaPipe           |
| Machine Learning | Scikit-learn (joblib model) |
| Database         | MySQL                       |
| Audio            | gTTS, pygame                |

---

## 📊 Performance & Design Highlights

* ⚡ Real-time inference pipeline
* 🎯 Reduced noise using prediction buffering
* 🔁 Cooldown mechanism to avoid duplicate predictions
* 🧩 Modular architecture (CV + ML + Web)
* 🧠 Efficient feature extraction from hand landmarks

---

## ⚙️ Installation

### 1️⃣ Clone Repo

```bash id="cmd1"
git clone https://github.com/yourusername/ASL-Recognition-and-Speech-AI-system.git
cd asl-translator
```

### 2️⃣ Create Virtual Environment

```bash id="cmd2"
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install Dependencies

```bash id="cmd3"
pip install -r requirements.txt
```

### 4️⃣ Setup Environment Variables

Create `.env` file:

```id="env1"
SECRET_KEY=your_secret_key
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_password
DB_NAME=asl_db
```

### 5️⃣ Run Application

```bash id="cmd4"
python app.py
```

👉 Open: http://localhost:5000

---

## 🔐 Security Best Practices

* Environment variables used for secrets
* No hardcoded credentials
* `.env` excluded via `.gitignore`

---

## 🚀 Future Enhancements

* 🤖 Deep Learning model (CNN/LSTM) for higher accuracy
* 🧠 NLP-based sentence correction
* 📱 Mobile app integration
* ☁️ Cloud deployment (AWS / Render)
* ⚛️ React frontend for scalability

---

## 📈 Impact

This system can be used in:

* 🏫 Education (ASL learning platforms)
* 🏥 Healthcare communication
* 🏢 Accessibility tools in workplaces
* 🤖 Human-computer interaction systems

---

## 🤝 Contributing

Contributions are welcome!
Fork the repo and submit a pull request 🚀

---

## 📜 License

MIT License

---

## 👩‍💻 Author

**Yashi Mishra**
B.Tech in AI-ML

---