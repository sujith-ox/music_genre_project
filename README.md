# Automated Acoustic Feature Extraction and Multi-Label Music Genre Classification

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![Django](https://img.shields.io/badge/django-4.2-green)](https://www.djangoproject.com/)
[![TensorFlow](https://img.shields.io/badge/tensorflow-2.x-orange)](https://www.tensorflow.org/)

## Overview

**Automated Acoustic Feature Extraction and Multi-Label Music Genre Classification** is a full-stack web application that predicts the genre of an uploaded music track. The system uses **MFCC feature extraction** and a **Convolutional Neural Network (CNN)** to classify audio files into multiple music genres. The project demonstrates end-to-end integration of machine learning models into a Django-based web app.

---

## Features

* **Multi-Genre Classification**: Predicts the genre of an audio track (e.g., Pop, Rock, Jazz, Classical, HipHop, etc.)
* **Automated Feature Extraction**: Uses Librosa to extract MFCCs and other acoustic features.
* **Django Web Application**: Provides a user-friendly interface for uploading audio and viewing predictions.
* **Supports MP3 & WAV formats**: Automatically converts MP3 to WAV for processing.
* **Accuracy**: Achieves ~84% accuracy on the test dataset.

---

## Tech Stack

* **Backend**: Django, Python
* **Machine Learning**: TensorFlow/Keras, Librosa, NumPy
* **Frontend**: HTML, Bootstrap
* **Database**: SQLite (via Django ORM)

---

## Installation

1. **Clone the repository**:

```bash
git clone https://github.com/your-username/Automated-Music-Genre-Classification.git
cd Automated-Music-Genre-Classification
```

2. **Create a virtual environment and activate it**:

```bash
python3 -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
```

3. **Install dependencies**:

```bash
pip install -r requirements.txt
```

4. **Run migrations**:

```bash
python manage.py migrate
```

5. **Start the development server**:

```bash
python manage.py runserver
```

6. Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

---

## Usage

1. Register or login to the application.
2. Upload an audio file in MP3 or WAV format.
3. Click **Predict Genre** to get the predicted genre of your track.

---

## Project Structure

```
sentiment_project/
│
├── manage.py
├── requirements.txt
├── model/                 # Trained CNN model
│   └── MusicGenre_CNN.h5
├── media/                 # Uploaded audio files
├── templates/             # HTML templates
│   ├── upload.html
│   └── result.html
├── static/                # Static files (CSS, JS)
└── music_app/             # Django app
    ├── views.py
    ├── forms.py
    └── ...
```

---

## Future Improvements

* Deploy the app on free hosting platforms like **Render**, **Railway**, or **PythonAnywhere**.
* Improve accuracy using larger datasets and more advanced architectures like **ResNet** or **Attention-based CNNs**.
* Add **multi-label support** for tracks with multiple genres.

---

## License

This project is licensed under the MIT License – see the [LICENSE](LICENSE) file for details.

---
