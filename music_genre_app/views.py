import os
import math
import librosa
import numpy as np
from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from tensorflow.keras.models import load_model
import subprocess
from django.conf import settings
from .forms import AudioUploadForm

MODEL_PATH = "model/MusicGenre_CNN.h5"
model_cnn = load_model(MODEL_PATH)

genre_dict = {
    0: "disco",
    1: "pop",
    2: "classical",
    3: "metal",
    4: "rock",
    5: "blues",
    6: "hiphop",
    7: "reggae",
    8: "country",
    9: "jazz",
}


def process_input(audio_file_path, track_duration=30):
    SAMPLE_RATE = 22050
    NUM_MFCC = 13
    N_FFT = 2048
    HOP_LENGTH = 512
    NUM_SEGMENTS = 10
    SAMPLES_PER_TRACK = SAMPLE_RATE * track_duration
    samples_per_segment = int(SAMPLES_PER_TRACK / NUM_SEGMENTS)

    signal, sample_rate = librosa.load(audio_file_path, sr=SAMPLE_RATE)
    start = 0
    finish = samples_per_segment
    mfcc = librosa.feature.mfcc(
        y=signal[start:finish],
        sr=sample_rate,
        n_mfcc=NUM_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    return mfcc.T


def convert_mp3_to_wav(mp3_file_path):
    wav_file_path = mp3_file_path.replace(".mp3", ".wav")
    subprocess.call(["ffmpeg", "-y", "-i", mp3_file_path, wav_file_path])
    return wav_file_path


def run_prediction(audio_file_path):
    if audio_file_path.endswith(".mp3"):
        audio_file_path = convert_mp3_to_wav(audio_file_path)

    mfcc = process_input(audio_file_path)
    X_to_predict = mfcc[np.newaxis, ..., np.newaxis]
    prediction = model_cnn.predict(X_to_predict)
    predicted_index = np.argmax(prediction, axis=1)[0]
    return genre_dict[int(predicted_index)]


def predict_genre(request):
    if request.method == "POST" and request.FILES.get("audio_file"):
        audio_file = request.FILES["audio_file"]
        fs = FileSystemStorage(location=settings.MEDIA_ROOT)
        filename = fs.save(audio_file.name, audio_file)
        file_path = fs.path(filename)
        file_url = settings.MEDIA_URL + filename

        # Convert if MP3
        if file_path.endswith(".mp3"):
            wav_path = convert_mp3_to_wav(file_path)
            filename = os.path.basename(wav_path)
            file_url = settings.MEDIA_URL + filename
            file_path = wav_path

        predicted_genre = run_prediction(file_path)

        return render(
            request,
            "result.html",
            {"genre": predicted_genre, "audio_file_url": file_url},
        )

    # ✅ Handle GET requests (upload page)
    form = AudioUploadForm()
    return render(request, "upload.html", {"form": form})
