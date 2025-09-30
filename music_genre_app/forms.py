from django import forms


class AudioUploadForm(forms.Form):
    audio_file = forms.FileField(label="Upload audio file (.wav or .mp3)")
