# subtitle_translator.py
import whisper, pysrt
from transformers import pipeline

def transcribe(video_path, target_lang="id"):
    model = whisper.load_model("medium")
    result = model.transcribe(video_path)
    subs = pysrt.SubRipFile()
    for i, seg in enumerate(result['segments']):
        subs.append(pysrt.SubRipItem(i+1,
            start=pysrt.SubRipTime(seconds=seg['start']),
            end=pysrt.SubRipTime(seconds=seg['end']),
            text=seg['text']))
    subs.save("subtitle_en.srt", encoding='utf-8')

    print("Translating...")
    translator = pipeline("translation", model="Helsinki-NLP/opus-mt-en-id")
    translated_subs = pysrt.SubRipFile()
    for s in subs:
        t = translator(s.text)[0]['translation_text']
        s.text = t
        translated_subs.append(s)
    translated_subs.save("subtitle_id.srt", encoding='utf-8')

    return "subtitle_id.srt"
