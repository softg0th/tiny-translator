# tiny-translator

Shitty but working manga (and manga-like-comics) translator. It was built by orchestrating numerous models and a lot of vibe coding. Might be useful for someone, I guess. 

Features:
1. Male/female recognizer for correct usage of pronouns;
2. Speech bubble recognizer;
3. OCR;
4. Translator.

Dependencies in requirements.txt might be incomplete (cuz I built this crap about half a year ago), but I will attach some of the models used:

1. yolov8n;
2. rizvandwiki/gender-classification-2;
3. comic-speech-bubble-detector;
4. manga-ocr-base.

You also could need:
1. A local LLM (mistral nemo via text generation webui API in my case);
2. Comic Sans (or another) font.

It would be an honor for me if such a tool were used to translate hentai!