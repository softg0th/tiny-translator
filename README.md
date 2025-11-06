# tiny-translator

Shitty, but working manga and manga-like translator. It was built via orchestrating numerous models and lotta vibe coding. It could be useful for someone, I guess. Features:
1. Male/female recognizer for correct usage of pronouns;
2. Speech bubble recognizer;
3. OCR;
4. Translator.

Dependensies in the requirements.txt could be incomplete (cuz I built this crap about half a year ago), but I will attach some of the models used:

1. yolov8n;
2. rizvandwiki/gender-classification-2;
3. comic-speech-bubble-detector;
4. manga-ocr-base.

You also could need:
1. A local LLM (mistral nemo via text generation webui API in my case);
2. A comic sans (or another) font.

It would be an honor for me if such a tool were used to translate hentai!