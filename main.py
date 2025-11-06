import pathlib
import logging
import sys

import torch
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import requests
import json
from paddleocr import PaddleOCR
from ultralytics import YOLO
import textwrap

from transformers import AutoModelForImageClassification

import torchvision.transforms as T

for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

logging.basicConfig(level=logging.INFO,
                    format='[%(levelname)s] %(message)s',
                    handlers=[logging.StreamHandler(sys.stdout)])

speech_bubble_model = YOLO("D:/code/projects/translator-pipeline/models/detector/comic-speech-bubble-detector.pt")
OAI_BASE = "http://localhost:5000"
FONT_PATH = "fonts/Comic Sans MS.ttf"

gender_model = AutoModelForImageClassification.from_pretrained("models/gender")
character_detector_model = YOLO("yolov8n.pt")


gender_processor = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


def classify_gender_from_image(pil_image: Image.Image):
    tensor = gender_processor(pil_image).unsqueeze(0)
    with torch.no_grad():
        logits = gender_model(tensor).logits
    predicted_class = logits.argmax(dim=-1).item()
    return gender_model.config.id2label[predicted_class]


def load_ocr_model():
    logging.info("Loading tuned PaddleOCR model for comic text...")

    return PaddleOCR(
        use_angle_cls=True,
        lang='en',
        use_gpu=True,
        rec_algorithm='CRNN',
        det_db_box_thresh=0.45,
        det_db_thresh=0.3,
        det_db_unclip_ratio=2.2,
        det_limit_side_len=2048,
        max_batch_size=16,
        rec_batch_num=8,
        show_log=False
    )


def detect_characters(img_np, img_pil):
    results = character_detector_model.predict(img_np)[0]
    characters = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        face_crop = img_pil.crop((x1, y1, x2, y2))
        gender = classify_gender_from_image(face_crop)

        characters.append({
            "bbox": (x1, y1, x2, y2),
            "gender": gender
        })

    return characters


def assign_bubble_to_character(bubble_box, characters):
    bx1, by1, bx2, by2 = bubble_box
    bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2

    best_char = None
    best_dist = float('inf')

    for char in characters:
        cx1, cy1, cx2, cy2 = char["bbox"]
        ccx, ccy = (cx1 + cx2) / 2, (cy1 + cy2) / 2

        dist = abs(bcx - ccx) + abs(bcy - ccy)
        if dist < best_dist:
            best_dist = dist
            best_char = char

    return best_char["gender"] if best_char else "unknown"


def llm_translate(text, gender="unknown"):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": f"""
                    Ты — профессиональный литературный переводчик. 
                    Переводи с английского на русский язык так, чтобы перевод звучал естественно, эмоционально и грамотно. 
                    Сохраняй пунктуацию, стиль и структуру текста. 
                    Если говорящий — {gender}, используй соответствующую форму речи. 
                    Если пол не определён, используй гендерно-нейтральную форму.
                    
                    Не добавляй комментариев. Не объясняй ничего. Просто выдай перевод:
                    
                    "{text}"
                    """
            }
        ],
        "use_stream": False,
        "n_predict": 256,
        "temperature": 0.7
    }

    logging.info(f"New LLM prompt: {payload}")

    try:
        response = requests.post(f"{OAI_BASE}/v1/chat/completions", json=payload, stream=False)
        response.raise_for_status()
        result = response.json()
        if result and result['choices']:
            logging.info(f"LLM output: '{result['choices'][0]['message']['content'].strip()}")
            return result['choices'][0]['message']['content'].strip()
        else:
            logging.warning(f"LLM translation failed for: '{text}'. Empty response.")
            return None
    except requests.exceptions.RequestException as e:
        logging.error(f"Error connecting to Ooba API: {e}")
        return None
    except json.JSONDecodeError as e:
        logging.error(f"Error decoding Ooba API response: {e}")
        return None


def fit_text_to_box(text, box, font_path, max_font_size=100, max_lines=5):
    x_min, y_min, x_max, y_max = box
    bubble_width = x_max - x_min
    bubble_height = y_max - y_min

    for font_size in range(max_font_size, 5, -1):
        font = ImageFont.truetype(font_path, font_size)
        char_width = font.getlength("A")
        max_chars_per_line = max(int(bubble_width // char_width), 1)

        wrapped = textwrap.wrap(text, width=max_chars_per_line)
        if len(wrapped) > max_lines:
            continue

        total_height = sum(font.getbbox(line)[3] - font.getbbox(line)[1] for line in wrapped)
        if total_height <= bubble_height * 0.9:
            return font, wrapped

    font = ImageFont.truetype(font_path, 10)
    return font, textwrap.wrap(text, width=20)


def draw_translated_text(image, text, box, ocr_coords=None,
                         font_path=FONT_PATH, text_color=(0, 0, 0), bg_color=(255, 255, 255)):
    draw = ImageDraw.Draw(image)

    if ocr_coords:
        xs = [x for quad in ocr_coords for x, _ in quad]
        ys = [y for quad in ocr_coords for _, y in quad]
        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))
        padding = 5
        draw.rectangle([(x_min - padding, y_min - padding),
                        (x_max + padding, y_max + padding)], fill=bg_color)
        box = (x_min, y_min, x_max, y_max)

    try:
        font, lines = fit_text_to_box(text, box, font_path)
    except IOError:
        logging.error(f"Font not found: {font_path}")
        return image

    x_min, y_min, x_max, y_max = box
    bubble_width = x_max - x_min
    bubble_height = y_max - y_min

    line_height = font.getbbox("A")[3] - font.getbbox("A")[1]
    total_height = line_height * len(lines)
    start_y = y_min + (bubble_height - total_height) // 2

    for i, line in enumerate(lines):
        line_width = font.getbbox(line)[2] - font.getbbox(line)[0]
        x = x_min + (bubble_width - line_width) // 2
        y = start_y + i * line_height
        draw.text((x, y), line, font=font, fill=text_color)

    return image


def process_comic_page(image_path, ocr_model, speech_bubble_model):
    logging.info(f"Processing comic page: {image_path.name}")
    img_pil = Image.open(image_path).convert("RGB")
    img_np = np.array(img_pil)
    characters = detect_characters(img_np, img_pil)
    results = speech_bubble_model.predict(img_np)

    recognized_text_per_bubble = []
    bubble_boxes = []

    for result in results:
        boxes_object = result.boxes
        if boxes_object is not None and len(boxes_object) > 0:
            boxes = boxes_object.xyxy.cpu().numpy()
            for box in boxes:
                x_min, y_min, x_max, y_max = map(int, box[:4])
                bubble_image = img_pil.crop((x_min, y_min, x_max, y_max))
                ocr_result = ocr_model.ocr(np.array(bubble_image), cls=True)

                if ocr_result and ocr_result[0]:
                    texts = []
                    text_coords = []

                    for line in ocr_result[0]:
                        local_coords = line[0]
                        global_coords = [[x + x_min, y + y_min] for x, y in local_coords]
                        text = line[1][0]
                        texts.append(text)
                        text_coords.append(global_coords)

                    full_text = "\n".join(texts).strip()
                    gender = assign_bubble_to_character((x_min, y_min, x_max, y_max), characters)
                    recognized_text_per_bubble.append((full_text, text_coords, gender))
                    bubble_boxes.append((x_min, y_min, x_max, y_max))

    translated_texts = []
    for original_text, _, gender in recognized_text_per_bubble:
        translated = llm_translate(original_text, gender)
        translated_texts.append(translated if translated else original_text)

    translated_image = img_pil.copy()
    for i, box in enumerate(bubble_boxes):
        if i < len(translated_texts):
            original_text, ocr_coords, _ = recognized_text_per_bubble[i]
            translated_text = translated_texts[i]
            translated_image = draw_translated_text(
                translated_image,
                translated_text,
                box,
                ocr_coords=ocr_coords
            )

    translated_image.save(f"{image_path.stem}_translated.png")
    logging.info(f"Translated image saved as {image_path.stem}_translated.png")


def main():
    images_path = pathlib.Path("D:/code/projects/translator-pipeline/test").resolve()
    if not images_path.is_dir():
        logging.error(f"{images_path} is not a directory.")
        sys.exit(1)

    image_files = list(images_path.glob("*.jpg")) + list(images_path.glob("*.jpeg")) + list(images_path.glob("*.png"))
    if not image_files:
        logging.error(f"No image files found in {images_path}")
        sys.exit(1)

    ocr_model = load_ocr_model()

    for image_path in image_files:
        process_comic_page(image_path, ocr_model, speech_bubble_model)


if __name__ == "__main__":
    main()
