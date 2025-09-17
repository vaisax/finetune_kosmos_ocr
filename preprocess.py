import re
import torch
from config import MODEL_NAME

def preprocess_batch(pdf_cells_list, img_sizes, target_sizes):
    """
    Preprocess a batch of pdf_cells to match Kosmos-2.5's input format.
    """
    outputs = []
    for pdf_cells, img_size, target_size in zip(pdf_cells_list, img_sizes, target_sizes):
        img_w, img_h = img_size
        target_w, target_h = target_size

        if not pdf_cells:
            cells = []
        elif isinstance(pdf_cells[0], list):
            cells = [cell for group in pdf_cells if group for cell in group]
        else:
            cells = pdf_cells

        scale_x = target_w / float(img_w)
        scale_y = target_h / float(img_h)

        lines = []
        for cell in cells:
            if "bbox" not in cell:
                continue
            x, y, w, h = map(float, cell["bbox"])

            x0 = max(0.0, x)
            y0 = max(0.0, y)
            x1 = min(img_w, x + w)
            y1 = min(img_h, y + h)
            if (x1 - x0) < 1.0 or (y1 - y0) < 1.0:
                continue

            px0 = int(round((x0 * scale_x)))
            py0 = int(round((y0 * scale_y)))
            px1 = int(round((x1 * scale_x)))
            py1 = int(round((y1 * scale_y)))
            if not (px1 > px0 and py1 > py0):
                continue

            text = re.sub(r"\s+", " ", cell["text"].replace("\r", " ")).strip()
            text = text.replace("<", "‹").replace(">", "›")
            lines.append(f"<bbox><x_{px0}><y_{py0}><x_{px1}><y_{py1}></bbox>{text}")

        outputs.append("\n".join(lines))
    return outputs

def collate_fn(examples, processor):
    """
    Collate and preprocess batch for training.
    """
    images = [example["image"].convert("RGB") for example in examples]
    pdf_cells_list = [example["pdf_cells"] for example in examples]
    img_sizes = [img.size for img in images]

    target_sizes = []
    for img in images:
        inp = processor(images=img, return_tensors="pt")
        target_sizes.append((int(inp["width"]), int(inp["height"])))

    targets = preprocess_batch(pdf_cells_list, img_sizes, target_sizes)

    PROMPT = "<ocr>"
    full_texts = [PROMPT + t for t in targets]

    inputs = processor(text=full_texts, images=images, return_tensors="pt", padding=True, truncation=True)

    labels = inputs["input_ids"].clone()
    prompt_ids_batch = processor.tokenizer([PROMPT] * len(full_texts), add_special_tokens=True).input_ids

    for idx, prompt_ids in enumerate(prompt_ids_batch):
        labels[idx, :len(prompt_ids)] = -100

    inputs["labels"] = labels
    return inputs