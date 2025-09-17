import re
from PIL import Image, ImageDraw
import torch
from transformers import AutoProcessor, Kosmos2_5ForConditionalGeneration
from config import MODEL_NAME, FINETUNED_MODEL_NAME

def post_process(y, scale_height, scale_width):
    """
    Post-process model output to extract bounding boxes and text.
    """
    pattern = r"<bbox><x_\d+><y_\d+><x_\d+><y_\d+></bbox>"
    bboxes_raw = re.findall(pattern, y)
    lines = re.split(pattern, y)[1:]
    bboxes = [list(map(int, re.findall(r"\d+", bb))) for bb in bboxes_raw]

    out_lines = []
    for i, box in enumerate(bboxes):
        if len(box) != 4:
            continue
        x0, y0, x1, y1 = box
        if x0 >= x1 or y0 >= y1:
            continue

        sx0 = int(x0 * scale_width)
        sy0 = int(y0 * scale_height)
        sx1 = int(x1 * scale_width)
        sy1 = int(y1 * scale_height)

        label = lines[i] if i < len(lines) else ""
        label = label.lstrip(", ").strip()
        out_lines.append(f"{sx0},{sy0},{sx1},{sy0},{sx1},{sy1},{sx0},{sy1},{label}")

    return "\n".join(out_lines)

def run_inference(image, output_path="output/output.png"):
    """
    Run inference on a single image and save the result with bounding boxes.
    """
    model = Kosmos2_5ForConditionalGeneration.from_pretrained(FINETUNED_MODEL_NAME, device_map="cuda", dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(MODEL_NAME)

    prompt = "<ocr>"
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    height, width = inputs.pop("height"), inputs.pop("width")
    raw_width, raw_height = image.size
    scale_height = raw_height / height
    scale_width = raw_width / width

    inputs = {k: v.to("cuda") if v is not None else None for k, v in inputs.items()}
    inputs["flattened_patches"] = inputs["flattened_patches"].to(torch.bfloat16)

    generated_ids = model.generate(**inputs, max_new_tokens=2000)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)

    output_text = post_process(generated_text[0], scale_height, scale_width)
    print(output_text)

    draw = ImageDraw.Draw(image)
    for line in output_text.strip().splitlines():
        coords = re.findall(r"-?\d+", line)[:8]
        if len(coords) < 8:
            continue
        xy = list(map(int, coords))
        draw.polygon(xy, outline="red")

    image.save(output_path)
    return image