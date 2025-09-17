from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from config import MIN_SIDE

def visualize_cells(img, pdf_cells):
    """
    Visualize an image with bounding boxes and text from pdf_cells.
    """
    W, H = img.size

    cells = []
    if pdf_cells and isinstance(pdf_cells[0], list):
        for group in pdf_cells:
            cells.extend(group)
    else:
        cells = pdf_cells or []

    def clip_xywh(x, y, w, h):
        x1, y1, x2, y2 = x, y, x + w, y + h
        if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
            return None

        x1 = max(0.0, x1)
        y1 = max(0.0, y1)
        x2 = min(W, x2)
        y2 = min(H, y2)

        if x2 - x1 < MIN_SIDE or y2 - y1 < MIN_SIDE:
            return None
        return x1, y1, x2 - x1, y2 - y1

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.imshow(img)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    for cell in cells:
        x, y, w, h = cell["bbox"]
        clipped = clip_xywh(x, y, w, h)
        if clipped is None:
            continue
        cx, cy, cw, ch = clipped
        ax.add_patch(Rectangle((cx, cy), cw, ch, fill=False, linewidth=1.5))
        ax.text(cx + 10, cy + 20, cell["text"], fontsize=8, va="center_baseline", color="red")

    plt.tight_layout()
    plt.show()
    plt.close(fig)