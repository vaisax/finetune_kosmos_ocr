# Fine-Tuning Kosmos-2.5 for Grounded OCR

This project fine-tunes Microsoft's Kosmos-2.5 model on the DocLayNet dataset for grounded OCR. Kosmos-2.5 is a vision-language model that does OCR and understands document layouts, making it great for extracting text with bounding boxes. This code sets up data loading, preprocessing, training, and inference.

## Getting Started

1. Clone the repo:
   ```bash
   git clone https://github.com/vaisax/finetune_kosmos_ocr.git
   cd finetune_kosmos_ocr
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run training:
   ```bash
   python train.py
   ```
   This loads the DocLayNet dataset (test split), splits it 90/10, visualizes an example, and fine-tunes Kosmos-2.5. You’ll need a GPU (e.g., Colab with A100) for training.

4. Run inference:
   ```bash
   python -c "from inference import run_inference; from datasets import load_dataset; dataset = load_dataset('ds4sd/DocLayNet')['test']; run_inference(dataset[0]['image'])"
   ```
   This runs inference on the first test image and saves the output with bounding boxes to `output/output.png`.

## Project Structure
- `train.py`: Main script for loading data, visualizing, and training.
- `visualize.py`: Function to plot images with bounding boxes and text.
- `preprocess.py`: Preprocessing and collation for model input format.
- `inference.py`: Inference and post-processing for testing the model.
- `config.py`: Configuration settings (dataset, model, training params).
- `output/`: Folder for saving inference outputs (e.g., images).

## Notes
- The dataset is pulled from the Hugging Face hub (`ds4sd/DocLayNet`).
- Kosmos-2.5 expects images divisible by its patch size, and the preprocessing handles this with scaling.
- Check out the [Kosmos-2.5 repo](https://huggingface.co/microsoft/kosmos-2.5) or [demo](https://huggingface.co/spaces/nielsr/kosmos-2.5-demo) for more details.
- For VQA tasks, try [Kosmos-2.5-chat](https://huggingface.co/microsoft/kosmos-2.5-chat).
- Training uses `trackio` for experiment tracking and `accelerate` for GPU support.

## Requirements
- A GPU is recommended for training (e.g., CUDA-enabled).
- See `requirements.txt` for Python packages.

## License
Go bonkers!