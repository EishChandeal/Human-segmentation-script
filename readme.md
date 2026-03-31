# Human Segmentation CLI

A lightweight command-line tool for human segmentation using the **PP-HumanSeg** model. This script identifies human figures in an image and overlays a semantic color mask while preserving the original image context.

## Prerequisites

Ensure you have Python 3.8+ installed. You will need the following libraries:

```bash
pip install opencv-python numpy huggingface_hub
```

---

## Usage

Run the script from your terminal by providing the path to your input image.

### Basic Command

```bash
python main.py input_image.jpg
```

### Custom Output Path

```bash
python main.py path/to/photo.png --output processed_result.jpg
```

---

## 🖼️ Example

**Input image**

![Input](new_img.jpg)

**Output image**

![output](result.jpg)

---

## How it Works

1.  **Preprocessing**: Converts the input BGR image to RGB and resizes it to $192 \times 192$.
2.  **Inference**: The `PPHumanSeg` model generates a 2-channel probability map (Background vs. Human).
3.  **Post-processing**: The script extracts the human channel, applies a threshold to capture smaller figures, and resizes the mask back to the original dimensions.
4.  **Blending**: Uses `cv.addWeighted` to overlay the mask onto the original image.
