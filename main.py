import cv2 as cv
import numpy as np
import argparse
from huggingface_hub import hf_hub_download
from pp_humanseg import PPHumanSeg

def get_color_map_list(num_classes=256):
    """Generates a color map for visualization (from OpenCV Zoo)"""
    num_classes += 1
    color_map = num_classes * [0, 0, 0]
    for i in range(0, num_classes):
        j, lab = 0, i
        while lab:
            color_map[i * 3] |= (((lab >> 0) & 1) << (7 - j))
            color_map[i * 3 + 1] |= (((lab >> 1) & 1) << (7 - j))
            color_map[i * 3 + 2] |= (((lab >> 2) & 1) << (7 - j))
            j += 1
            lab >>= 3
    return np.array(color_map[3:]).reshape(256, 3).astype(np.uint8)

def visualize(image, mask, weight=0.6):
    """Blends the segmentation mask with the original image"""
    color_map = get_color_map_list()
    

    c1 = cv.LUT(mask, color_map[:, 0])
    c2 = cv.LUT(mask, color_map[:, 1])
    c3 = cv.LUT(mask, color_map[:, 2])
    pseudo_img = np.dstack((c1, c2, c3))


    return cv.addWeighted(image, weight, pseudo_img, 1 - weight, 0)

def run_segmentation(input_path, output_path):

    model_path = hf_hub_download(
        repo_id="opencv/human_segmentation_pphumanseg", 
        filename="human_segmentation_pphumanseg_2023mar.onnx"
    )
    model = PPHumanSeg(modelPath=model_path)

    image = cv.imread(input_path)
    if image is None:
        print("Error: Could not load image.")
        return
    
    h, w = image.shape[:2]
    
    
    image_rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB)
   
    input_blob = cv.resize(image_rgb, (192, 192))
    result = model.infer(input_blob)
   
    mask = cv.resize(result[0, :, :], (w, h), interpolation=cv.INTER_NEAREST)
    vis_result_rgb = visualize(image_rgb, mask)

    final_output = cv.cvtColor(vis_result_rgb, cv.COLOR_RGB2BGR)
    
    cv.imwrite(output_path, final_output)
    print(f"Done! Result saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Path to input image")
    parser.add_argument("--output", default="result.jpg", help="Output filename")
    args = parser.parse_args()

    run_segmentation(args.input, args.output)