import os
os.environ["TORCHDYNAMO_DISABLE"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import torch
import torch.nn.functional as F
import timm
import numpy as np
from torchvision import transforms
from huggingface_hub import hf_hub_download
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import gradio as gr

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class_names_ordered = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

full_class_names = {
    'akiec': 'Actinic Keratoses',
    'bcc': 'Basal Cell Carcinoma',
    'bkl': 'Benign Keratosis',
    'df': 'Dermatofibroma',
    'mel': 'Melanoma',
    'nv': 'Melanocytic Nevi (Mole)',
    'vasc': 'Vascular Lesion'
}

model_path = hf_hub_download(repo_id="J1nz05/skin-lesion-classifier-efficientnet", filename="best_model.pth")

model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=7)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

target_layers = [model.conv_head]
cam = GradCAM(model=model, target_layers=target_layers)

example_paths = [
    "examples/akiec_example.jpg",
    "examples/bcc_example.jpg",
    "examples/bkl_example.jpg",
    "examples/df_example.jpg",
    "examples/mel_example.jpg",
    "examples/nv_example.jpg",
    "examples/vasc_example.jpg",
]


def predict_skin_lesion(image):
    image = image.convert('RGB')
    input_tensor = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probs = F.softmax(output, dim=1)[0]

    result = {full_class_names[class_names_ordered[i]]: float(probs[i]) for i in range(len(class_names_ordered))}

    grayscale_cam = cam(input_tensor=input_tensor)[0]

    img_np = np.array(image.resize((224, 224))) / 255.0
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    return result, visualization


with gr.Blocks(title="Skin Lesion Classifier") as demo:
    gr.Markdown("# Skin Lesion Classifier (Research/Educational Tool)")
    gr.Markdown("""
    **⚠️ Not for clinical or diagnostic use.** This is a research and educational prototype trained on the HAM10000 
    dataset. It is not validated for real-world medical diagnosis and should never replace professional medical 
    evaluation. If you have a concerning skin lesion, please consult a dermatologist.
    """)

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload a dermatoscopic image")
            predict_btn = gr.Button("Analyze")
            gr.Examples(examples=example_paths, inputs=image_input)
        with gr.Column():
            label_output = gr.Label(num_top_classes=7, label="Prediction Confidence")
            cam_output = gr.Image(label="Grad-CAM: What the model focused on")

    predict_btn.click(fn=predict_skin_lesion, inputs=image_input, outputs=[label_output, cam_output])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7862)