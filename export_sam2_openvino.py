import openvino as ov
import torch
import warnings
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from sam2.sam2_image_predictor import SAM2ImagePredictor
from ov_sam2_helper import SamImageEncoderModel, SamImageMaskPredictionModel, ResizeLongestSide, preprocess_image, postprocess_masks, show_mask, show_points

# Hàm tải và lưu ảnh ví dụ
def download_image(url, filename):
    import requests
    response = requests.get(url)
    with open(filename, 'wb') as f:
        f.write(response.content)

# Tải ảnh ví dụ
image_url = "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/truck.jpg"
image_path = "truck.jpg"
if not Path(image_path).exists():
    download_image(image_url, image_path)

# Load ảnh
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Load SAM2 model từ Hugging Face
predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large", device="cpu")

# Khởi tạo OpenVINO core và resizer
core = ov.Core()
resizer = ResizeLongestSide(1024)

# Export Image Encoder
ov_encoder_path = Path("ov_image_encoder.xml")
if not ov_encoder_path.exists():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        image_encoder = SamImageEncoderModel(predictor)
        ov_encoder_model = ov.convert_model(
            image_encoder,
            example_input=torch.zeros(1, 3, 1024, 1024),
            input=([1, 3, 1024, 1024],),
        )
        ov.save_model(ov_encoder_model, ov_encoder_path)
ov_encoder_model = core.read_model(ov_encoder_path)
ov_encoder = core.compile_model(ov_encoder_model, "CPU")  # Hoặc "AUTO"

# Export Mask Predictor
ov_mask_predictor_path = Path("ov_mask_predictor.xml")
if not ov_mask_predictor_path.exists():
    exportable_model = SamImageMaskPredictionModel(predictor.model, multimask_output=False)
    embed_dim = predictor.model.sam_prompt_encoder.embed_dim
    embed_size = predictor.model.sam_prompt_encoder.image_embedding_size
    hf_sizes = predictor._bb_feat_sizes
    dummy_inputs = {
        "image_embeddings": torch.randn(1, embed_dim, *embed_size, dtype=torch.float),
        "high_res_feats_256": torch.randn(1, 32, *hf_sizes[0], dtype=torch.float),
        "high_res_feats_128": torch.randn(1, 64, *hf_sizes[1], dtype=torch.float),
        "point_coords": torch.randint(low=0, high=1024, size=(1, 5, 2), dtype=torch.float),
        "point_labels": torch.randint(low=0, high=4, size=(1, 5), dtype=torch.float),
    }
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        ov_mask_predictor_model = ov.convert_model(exportable_model, example_input=dummy_inputs)
        ov.save_model(ov_mask_predictor_model, ov_mask_predictor_path)
ov_mask_predictor_model = core.read_model(ov_mask_predictor_path)
ov_predictor = core.compile_model(ov_mask_predictor_model, "CPU")

# Preprocess và encode ảnh
preprocessed_image = preprocess_image(image, resizer)
encoding_results = ov_encoder(preprocessed_image)
image_embeddings = encoding_results[ov_encoder.output(0)]
high_res_256 = encoding_results[ov_encoder.output(1)]
high_res_128 = encoding_results[ov_encoder.output(2)]

# Prompt: Một điểm ví dụ
input_point = np.array([[500, 375]])
input_label = np.array([1])
coord = np.concatenate([input_point, np.array([[0.0, 0.0]])], axis=0)[None, :, :]
label = np.concatenate([input_label, np.array([-1])], axis=0)[None, :].astype(np.float32)
coord = resizer.apply_coords(coord, image.shape[:2]).astype(np.float32)

# Inference mask
inputs = {
    "image_embeddings": image_embeddings,
    "high_res_feats_256": high_res_256,
    "high_res_feats_128": high_res_128,
    "point_coords": coord,
    "point_labels": label,
}
results = ov_predictor(inputs)
masks = results[ov_predictor.output(0)]
masks = postprocess_masks(masks, image.shape[:-1], resizer)
masks = masks > 0.0

# Visualize
plt.figure(figsize=(10, 10))
plt.imshow(image)
show_mask(masks, plt.gca())
show_points(input_point, input_label, plt.gca())
plt.axis("off")
plt.savefig("output.png")  # Lưu kết quả thay vì hiển thị
print("Kết quả đã lưu tại output.png")