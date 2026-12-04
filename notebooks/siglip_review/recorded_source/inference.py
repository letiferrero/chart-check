"""Load a complete image-to-prediction model from either saved run."""
from pathlib import Path
import json
import torch
from torch import nn
from PIL import Image
from transformers import AutoImageProcessor, SiglipVisionModel
from run import CLASSES, PartialSiglip


class ImageClassifier(nn.Module):
    def __init__(self, encoder, heads, fine=None):
        super().__init__()
        self.encoder, self.heads, self.fine = encoder, heads, fine

    def forward(self, pixel_values):
        if self.fine is None:
            return self.heads(self.encoder(pixel_values=pixel_values).pooler_output)
        hidden = self.encoder.embeddings(pixel_values)
        for layer in self.encoder.encoder.layers[:-1]:
            output = layer(hidden, attention_mask=None)
            hidden = output[0] if isinstance(output, tuple) else output
        # Match the explicitly documented training-cache quantization.
        return self.fine(hidden.half().float())


def load_model(run_folder, device='cpu'):
    """Only load trusted checkpoints produced by this experiment."""
    if str(device).startswith('cuda') and torch.cuda.get_device_capability()[0] < 7: torch.backends.cudnn.enabled = False
    checkpoint = torch.load(Path(run_folder)/'best.pt', map_location='cpu', weights_only=False)
    config = checkpoint['config']; base = config['base_extraction_config']
    assert config['category_order'] == CLASSES
    sidecar = Path(run_folder).parent/'base_revision.json'
    revision = config.get('resolved_base_revision') or base.get('model_revision')
    if revision is None and sidecar.exists(): revision=json.loads(sidecar.read_text())['resolved_model_revision']
    assert revision, 'A pinned base-model revision or base_revision.json is required.'
    encoder = SiglipVisionModel.from_pretrained(base['model_id'], revision=revision, attn_implementation='eager')
    heads = nn.Linear(768, 13)
    fine = None
    if config['mode'] == 'frozen':
        heads.load_state_dict(checkpoint['model_state_dict'])
    else:
        # The selected last block, normalization and pooling modules are shared with the base encoder.
        fine = PartialSiglip(encoder, heads)
        fine.load_state_dict(checkpoint['model_state_dict'])
    model = ImageClassifier(encoder, heads, fine).to(device).eval()
    model.requires_grad_(False)
    processor = AutoImageProcessor.from_pretrained(base['model_id'], revision=revision)
    return model, processor


def predict_image(model, processor, image):
    rgba = image.convert('RGBA')
    rgb = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
    device = next(model.parameters()).device
    inputs = processor(images=[rgb], return_tensors='pt').to(device)
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(inputs['pixel_values']))[0].cpu().numpy()
    misleading = bool(probabilities[0] >= 0.5)
    ranked = sorted(range(12), key=lambda k: -float(probabilities[k+1]))
    return {
        'probability_misleading': float(probabilities[0]), 'is_misleading': misleading,
        'category_probabilities_given_misleading': {c:float(probabilities[k+1]) for k,c in enumerate(CLASSES)},
        'predicted_categories': [c for k,c in enumerate(CLASSES) if misleading and probabilities[k+1] >= 0.5],
        'top_two_categories': [CLASSES[k] for k in ranked[:2]] if misleading else [],
    }
