import os
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# BLIP-large is significantly more accurate than vit-gpt2 for real-world image captioning
MODEL_NAME = os.environ.get("CAPTION_MODEL_NAME", "Salesforce/blip-image-captioning-large")

_processor = None
_model = None
_device = None


def _load_model():
    global _processor, _model, _device
    if _processor is not None and _model is not None:
        return
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    _processor = BlipProcessor.from_pretrained(MODEL_NAME)
    _model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(_device)
    _model.eval()


def is_model_loaded():
    return _model is not None


def describe_image_topk(image_path, top_k=3):
    try:
        _load_model()
        image = Image.open(image_path).convert("RGB")
        
        # PROMPT ENGINEERING: Guide the model to generate a high quality detailed description
        prompt_text = "a high quality detailed photo of"
        inputs = _processor(images=image, text=prompt_text, return_tensors="pt").to(_device)

        with torch.no_grad():
            # BEAM SEARCH TUNING: Optimized parameters for higher accuracy and detail
            beam_outputs = _model.generate(
                **inputs,
                max_new_tokens=75,
                min_length=15,               # Force more detail
                num_beams=max(8, top_k * 3), # Wider search space
                num_return_sequences=top_k,
                early_stopping=True,
                repetition_penalty=1.5,      # Reduce repetitive words
                length_penalty=1.2,          # Encourage slightly longer descriptions
                no_repeat_ngram_size=2,
            )

        captions = []
        for output in beam_outputs:
            decoded = _processor.decode(output, skip_special_tokens=True).strip()
            # Strip the conditioning prompt from the final output
            if decoded.lower().startswith(prompt_text.lower()):
                decoded = decoded[len(prompt_text):].strip()
            # Capitalize the first letter since we stripped the start
            if decoded:
                decoded = decoded[0].upper() + decoded[1:]
            
            if decoded and decoded not in captions:
                captions.append(decoded)

        # Also generate a nucleus-sampling caption for diversity
        if len(captions) < top_k:
            with torch.no_grad():
                sample_output = _model.generate(
                    **inputs,
                    max_new_tokens=75,
                    min_length=15,
                    do_sample=True,
                    top_p=0.9,
                    temperature=0.8,         # slightly more creative
                    repetition_penalty=1.5,
                    num_return_sequences=1,
                )
            sampled = _processor.decode(sample_output[0], skip_special_tokens=True).strip()
            if sampled.lower().startswith(prompt_text.lower()):
                sampled = sampled[len(prompt_text):].strip()
            if sampled:
                sampled = sampled[0].upper() + sampled[1:]
                
            if sampled and sampled not in captions:
                captions.append(sampled)

        if not captions:
            captions = ["Unable to generate a caption for this image."]

        return captions[:top_k]

    except Exception as e:
        return [f"Unable to generate a caption right now. Please try another image."]


def describe_image(image_path):
    return describe_image_topk(image_path, top_k=1)[0]
