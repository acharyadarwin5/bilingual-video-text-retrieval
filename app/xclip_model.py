"""
X-CLIP + M-CLIP Model for Nepali Video Retrieval
Adapted from Kaggle Notebook 1
"""
import torch
import torch.nn as nn
from transformers import XCLIPModel, AutoTokenizer
import numpy as np
import sys

# Ensure UTF-8 output on Windows consoles
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Check if multilingual_clip is available
try:
    from multilingual_clip import pt_multilingual_clip
    MCLIP_AVAILABLE = True
except ImportError:
    MCLIP_AVAILABLE = False
    print("[WARN] multilingual-clip not installed. Install with: pip install multilingual-clip torch")


class XCLIPMultilingualHF(nn.Module):
    def __init__(self, model_name="microsoft/xclip-base-patch32", device='cuda'):
        super().__init__()
        self.device = device
        
        # 1. Load X-CLIP for video
        print("Loading X-CLIP video encoder...")
        self.xclip = XCLIPModel.from_pretrained(model_name).to(device)
        
        # 2. Load M-CLIP for text
        print("Loading M-CLIP multilingual text encoder...")
        if MCLIP_AVAILABLE:
            mclip_name = 'M-CLIP/XLM-Roberta-Large-Vit-B-32'
            self.mclip_model = pt_multilingual_clip.MultilingualCLIP.from_pretrained(mclip_name).to(device)
            self.mclip_tokenizer = AutoTokenizer.from_pretrained(mclip_name)
        else:
            raise ImportError("M-CLIP is required. Install: pip install multilingual-clip")
        
        # 3. Synchronize parameters
        self.logit_scale = self.xclip.logit_scale
        
    def encode_text(self, captions):
        if isinstance(captions, str):
            captions = [captions]
        
        tokens = self.mclip_tokenizer(captions, padding=True, return_tensors='pt')
        tokens = {k: v.to(self.device) for k, v in tokens.items()}
        
        # M-CLIP forward pass
        outputs = self.mclip_model.transformer(**tokens)
        embs = outputs[0] if isinstance(outputs, (list, tuple)) else outputs.last_hidden_state
        
        # Attention-weighted pooling
        att = tokens['attention_mask']
        embs = (embs * att.unsqueeze(2)).sum(dim=1) / att.sum(dim=1)[:, None]
        
        # Final projection
        text_emb = self.mclip_model.LinearTransformation(embs)
        
        # Normalize
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        return text_emb.float()
    
    def encode_video(self, pixel_values):

        b, t, c, h, w = pixel_values.shape
        
        # 1. Spatial encoding (process all frames)
        vision_outputs = self.xclip.vision_model(pixel_values.view(-1, c, h, w))
        cls_768 = vision_outputs[1] if isinstance(vision_outputs, (list, tuple)) else vision_outputs.pooler_output
        
        # 2. Project 768 -> 512 (required for X-CLIP temporal transformer)
        cls_512 = self.xclip.visual_projection(cls_768)
        
        # 3. Temporal encoding (MIT - Message Interpolation Transformer)
        mit_outputs = self.xclip.mit(cls_512.view(b, t, -1))
        video_emb = mit_outputs[1] if isinstance(mit_outputs, (list, tuple)) else mit_outputs.pooler_output
        
        # Normalize
        video_emb = video_emb / video_emb.norm(dim=-1, keepdim=True)
        return video_emb
    
    def forward(self, pixel_values, captions):
        """
        Forward pass for training
        """
        v_emb = self.encode_video(pixel_values)
        t_emb = self.encode_text(captions)
        
        logits = self.logit_scale.exp() * (v_emb @ t_emb.T)
        return logits, v_emb, t_emb


# ============== Deployment Wrapper ==============
class DeployableXCLIPModel:
    """
    Wrapper for easy deployment in production
    """
    def __init__(self, weights_path, device='cpu'):
        self.device = device
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = XCLIPMultilingualHF(device=self.device)
        
        # Load fine-tuned weights (works on both CPU and GPU)
        if weights_path:
            try:
                logger_msg = f"Loading fine-tuned weights from {weights_path}..."
                print(logger_msg)
                state_dict = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print(f"[OK] Successfully loaded fine-tuned weights!")
                print(f"   Device: {self.device}")
                print(f"   Weights: {weights_path}")
            except Exception as e:
                print(f"[WARN] Could not load fine-tuned weights: {e}")
                print("   Using base pretrained weights only")
        else:
            print("[INFO] No weights path provided, using base pretrained weights only")
        
        self.model.eval()
        from transformers import XCLIPProcessor
        self.processor = XCLIPProcessor.from_pretrained("microsoft/xclip-base-patch32")
    
    def encode_text(self, text):
        """Encode single text query"""
        with torch.no_grad():
            emb = self.model.encode_text(text)
        return emb.cpu().numpy()
    
    def encode_video_from_frames(self, frames):
        
        # Process frames - use positional argument to avoid keyword mismatch bug
        # 'videos' expects a list of videos (each a list of frames)
        inputs = self.processor.image_processor([list(frames)], return_tensors="pt")
        pixel_values = inputs['pixel_values'].to(self.device)
        
        with torch.no_grad():
            emb = self.model.encode_video(pixel_values)
        
        return emb.cpu().numpy().flatten()