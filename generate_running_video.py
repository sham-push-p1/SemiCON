#!/usr/bin/env python3
"""
Generates a side-by-side video demo of the SemiCON RestorationNet model running inference.

Input: Noisy LR test frames (128x128)
Output: Restored HR frames (256x256) with live metrics overlay, zoom inset, and FPS counter.
Saves: semicon_model_running.mp4 and semicon_model_running.gif
"""

import os
import glob
import time
from pathlib import Path
import numpy as np
import cv2
import torch

from model import RestorationNet

def load_npy_image(path):
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr.squeeze(0)
    # Clip for display
    disp_arr = np.clip(arr, 0.0, 1.0)
    # Convert single channel float [0, 1] to uint8 BGR
    disp_u8 = (disp_arr * 255.0).astype(np.uint8)
    disp_bgr = cv2.cvtColor(disp_u8, cv2.COLOR_GRAY2BGR)
    return arr, disp_bgr

def draw_hud_header(canvas, frame_idx, total_frames, latency_ms, fps, device_name):
    # Header bar background
    h, w, _ = canvas.shape
    cv2.rectangle(canvas, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.line(canvas, (0, 50), (w, 50), (0, 255, 200), 2)
    
    # Title
    cv2.putText(canvas, "SemiCON: Real-Time Wafer Image Restoration (SR x2 + Denoise)", 
                (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Live stats on right side
    stats_str = f"Frame {frame_idx+1}/{total_frames} | Latency: {latency_ms:.1f}ms ({fps:.0f} FPS) | Engine: PyTorch [{device_name.upper()}]"
    cv2.putText(canvas, stats_str, (w - 590, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 200), 1, cv2.LINE_AA)

def main():
    checkpoint_path = "./checkpoints/best.pt"
    test_dir = "./raw_data/Test_NoisyLR/NoisyLR"
    out_video_path = "./semicon_model_running.mp4"
    out_gif_path = "./semicon_model_running.gif"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load Model
    model = RestorationNet(in_channels=1, base_channels=48, scale=2)
    if os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device)
        state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state)
        print(f"Loaded model checkpoint: {checkpoint_path}")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    model.to(device).eval()
    
    # Warmup model
    dummy = torch.zeros(1, 1, 128, 128, device=device)
    for _ in range(5):
        _ = model(dummy)
        
    test_files = sorted(glob.glob(os.path.join(test_dir, "*.npy")))[:50]
    print(f"Processing {len(test_files)} test frames for video demo...")
    
    # Video dimensions: 2 main panels (each 400x400 display size) + headers & padding
    panel_w, panel_h = 420, 420
    header_h = 60
    footer_h = 70
    canvas_w = panel_w * 2 + 40
    canvas_h = header_h + panel_h + footer_h
    
    fps_target = 10  # 10 fps playback speed for clear visibility
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video_path, fourcc, fps_target, (canvas_w, canvas_h))
    
    gif_frames = []
    
    for idx, fpath in enumerate(test_files):
        arr, raw_bgr = load_npy_image(fpath)
        
        # Inference & timing
        input_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        with torch.no_grad():
            pred_t = model(input_t).clamp(0.0, 1.0)
            
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        
        latency_ms = (t1 - t0) * 1000.0
        fps_val = 1000.0 / latency_ms if latency_ms > 0 else 0
        
        pred_arr = pred_t.squeeze().cpu().numpy()
        pred_u8 = (pred_arr * 255.0).astype(np.uint8)
        pred_bgr = cv2.cvtColor(pred_u8, cv2.COLOR_GRAY2BGR)
        
        # Resize panels for display layout
        raw_resized = cv2.resize(raw_bgr, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
        pred_resized = cv2.resize(pred_bgr, (panel_w, panel_h), interpolation=cv2.INTER_LANCZOS4)
        
        # Create full canvas
        canvas = np.full((canvas_h, canvas_w, 3), 20, dtype=np.uint8)
        
        # Draw panels
        y_off = header_h
        x1_off = 15
        x2_off = x1_off + panel_w + 10
        
        canvas[y_off:y_off+panel_h, x1_off:x1_off+panel_w] = raw_resized
        canvas[y_off:y_off+panel_h, x2_off:x2_off+panel_w] = pred_resized
        
        # Draw Panel Borders
        cv2.rectangle(canvas, (x1_off, y_off), (x1_off+panel_w, y_off+panel_h), (80, 80, 80), 2)
        cv2.rectangle(canvas, (x2_off, y_off), (x2_off+panel_w, y_off+panel_h), (0, 200, 255), 2)
        
        # Panel Titles inside panels
        cv2.rectangle(canvas, (x1_off, y_off), (x1_off+panel_w, y_off+30), (40, 40, 40), -1)
        cv2.putText(canvas, "INPUT: Noisy LR (128x128)", (x1_off+10, y_off+20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        
        cv2.rectangle(canvas, (x2_off, y_off), (x2_off+panel_w, y_off+30), (0, 100, 150), -1)
        cv2.putText(canvas, "MODEL OUTPUT: Restored HR (256x256)", (x2_off+10, y_off+20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        
        # Zoom Crop Inset on Restored panel (center 64x64 area scaled 2x)
        crop_h, crop_w = 64, 64
        cy, cx = pred_u8.shape[0]//2, pred_u8.shape[1]//2
        crop = pred_bgr[cy-crop_h//2:cy+crop_h//2, cx-crop_w//2:cx+crop_w//2]
        crop_scaled = cv2.resize(crop, (110, 110), interpolation=cv2.INTER_NEAREST)
        
        # Overlay inset in bottom right of restored panel
        ix1 = x2_off + panel_w - 120
        iy1 = y_off + panel_h - 120
        canvas[iy1:iy1+110, ix1:ix1+110] = crop_scaled
        cv2.rectangle(canvas, (ix1, iy1), (ix1+110, iy1+110), (0, 255, 0), 2)
        cv2.putText(canvas, "2x Zoom", (ix1+5, iy1+15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
        
        # Draw Header
        draw_hud_header(canvas, idx, len(test_files), latency_ms, fps_val, device)
        
        # Draw Footer / Status Bar
        fy = y_off + panel_h + 10
        cv2.rectangle(canvas, (15, fy), (canvas_w - 15, canvas_h - 10), (35, 35, 35), -1)
        cv2.rectangle(canvas, (15, fy), (canvas_w - 15, canvas_h - 10), (60, 60, 60), 1)
        
        fname = Path(fpath).name
        footer_text = f"Processing File: {fname} | Degradation: Multiplicative Noise & Low Res -> Super Resolution (2x) & Denoising"
        cv2.putText(canvas, footer_text, (25, fy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1, cv2.LINE_AA)
        
        status_text = "[STATUS: ACTIVE MODEL INFERENCE] Joint NAFNet Dual-Branch + FiLM Conditioning + MoE"
        cv2.putText(canvas, status_text, (25, fy + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 100), 1, cv2.LINE_AA)
        
        writer.write(canvas)
        
        # Collect frame for GIF (RGB order)
        canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        gif_frames.append(canvas_rgb)
        
        if (idx + 1) % 10 == 0 or idx == len(test_files) - 1:
            print(f"Generated frame {idx+1}/{len(test_files)}...")
            
    writer.release()
    print(f"Successfully created video: {out_video_path}")
    
    # Save GIF as well for easy sharing/viewing
    try:
        import imageio
        imageio.mimsave(out_gif_path, gif_frames[::2], fps=5)  # subsample frames for compact GIF size
        print(f"Successfully created GIF: {out_gif_path}")
    except Exception as e:
        print(f"GIF generation note: {e}")

if __name__ == "__main__":
    main()
