import torch
import torchaudio
import transformers
import peft
import jiwer
import gradio

print("PyTorch:", torch.__version__)
print("GPU available:", torch.cuda.is_available())
print("Transformers:", transformers.__version__)
print("All good!")