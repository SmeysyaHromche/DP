import torch

from src.model import BaseLineModel, DiarizenModel


print(f"PyTorch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

print("\nLoading WeSpeaker...")
wespeaker_model = BaseLineModel()
print(f"WeSpeaker device: {next(wespeaker_model.model.model.parameters()).device}")

print("\nLoading DiariZen...")
diarizen_model = DiarizenModel()
print(f"DiariZen device: {diarizen_model.diar_pipeline.device}")