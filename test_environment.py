import torch
import torchaudio
import numpy
import wespeaker
import onnxruntime

from diarizen.pipelines.inference import DiariZenPipeline

print("PyTorch:", torch.__version__)
print("TorchAudio:", torchaudio.__version__)
print("NumPy:", numpy.__version__)
print("CUDA available:", torch.cuda.is_available())
print("ONNX providers:", onnxruntime.get_available_providers())

print("WeSpeaker: OK")
print("DiariZen: OK")