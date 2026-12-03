"""Download the free voice models Jarvis needs into D:\\Jarvis\\models."""
import urllib.request
from pathlib import Path

import openwakeword.utils
from faster_whisper import WhisperModel

MODELS = Path(__file__).resolve().parent.parent / "models"
PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/alan/medium/"
PIPER_FILES = ["en_GB-alan-medium.onnx", "en_GB-alan-medium.onnx.json"]


def main():
    (MODELS / "piper").mkdir(parents=True, exist_ok=True)
    (MODELS / "wakeword").mkdir(parents=True, exist_ok=True)
    (MODELS / "whisper").mkdir(parents=True, exist_ok=True)

    for name in PIPER_FILES:
        target = MODELS / "piper" / name
        if not target.exists():
            print(f"Downloading {name}")
            urllib.request.urlretrieve(PIPER_BASE + name, target)

    print("Downloading wake word models")
    openwakeword.utils.download_models(
        model_names=["hey_jarvis"], target_directory=str(MODELS / "wakeword")
    )

    print("Downloading speech recognition model")
    WhisperModel("small", device="cpu", compute_type="int8", download_root=str(MODELS / "whisper"))


if __name__ == "__main__":
    main()
