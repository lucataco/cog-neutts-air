# Prediction interface for Cog ⚙️
# https://cog.run/python

import os
import sys
import torch
import tempfile
import soundfile as sf
from cog import BasePredictor, Input, Path
sys.path.append("/neutts-air")
from neuttsair.neutts import NeuTTSAir

class Predictor(BasePredictor):
    def setup(self) -> None:
        """Load the model into memory to make running multiple predictions efficient"""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        backbone_device = device
        codec_device = device
        print(f"Using device: {device}")

        # Use local checkpoints for backbone if present; else default to HF repo name
        weights_path = "checkpoints"

        self.tts = NeuTTSAir(
            backbone_repo=weights_path,
            backbone_device=backbone_device,
            codec_repo="neuphonic/neucodec",
            codec_device=codec_device
        )
        print("NeuTTS Air model loaded successfully")

    def predict(
        self,
        text: str = Input(
            description="The text to synthesize as speech",
            default="My name is Dave, and um, I'm from London."
        ),
        ref_audio: Path = Input(
            description="Reference audio file (.wav) for voice cloning (3-15 seconds, mono, 16-44kHz)"
        ),
        ref_text: str = Input(
            description="Transcript of the reference audio (what is being said in the audio file)",
            default=""
        ),
    ) -> Path:
        """Run a single prediction on the model"""
        
        # If ref_text is empty, set a default example from HF Space
        if not ref_text or ref_text.strip() == "":
            ref_text = (
                "So I'm live on radio. And I say, well, my dear friend James here clearly, "
                "and the whole room just froze. Turns out I'd completely misspoken and mentioned our other friend."
            )
            print("Warning: No reference text provided. Using HF Space default text.")
        
        # Encode the reference audio
        print(f"Encoding reference audio: {ref_audio}")
        ref_codes = self.tts.encode_reference(str(ref_audio))
        
        # Generate speech
        print(f"Generating speech for: {text[:50]}...")
        wav = self.tts.infer(text, ref_codes, ref_text)
        
        # Save output to temporary file
        output_path = Path(tempfile.mktemp(suffix=".wav"))
        sf.write(str(output_path), wav, 24000)
        
        print(f"Speech generated successfully: {output_path}")
        return output_path
