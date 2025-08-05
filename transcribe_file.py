import torch
import librosa
import numpy as np
import time
import sys
import os
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

def load_whisper_model():
    """Load Whisper Tiny model and processor"""
    print("Loading Whisper Tiny model...")
    
    processor = AutoProcessor.from_pretrained("openai/whisper-tiny")
    model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-tiny")
    
    print("✅ Model loaded successfully!")
    return processor, model

def load_audio(audio_path, target_sr=16000):
    """Load and preprocess audio file"""
    print(f"Loading audio from: {audio_path}")
    
    audio, sr = librosa.load(audio_path, sr=target_sr)
    
    # Convert to mono if stereo
    if len(audio.shape) > 1:
        audio = np.mean(audio, axis=1)
    
    print(f"✅ Audio loaded: {len(audio)} samples at {sr}Hz")
    return audio

def transcribe_audio(processor, model, audio, device="cpu"):
    """Transcribe audio using Whisper Tiny"""
    print("Transcribing audio...")
    
    # Start timing
    start_time = time.time()
    
    # Move model to device
    model = model.to(device)
    
    # Process audio
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    inputs = inputs.to(device)
    
    # Generate transcription
    with torch.no_grad():
        generated_ids = model.generate(
            inputs["input_features"],
            max_length=448,
            do_sample=False,
            temperature=0.0,
            num_beams=1
        )
    
    # Decode transcription
    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Calculate elapsed time
    elapsed_time = time.time() - start_time
    
    print(f"✅ Transcription completed in {elapsed_time:.2f} seconds!")
    return transcription

def main():
    """Main function to transcribe an audio file"""
    print("🎵 Transcribe Audio File with Whisper Tiny")
    print("=" * 50)
    
    # Check if audio file is provided
    if len(sys.argv) < 2:
        print("Usage: python transcribe_file.py <audio_file_path>")
        print("Example: python transcribe_file.py recording_20250731_215938.wav")
        return
    
    audio_file = sys.argv[1]
    
    # Check if file exists
    if not os.path.exists(audio_file):
        print(f"❌ Error: File '{audio_file}' not found")
        return
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Load model
        processor, model = load_whisper_model()
        
        # Load audio
        audio = load_audio(audio_file)
        
        # Transcribe
        transcription = transcribe_audio(processor, model, audio, device)
        
        print("\n" + "=" * 50)
        print("📝 TRANSCRIPTION RESULT:")
        print(f"Text: {transcription}")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please make sure the audio file is valid and all dependencies are installed.")

if __name__ == "__main__":
    main() 