import torch
import librosa
import numpy as np
import time
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
import soundfile as sf
import os

def load_whisper_model():
    """Load Whisper Tiny model and processor"""
    print("Loading Whisper Tiny model...")
    
    # Load model and processor
    processor = AutoProcessor.from_pretrained("openai/whisper-tiny")
    model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-tiny")
    
    print("✅ Model loaded successfully!")
    return processor, model

def load_audio(audio_path, target_sr=16000):
    """Load and preprocess audio file"""
    print(f"Loading audio from: {audio_path}")
    
    # Load audio with librosa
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

def create_test_audio():
    """Create a simple test audio file for demonstration"""
    print("Creating test audio file...")
    
    # Generate a simple sine wave (440 Hz for 3 seconds)
    sample_rate = 16000
    duration = 3
    frequency = 440
    
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    # Add some noise to make it more realistic
    noise = 0.01 * np.random.randn(len(audio))
    audio = audio + noise
    
    # Save as WAV file
    test_audio_path = "test_audio.wav"
    sf.write(test_audio_path, audio, sample_rate)
    
    print(f"✅ Test audio created: {test_audio_path}")
    return test_audio_path

def main():
    """Main function to test Whisper Tiny"""
    print("🚀 Starting Whisper Tiny Test")
    print("=" * 50)
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Load model
        processor, model = load_whisper_model()
        
        # Create test audio (you can replace this with your own audio file)
        test_audio_path = create_test_audio()
        
        # Load audio
        audio = load_audio(test_audio_path)
        
        # Transcribe
        transcription = transcribe_audio(processor, model, audio, device)
        
        print("\n" + "=" * 50)
        print("📝 TRANSCRIPTION RESULT:")
        print(f"Text: {transcription}")
        print("=" * 50)
        
        # Clean up test file
        if os.path.exists(test_audio_path):
            os.remove(test_audio_path)
            print("🧹 Test audio file cleaned up")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please make sure all dependencies are installed correctly.")

if __name__ == "__main__":
    main() 