import pyaudio
import wave
import os
import sys
import time
from datetime import datetime
import torch
import librosa
import numpy as np
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

def record_audio(filename="recorded_audio.wav", duration=5, sample_rate=16000):
    """Record audio from microphone and save to WAV file"""
    
    # Audio recording parameters
    chunk = 1024
    format = pyaudio.paInt16
    channels = 1  # Mono for Whisper
    
    # Initialize PyAudio
    p = pyaudio.PyAudio()
    
    print(f"🎤 Recording for {duration} seconds...")
    print("Speak now!")
    
    # Open stream
    stream = p.open(
        format=format,
        channels=channels,
        rate=sample_rate,
        input=True,
        frames_per_buffer=chunk
    )
    
    frames = []
    
    # Record audio
    for i in range(0, int(sample_rate / chunk * duration)):
        data = stream.read(chunk)
        frames.append(data)
        
        # Show progress
        progress = (i + 1) / (sample_rate / chunk * duration) * 100
        print(f"\rRecording... {progress:.1f}%", end="", flush=True)
    
    print("\n✅ Recording complete!")
    
    # Stop and close the stream
    stream.stop_stream()
    stream.close()
    p.terminate()
    
    # Save the recorded data as a WAV file
    wf = wave.open(filename, 'wb')
    wf.setnchannels(channels)
    wf.setsampwidth(p.get_sample_size(format))
    wf.setframerate(sample_rate)
    wf.writeframes(b''.join(frames))
    wf.close()
    
    print(f"💾 Audio saved to: {filename}")
    return filename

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

def record_and_transcribe(duration=5):
    """Record audio and transcribe it"""
    print("🎤 Record and Transcribe with Whisper Tiny")
    print("=" * 50)
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        # Load model first
        processor, model = load_whisper_model()
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recording_{timestamp}.wav"
        
        # Record audio
        recorded_file = record_audio(filename, duration)
        
        # Load and transcribe
        audio = load_audio(recorded_file)
        transcription = transcribe_audio(processor, model, audio, device)
        
        print("\n" + "=" * 50)
        print("📝 TRANSCRIPTION RESULT:")
        print(f"Text: {transcription}")
        print("=" * 50)
        
        # Ask if user wants to keep the file
        keep_file = input("\nKeep the audio file? (y/n): ").strip().lower()
        if keep_file != 'y':
            os.remove(recorded_file)
            print("🗑️ Audio file deleted")
        else:
            print(f"💾 Audio file kept: {recorded_file}")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please make sure all dependencies are installed correctly.")

def main():
    """Main function"""
    print("🎤 Record and Transcribe with Whisper Tiny")
    print("=" * 50)
    
    if len(sys.argv) > 1:
        # Command line usage
        try:
            duration = int(sys.argv[1])
            record_and_transcribe(duration)
        except ValueError:
            print("Usage: python record_and_transcribe.py [duration_in_seconds]")
    else:
        # Interactive mode
        while True:
            try:
                duration = input("Enter recording duration in seconds (default: 5): ").strip()
                if duration == "":
                    duration = 5
                else:
                    duration = int(duration)
                if duration > 0:
                    break
                else:
                    print("Duration must be greater than 0")
            except ValueError:
                print("Please enter a valid number")
        
        record_and_transcribe(duration)

if __name__ == "__main__":
    main() 