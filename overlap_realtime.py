import pyaudio
import numpy as np
import torch
import time
import sys
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

def record_and_transcribe_realtime(chunk_duration=2, overlap_ratio=0.5):
    """
    Real-time transcription with overlapping chunks for better accuracy
    
    Args:
        chunk_duration (int): Duration of each chunk in seconds
        overlap_ratio (float): Ratio of overlap between chunks (0.0 to 1.0)
    """
    print("🎤 Real-time Transcription with Overlapping Chunks")
    print("=" * 60)
    
    # Audio parameters
    sample_rate = 16000
    chunk_size = int(sample_rate * chunk_duration)
    overlap_size = int(chunk_size * overlap_ratio)
    chunk = 1024
    format = pyaudio.paInt16
    channels = 1
    
    # Load model
    print("Loading Whisper Tiny model...")
    processor = AutoProcessor.from_pretrained("openai/whisper-tiny")
    model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-tiny")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    print("✅ Model loaded successfully!")
    
    # Initialize PyAudio
    p = pyaudio.PyAudio()
    
    print(f"🎤 Starting real-time transcription (chunks: {chunk_duration}s, overlap: {overlap_ratio*100:.0f}%)")
    print("Speak now! Press Ctrl+C to stop.")
    print("=" * 60)
    
    try:
        # Open audio stream
        stream = p.open(
            format=format,
            channels=channels,
            rate=sample_rate,
            input=True,
            frames_per_buffer=chunk
        )
        
        audio_buffer = []
        frame_count = 0
        last_transcription = ""
        
        while True:
            # Read audio data
            data = stream.read(chunk, exception_on_overflow=False)
            audio_buffer.append(data)
            frame_count += chunk
            
            # When we have enough data for a chunk, process it
            if frame_count >= chunk_size:
                # Combine audio data
                audio_data = b''.join(audio_buffer)
                
                # Convert to numpy array
                audio_array = np.frombuffer(audio_data, dtype=np.int16)
                audio_array = audio_array.astype(np.float32) / 32768.0  # Normalize
                
                # Transcribe
                try:
                    inputs = processor(audio_array, sampling_rate=sample_rate, return_tensors="pt")
                    inputs = inputs.to(device)
                    
                    with torch.no_grad():
                        generated_ids = model.generate(
                            inputs["input_features"],
                            max_length=448,
                            do_sample=False,
                            temperature=0.0,
                            num_beams=1
                        )
                    
                    transcription = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
                    transcription = transcription.strip()
                    
                    if transcription and transcription != "" and transcription != last_transcription:
                        print(f"🎯 {transcription}")
                        last_transcription = transcription
                    
                except Exception as e:
                    print(f"❌ Transcription error: {e}")
                
                # Keep overlap for next chunk
                overlap_bytes = overlap_size * 2  # 2 bytes per sample
                if len(audio_data) > overlap_bytes:
                    # Keep the last part for overlap
                    audio_buffer = [audio_data[-overlap_bytes:]]
                    frame_count = overlap_size
                else:
                    # Reset if not enough data
                    audio_buffer = []
                    frame_count = 0
                
    except KeyboardInterrupt:
        print("\n🛑 Stopping recording...")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()
        print("✅ Real-time transcription stopped")

def main():
    """Main function"""
    chunk_duration = 2  # 2 seconds with overlap
    overlap_ratio = 0.5  # 50% overlap
    
    if len(sys.argv) > 1:
        try:
            chunk_duration = int(sys.argv[1])
        except ValueError:
            print("Usage: python overlap_realtime.py [chunk_duration_seconds]")
            return
    
    if len(sys.argv) > 2:
        try:
            overlap_ratio = float(sys.argv[2])
            if overlap_ratio < 0 or overlap_ratio >= 1:
                print("Overlap ratio must be between 0 and 1")
                return
        except ValueError:
            print("Usage: python overlap_realtime.py [chunk_duration] [overlap_ratio]")
            return
    
    record_and_transcribe_realtime(chunk_duration, overlap_ratio)

if __name__ == "__main__":
    main() 