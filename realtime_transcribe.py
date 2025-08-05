import pyaudio
import wave
import numpy as np
import torch
import librosa
import time
import threading
import queue
import sys
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq
from collections import deque

class RealtimeTranscriber:
    def __init__(self, chunk_duration=3, sample_rate=16000):
        """
        Initialize real-time transcriber
        
        Args:
            chunk_duration (int): Duration of each audio chunk in seconds
            sample_rate (int): Audio sample rate
        """
        self.chunk_duration = chunk_duration
        self.sample_rate = sample_rate
        self.chunk_size = int(sample_rate * chunk_duration)
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Audio parameters
        self.chunk = 1024
        self.format = pyaudio.paInt16
        self.channels = 1
        
        # Load model
        print("Loading Whisper Tiny model...")
        self.processor = AutoProcessor.from_pretrained("openai/whisper-tiny")
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-tiny")
        self.model = self.model.to(self.device)
        print("✅ Model loaded successfully!")
        
        # Initialize PyAudio
        self.p = pyaudio.PyAudio()
        
    def audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio stream"""
        if self.is_recording:
            self.audio_queue.put(in_data)
        return (in_data, pyaudio.paContinue)
    
    def record_audio(self):
        """Start recording audio"""
        print(f"🎤 Starting real-time transcription (chunks of {self.chunk_duration}s)")
        print("Speak now! Press Ctrl+C to stop.")
        print("=" * 60)
        
        self.is_recording = True
        
        # Open audio stream
        stream = self.p.open(
            format=self.format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk,
            stream_callback=self.audio_callback
        )
        
        stream.start_stream()
        
        # Keep recording until interrupted
        try:
            while self.is_recording:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n🛑 Stopping recording...")
            self.is_recording = False
        
        stream.stop_stream()
        stream.close()
        self.p.terminate()
    
    def process_audio_chunk(self, audio_data):
        """Process a chunk of audio and transcribe it"""
        try:
            # Convert audio data to numpy array
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
            audio_array = audio_array.astype(np.float32) / 32768.0  # Normalize to [-1, 1]
            
            # Process with Whisper
            inputs = self.processor(audio_array, sampling_rate=self.sample_rate, return_tensors="pt")
            inputs = inputs.to(self.device)
            
            # Generate transcription
            with torch.no_grad():
                generated_ids = self.model.generate(
                    inputs["input_features"],
                    max_length=448,
                    do_sample=False,
                    temperature=0.0,
                    num_beams=1
                )
            
            # Decode transcription
            transcription = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return transcription.strip()
            
        except Exception as e:
            print(f"❌ Transcription error: {e}")
            return ""
    
    def transcribe_worker(self):
        """Worker thread for transcription"""
        audio_buffer = b""
        
        while self.is_recording or not self.audio_queue.empty():
            try:
                # Get audio data from queue
                audio_data = self.audio_queue.get(timeout=0.1)
                audio_buffer += audio_data
                
                # Process when we have enough data for a chunk
                if len(audio_buffer) >= self.chunk_size * 2:  # 2 bytes per sample
                    # Extract chunk
                    chunk_data = audio_buffer[:self.chunk_size * 2]
                    audio_buffer = audio_buffer[self.chunk_size * 2:]
                    
                    # Process chunk
                    transcription = self.process_audio_chunk(chunk_data)
                    
                    if transcription and transcription != "":
                        print(f"🎯 {transcription}")
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"❌ Worker error: {e}")
    
    def start_realtime_transcription(self):
        """Start real-time transcription"""
        print("🚀 Real-time Whisper Tiny Transcription")
        print("=" * 60)
        
        # Start transcription worker thread
        worker_thread = threading.Thread(target=self.transcribe_worker)
        worker_thread.daemon = True
        worker_thread.start()
        
        # Start recording
        self.record_audio()
        
        print("\n✅ Real-time transcription stopped")

def main():
    """Main function"""
    print("🎤 Real-time Speech-to-Text with Whisper Tiny")
    print("=" * 60)
    
    # Get chunk duration from command line or use default
    chunk_duration = 3
    if len(sys.argv) > 1:
        try:
            chunk_duration = int(sys.argv[1])
        except ValueError:
            print("Usage: python realtime_transcribe.py [chunk_duration_seconds]")
            return
    
    # Create transcriber
    transcriber = RealtimeTranscriber(chunk_duration=chunk_duration)
    
    # Start real-time transcription
    transcriber.start_realtime_transcription()

if __name__ == "__main__":
    main() 