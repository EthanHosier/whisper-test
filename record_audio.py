import pyaudio
import wave
import os
import sys
from datetime import datetime

def record_audio(filename="recorded_audio.wav", duration=5, sample_rate=16000):
    """
    Record audio from microphone and save to WAV file
    
    Args:
        filename (str): Output filename
        duration (int): Recording duration in seconds
        sample_rate (int): Sample rate in Hz (16000 for Whisper)
    """
    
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

def record_with_custom_duration():
    """Interactive recording with custom duration"""
    print("🎤 Audio Recorder for Whisper Tiny")
    print("=" * 40)
    
    # Get duration from user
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
    
    # Generate filename with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"recording_{timestamp}.wav"
    
    # Record audio
    recorded_file = record_audio(filename, duration)
    
    print(f"\n🎯 Ready for transcription!")
    print(f"Use this file with Whisper Tiny: {recorded_file}")
    
    return recorded_file

def quick_record():
    """Quick 5-second recording"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"quick_recording_{timestamp}.wav"
    
    print("🎤 Quick Recording (5 seconds)")
    print("Speak now!")
    
    recorded_file = record_audio(filename, 5)
    
    print(f"\n🎯 Ready for transcription!")
    print(f"Use this file with Whisper Tiny: {recorded_file}")
    
    return recorded_file

if __name__ == "__main__":
    print("🎤 Audio Recorder for Whisper Tiny")
    print("=" * 40)
    
    if len(sys.argv) > 1:
        # Command line usage
        if sys.argv[1] == "quick":
            quick_record()
        else:
            try:
                duration = int(sys.argv[1])
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"recording_{timestamp}.wav"
                record_audio(filename, duration)
            except ValueError:
                print("Usage: python record_audio.py [duration_in_seconds]")
                print("       python record_audio.py quick")
    else:
        # Interactive mode
        print("Choose recording mode:")
        print("1. Quick recording (5 seconds)")
        print("2. Custom duration")
        
        choice = input("Enter choice (1 or 2): ").strip()
        
        if choice == "1":
            quick_record()
        elif choice == "2":
            record_with_custom_duration()
        else:
            print("Invalid choice. Running quick recording...")
            quick_record() 