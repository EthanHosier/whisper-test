# Whisper Tiny Test Setup

This project demonstrates how to set up and test OpenAI's Whisper Tiny model using the Hugging Face Transformers library.

## Quick Start

### Option 1: Automatic Setup
```bash
chmod +x setup.sh
./setup.sh
```

### Option 2: Manual Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Run the test
python test_whisper_tiny.py
```

## What's Included

- **`test_whisper_tiny.py`**: Complete test script that:
  - Loads the Whisper Tiny model and processor
  - Creates a test audio file (or you can use your own)
  - Transcribes the audio
  - Displays the results

- **`requirements.txt`**: All necessary dependencies
- **`setup.sh`**: Automated setup script

## Features

✅ **Model Loading**: Loads Whisper Tiny model and processor  
✅ **Audio Processing**: Handles various audio formats  
✅ **Transcription**: Full speech-to-text conversion  
✅ **Device Detection**: Automatically uses GPU if available  
✅ **Error Handling**: Comprehensive error handling and cleanup  

## Usage

### Basic Usage
```python
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

# Load model
processor = AutoProcessor.from_pretrained("openai/whisper-tiny")
model = AutoModelForSpeechSeq2Seq.from_pretrained("openai/whisper-tiny")

# Use with your own audio file
audio = load_audio("your_audio.wav")
transcription = transcribe_audio(processor, model, audio)
```

### Using Your Own Audio File
Replace the `create_test_audio()` call in the main function with:
```python
audio = load_audio("path/to/your/audio.wav")
```

## Requirements

- Python 3.8+
- PyTorch
- Transformers
- Librosa
- SoundFile
- NumPy
- Accelerate

## Notes

- The model will be downloaded on first run (~39MB)
- GPU acceleration is automatically detected and used if available
- Test audio is automatically cleaned up after processing 