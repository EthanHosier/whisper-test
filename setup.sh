#!/bin/bash

echo "🔧 Setting up Whisper Tiny Test Environment"
echo "=========================================="

# Create virtual environment (optional but recommended)
echo "Creating virtual environment..."
python3 -m venv whisper_env

# Activate virtual environment
echo "Activating virtual environment..."
source whisper_env/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "✅ Setup complete!"
echo ""
echo "To run the test:"
echo "1. Activate the virtual environment: source whisper_env/bin/activate"
echo "2. Run the test: python test_whisper_tiny.py"
echo ""
echo "Or run directly: python test_whisper_tiny.py" 