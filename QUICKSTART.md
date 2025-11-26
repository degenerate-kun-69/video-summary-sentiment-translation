# Quick Start Guide

## Installation (3 Steps)

### 1. Install FFmpeg
```bash
sudo apt update && sudo apt install ffmpeg -y
```

### 2. Run Setup Script
```bash
cd "/home/kokonut/Documents/Projects/nlp proj"
bash setup.sh
```

### 3. Start Application
```bash
source venv/bin/activate
python app.py
```

Then open http://localhost:5000 in your browser!

## Alternative Manual Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create directories
mkdir -p uploads outputs

# Run application
python app.py
```

## Testing the System

```bash
# Check system configuration
python test_utils.py --check

# Test with a video file
python test_utils.py --video path/to/your/video.mp4 --test all
```

## Key Features

✅ **Multi-language**: Auto-detects 98+ languages including Hindi & Hinglish
✅ **GPU Optimized**: Uses only 6-7GB VRAM (perfect for 8GB GPUs)
✅ **Lightweight**: Small model sizes for fast loading
✅ **Modern UI**: Drag-and-drop interface with real-time progress
✅ **Export Results**: Download JSON with transcript and summary

## Troubleshooting

**Issue**: FFmpeg not found
```bash
sudo apt install ffmpeg
```

**Issue**: CUDA out of memory
- Edit `config.py` and change `WHISPER_MODEL = 'base'` or `'tiny'`

**Issue**: Slow processing
- Normal on CPU, use GPU for faster processing
- Check GPU with: `python test_utils.py --check`

## Model Information

- **Whisper Small**: 461MB, 98 languages, ~2GB VRAM
- **mBART-50**: 2.4GB, 50 languages, ~4-5GB VRAM
- **Total**: ~6-7GB VRAM usage

## Support

For issues or questions, check the main README.md file.
