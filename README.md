# Meeting Summarizer

AI-powered meeting summarizer that extracts audio from video files, transcribes speech to text with multi-language support (including Hinglish), and generates intelligent summaries using state-of-the-art language models.

## ✨ Features

- **Multi-language Support**: Supports 98+ languages including Hindi, English, and Hinglish (code-mixed Hindi-English)
- **GPU Acceleration**: Optimized for NVIDIA GPUs with 8GB VRAM
- **Video Processing**: Supports MP4, AVI, MOV, MKV, and WEBM formats
- **Intelligent Transcription**: Uses OpenAI Whisper for accurate speech-to-text
- **Smart Summarization**: Uses mBART-50 multilingual model for context-aware summaries
- **Sentiment Preservation**: NEW! Analyzes and maintains emotional tone in summaries
- **User-Friendly Interface**: Modern Flask web interface with drag-and-drop upload
- **Real-time Progress**: Live updates during processing stages
- **Downloadable Results**: Export transcriptions and summaries as JSON

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- FFmpeg (for audio extraction)
- NVIDIA GPU with 8GB VRAM (optional, will use CPU if not available)
- CUDA 11.8 or higher (for GPU support)

### Installation

1. **Clone or navigate to the project directory:**
```bash
cd "/home/kokonut/Documents/Projects/nlp proj"
```

2. **Install FFmpeg (if not already installed):**
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

3. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

4. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

**Note**: First run will download models (~1-2GB for Whisper small and mBART-50). This is a one-time download.

### Running the Application

1. **Start the Flask server:**
```bash
python app.py
```

2. **Open your browser and navigate to:**
```
http://localhost:5000
```

3. **Upload a video and process:**
   - Drag and drop or click to select a video file
   - Choose language (or use auto-detect)
   - Click "Process Video"
   - Wait for transcription and summarization
   - Download or view results

## 📁 Project Structure

```
nlp proj/
├── app.py                  # Flask application
├── config.py               # Configuration settings
├── audio_extractor.py      # Audio extraction module
├── transcriber.py          # Speech-to-text module (Whisper)
├── summarizer.py           # Text summarization module (mBART)
├── sentiment_analyzer.py   # Sentiment analysis module (NEW!)
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html         # Web interface
├── uploads/               # Uploaded videos (auto-created)
└── outputs/               # Processing outputs (auto-created)
```

## 🎯 Models Used

### Transcription: OpenAI Whisper (Small)
- **Size**: ~461MB
- **Languages**: 98+ languages including Hindi and English
- **Accuracy**: High accuracy for code-mixed languages (Hinglish)
- **VRAM Usage**: ~2GB

### Summarization: mBART-50
- **Size**: ~2.4GB
- **Languages**: 50 languages including Hindi and English
- **Context Window**: 1024 tokens
- **VRAM Usage**: ~4-5GB

### Sentiment Analysis: XLM-RoBERTa (NEW!)
- **Size**: ~1.1GB
- **Languages**: 100+ languages (multilingual)
- **Purpose**: Analyze and preserve emotional tone
- **VRAM Usage**: ~1-1.5GB

**Total VRAM Usage**: ~7-8GB (fits comfortably in 8GB)

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Model selection
WHISPER_MODEL = 'small'  # Options: 'tiny', 'base', 'small', 'medium'
SUMMARIZATION_MODEL = 'facebook/mbart-large-50'

# Sentiment preservation (NEW!)
ENABLE_SENTIMENT_PRESERVATION = True
SENTIMENT_MODEL = 'cardiffnlp/twitter-xlm-roberta-base-sentiment'

# File upload limits
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

# Summary length
MAX_SUMMARY_LENGTH = 500
MIN_SUMMARY_LENGTH = 100
```

## 🌍 Supported Languages

The system automatically detects the language but you can manually specify:

- **English** (en)
- **Hindi** (hi)
- **Spanish** (es)
- **French** (fr)
- **German** (de)
- **Chinese** (zh)
- **Japanese** (ja)
- **Korean** (ko)
- **Arabic** (ar)
- **Russian** (ru)
- And 88+ more languages!

**Hinglish Support**: The models handle code-mixed Hindi-English naturally through auto-detection.

**Example:** "Meeting में हमने discuss किया कि next quarter के goals क्या होंगे" - This will be transcribed and summarized correctly!

## 😊 Sentiment Preservation (NEW!)

The system now analyzes the emotional tone of meetings and preserves it in summaries:

- **Automatic Detection**: Identifies positive, neutral, or negative sentiment
- **Multilingual Support**: Works with all supported languages including Hinglish
- **Preservation Verification**: Confirms sentiment maintained in summary
- **Visual Display**: Beautiful charts and badges showing sentiment analysis

See [SENTIMENT_FEATURE.md](SENTIMENT_FEATURE.md) for detailed documentation.

### Quick Example
```
Original: "Great meeting! Team exceeded all targets."
Sentiment: Positive (92% confidence)
Summary: "Successful meeting with team exceeding all targets."
Preserved: ✓ Yes
```

## 🔧 API Endpoints

- `GET /` - Main web interface
- `POST /upload` - Upload video file
- `POST /process/<task_id>/<filename>` - Process uploaded video
- `GET /results/<task_id>` - Get processing results
- `GET /download/<task_id>` - Download results as JSON
- `GET /health` - Health check and system info

## 💡 Usage Tips

1. **For best results with Hinglish**: Use auto-detect language mode
2. **Large files**: Processing time scales with video length (roughly 1:1 for GPU, 3:1 for CPU)
3. **Memory management**: Models are loaded lazily and can be unloaded if needed
4. **Batch processing**: Process one video at a time to avoid memory issues

## 🐛 Troubleshooting

### FFmpeg not found
```bash
# Install FFmpeg
sudo apt install ffmpeg  # Ubuntu/Debian
brew install ffmpeg      # macOS
```

### CUDA out of memory
- Reduce `WHISPER_MODEL` to 'base' or 'tiny' in `config.py`
- Close other GPU-intensive applications
- Process shorter video segments

### Slow processing on CPU
- Expected behavior without GPU
- Consider using smaller models (tiny/base)
- Split long videos into shorter segments

## 📊 Performance

With NVIDIA GPU (8GB VRAM):
- **Audio Extraction**: ~10-30 seconds
- **Transcription**: Real-time to 2x speed
- **Summarization**: ~5-15 seconds

Without GPU (CPU only):
- **Audio Extraction**: ~10-30 seconds
- **Transcription**: 3-5x video length
- **Summarization**: ~30-60 seconds

## 🔒 Security Notes

- Files are stored temporarily and should be cleaned regularly
- Set a strong `SECRET_KEY` in production
- Implement authentication for production deployments
- Validate and sanitize all user inputs

## 📝 License

This project is open-source and available for educational and commercial use.

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests

## 👨‍💻 Author

Created for efficient meeting transcription and summarization with multi-language support.

## 🙏 Acknowledgments

- OpenAI Whisper for transcription
- Facebook/Meta for mBART model
- FFmpeg for audio processing
- Flask framework
