# Meeting Summarizer - Complete Project Structure

```
nlp proj/
│
├── 📄 Core Application Files
│   ├── app.py                      # Flask web application (main entry point)
│   ├── config.py                   # Configuration settings
│   ├── audio_extractor.py          # Video → Audio extraction (FFmpeg)
│   ├── transcriber.py              # Audio → Text (Whisper)
│   └── summarizer.py               # Text → Summary (mBART-50)
│
├── 🌐 Frontend
│   └── templates/
│       └── index.html              # Web UI (drag-drop upload, progress, results)
│
├── 📦 Dependencies
│   └── requirements.txt            # Python packages
│
├── 🛠️ Setup & Testing
│   ├── setup.sh                    # Automated setup script
│   ├── check_requirements.py       # Pre-installation system check
│   └── test_utils.py               # Component testing utilities
│
├── 📚 Documentation
│   ├── README.md                   # Complete documentation
│   ├── QUICKSTART.md               # Quick start guide
│   └── TECHNICAL.md                # Technical architecture details
│
├── 🗂️ Configuration
│   └── .gitignore                  # Git ignore rules
│
└── 📁 Runtime Directories (auto-created)
    ├── uploads/                    # Temporary video storage
    ├── outputs/                    # Processed results (audio, JSON)
    └── venv/                       # Python virtual environment

```

## File Descriptions

### Core Files

**app.py** (Main Application)
- Flask web server
- Route handlers for upload, processing, results
- Lazy model loading for memory efficiency
- Error handling and logging

**config.py** (Configuration)
- Model selection (Whisper: small, mBART: large-50)
- Device settings (CUDA/CPU auto-detection)
- File size limits and allowed formats
- Processing parameters

**audio_extractor.py** (Audio Processing)
- Extracts audio from video files
- Converts to WAV format (16kHz mono)
- Uses FFmpeg for conversion
- Audio metadata extraction

**transcriber.py** (Speech-to-Text)
- Whisper model integration
- Multi-language support (98 languages)
- GPU acceleration with FP16
- Timestamp generation
- Language auto-detection

**summarizer.py** (Text Summarization)
- mBART-50 model integration
- Multilingual summarization
- Text chunking for long transcripts
- Configurable summary length
- GPU optimization

### Frontend

**templates/index.html**
- Modern, responsive UI
- Drag-and-drop file upload
- Real-time progress tracking
- Results display with formatting
- Export functionality
- Mobile-friendly design

### Setup & Testing

**setup.sh**
- Automated installation script
- Virtual environment creation
- Dependency installation
- Directory setup
- GPU detection

**check_requirements.py**
- Pre-installation system check
- Python version verification
- FFmpeg detection
- Disk space check
- GPU availability
- Internet connectivity

**test_utils.py**
- Component testing suite
- Full pipeline testing
- Individual module tests
- System configuration check
- Debug utilities

### Documentation

**README.md**
- Complete project documentation
- Installation instructions
- Usage guide
- Troubleshooting
- API documentation

**QUICKSTART.md**
- Fast setup guide
- Essential commands
- Common issues
- Quick reference

**TECHNICAL.md**
- Architecture overview
- Technology stack details
- Design decisions
- Performance benchmarks
- Scalability considerations

## Component Sizes

| Component | Size | Description |
|-----------|------|-------------|
| app.py | ~6 KB | Main Flask application |
| config.py | ~1 KB | Configuration settings |
| audio_extractor.py | ~3 KB | Audio extraction logic |
| transcriber.py | ~4 KB | Transcription logic |
| summarizer.py | ~5 KB | Summarization logic |
| index.html | ~10 KB | Frontend UI |
| test_utils.py | ~5 KB | Testing utilities |
| **Total Code** | **~34 KB** | Lightweight codebase |
| | | |
| Whisper (small) | 461 MB | Speech recognition model |
| mBART-50 | 2.4 GB | Summarization model |
| **Total Models** | **~3 GB** | One-time download |

## Workflow Diagram

```
User Browser
     │
     │ 1. Upload Video (MP4/AVI/MOV/MKV/WEBM)
     ▼
┌─────────────────┐
│  Flask Server   │
│    (app.py)     │
└────────┬────────┘
         │
         │ 2. Save to uploads/
         │
         ▼
┌─────────────────┐
│ Audio Extractor │ ← FFmpeg
│ (audio_extract) │    Converts video → WAV
└────────┬────────┘
         │
         │ 3. Audio file (16kHz, mono)
         │
         ▼
┌─────────────────┐
│  Transcriber    │ ← Whisper Small (461MB)
│ (transcriber.py)│    - Detects language
└────────┬────────┘    - Generates text
         │              - GPU accelerated
         │
         │ 4. Transcribed text + language
         │
         ▼
┌─────────────────┐
│   Summarizer    │ ← mBART-50 (2.4GB)
│ (summarizer.py) │    - Chunks long text
└────────┬────────┘    - Generates summary
         │              - Multi-language
         │
         │ 5. Summary + Metadata
         │
         ▼
┌─────────────────┐
│  Save Results   │
│  outputs/*.json │
└────────┬────────┘
         │
         │ 6. Display Results
         ▼
┌─────────────────┐
│   Web Browser   │
│  - Full Text    │
│  - Summary      │
│  - Download     │
└─────────────────┘
```

## Memory Management

```
Application Start
    ↓
RAM: 500 MB (Flask server)
VRAM: 0 MB
    ↓
Video Upload
    ↓
Disk: +200 MB (temporary video)
    ↓
Audio Extraction (FFmpeg)
    ↓
RAM: +500 MB
Disk: +50 MB (audio file)
    ↓
Load Transcriber (Lazy)
    ↓
RAM: +2 GB
VRAM: +2 GB (Whisper model)
    ↓
Transcription Processing
    ↓
VRAM: ~2-3 GB peak
    ↓
Unload Transcriber (Optional)
Load Summarizer (Lazy)
    ↓
RAM: +4 GB
VRAM: +5 GB (mBART model)
    ↓
Summarization Processing
    ↓
VRAM: ~5-6 GB peak
    ↓
Save Results
    ↓
Disk: +10 KB (JSON results)
    ↓
Cleanup (Optional)
    ↓
Delete temporary files
Free memory
```

## Quick Command Reference

```bash
# Check system requirements
python check_requirements.py

# One-command setup
bash setup.sh

# Manual setup
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Start application
python app.py

# Test components
python test_utils.py --check
python test_utils.py --video test.mp4 --test all

# Access application
http://localhost:5000
```

## Port & Endpoint Reference

```
Server: http://localhost:5000

Endpoints:
  GET  /                     → Main UI
  POST /upload               → Upload video
  POST /process/<id>/<file>  → Process video
  GET  /results/<id>         → Get results (JSON)
  GET  /download/<id>        → Download results
  GET  /health               → Health check
```

## Supported Formats

**Input Video Formats:**
- MP4 (MPEG-4)
- AVI (Audio Video Interleave)
- MOV (QuickTime)
- MKV (Matroska)
- WEBM (WebM)

**Output Formats:**
- Audio: WAV (16kHz, mono, PCM)
- Results: JSON with UTF-8 encoding

**Supported Languages (Top 20):**
1. English (en)
2. Hindi (hi) ✨
3. Spanish (es)
4. French (fr)
5. German (de)
6. Chinese (zh)
7. Japanese (ja)
8. Korean (ko)
9. Arabic (ar)
10. Russian (ru)
11. Portuguese (pt)
12. Italian (it)
13. Dutch (nl)
14. Polish (pl)
15. Turkish (tr)
16. Vietnamese (vi)
17. Indonesian (id)
18. Thai (th)
19. Tamil (ta)
20. Bengali (bn)

**+ 78 more languages!**

**Special Feature:** Hinglish (Hindi-English code-mixing) auto-detected and processed naturally!
