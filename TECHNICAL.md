# Meeting Summarizer - Technical Overview

## Architecture

```
┌─────────────────┐
│  Video Upload   │
│   (Flask UI)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Audio Extractor │  ← FFmpeg
│  (audio_extractor.py)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Transcriber    │  ← Whisper (Small)
│ (transcriber.py)│     - 98 languages
└────────┬────────┘     - GPU accelerated
         │              - ~2GB VRAM
         ▼
┌─────────────────┐
│   Summarizer    │  ← mBART-50
│ (summarizer.py) │     - 50 languages
└────────┬────────┘     - Multilingual
         │              - ~4-5GB VRAM
         ▼
┌─────────────────┐
│ Results Display │
│  & Download     │
└─────────────────┘
```

## Technology Stack

### Backend
- **Flask 3.0**: Web framework
- **PyTorch 2.1**: Deep learning framework
- **Whisper**: OpenAI's speech recognition model
- **Transformers**: HuggingFace library for mBART
- **FFmpeg-Python**: Audio extraction

### Frontend
- **HTML5**: Structure
- **CSS3**: Styling with gradients and animations
- **Vanilla JavaScript**: Interactive functionality
- **No dependencies**: Lightweight and fast

### Models

#### 1. Whisper (Small)
- **Purpose**: Speech-to-Text
- **Size**: 461 MB
- **Languages**: 98+ (including Hindi, English)
- **Special**: Excellent for Hinglish (code-mixed)
- **VRAM**: ~2 GB
- **Speed**: Real-time to 2x (GPU)

#### 2. mBART-50
- **Purpose**: Text Summarization
- **Size**: 2.4 GB
- **Languages**: 50 (including Hindi, English)
- **Context**: 1024 tokens
- **VRAM**: ~4-5 GB
- **Quality**: High-quality multilingual summaries

**Total VRAM**: ~6-7 GB (fits in 8GB)

## Key Design Decisions

### Why Whisper Small?
- Best balance between accuracy and size
- Native multi-language support including Hindi
- Robust to accents and code-mixing (Hinglish)
- Efficient GPU utilization

### Why mBART-50 over BART?
- Native multilingual support
- Better handling of non-English text
- Trained on 50 languages including Hindi
- Better context preservation for code-mixed text

### Why Not Larger Models?
- **Whisper Medium**: 1.5GB, ~4GB VRAM (too much)
- **T5/PEGASUS**: Less multilingual support
- **GPT models**: Too large, API-dependent

### Optimization Strategies

1. **Lazy Loading**: Models loaded only when needed
2. **FP16 Inference**: Half-precision on GPU for speed
3. **Chunking**: Long texts split for summarization
4. **Memory Management**: Models can be unloaded

## File Processing Flow

1. **Upload**
   - File validation (size, format)
   - Secure filename generation
   - Temporary storage

2. **Audio Extraction**
   - FFmpeg conversion to WAV
   - Mono audio at 16kHz
   - PCM encoding

3. **Transcription**
   - Whisper processes audio
   - Auto language detection
   - Timestamp generation
   - Text segmentation

4. **Summarization**
   - Text chunking (1000 tokens)
   - Per-chunk summarization
   - Summary consolidation
   - Length optimization

5. **Output**
   - JSON format with all results
   - Web display with formatting
   - Downloadable file

## API Design

### Endpoints

```
GET  /              → Web interface
POST /upload        → Upload video
POST /process       → Process video
GET  /results/<id>  → Get results
GET  /download/<id> → Download JSON
GET  /health        → System status
```

### Data Format

```json
{
  "task_id": "20241127_143022",
  "filename": "meeting.mp4",
  "steps": {
    "extraction": {
      "status": "completed",
      "audio_path": "outputs/20241127_143022_audio.wav"
    },
    "transcription": {
      "status": "completed",
      "text": "Full transcription...",
      "language": "en"
    },
    "summarization": {
      "status": "completed",
      "summary": "Meeting summary..."
    }
  },
  "success": true
}
```

## Performance Benchmarks

### GPU (NVIDIA 8GB)
- 10-minute video: ~2-3 minutes
- Audio extraction: 10-15 seconds
- Transcription: 30-60 seconds
- Summarization: 10-20 seconds

### CPU (Modern 8-core)
- 10-minute video: ~20-30 minutes
- Audio extraction: 10-15 seconds
- Transcription: 15-25 minutes
- Summarization: 30-60 seconds

## Memory Usage

### Disk Space
- Models: ~3 GB (one-time download)
- Per video: ~100-500 MB temporary
- Results: ~10-50 KB per video

### RAM Usage
- Base application: ~500 MB
- With models loaded: ~8-10 GB
- Peak during processing: ~12 GB

### VRAM Usage
- Idle: 0 MB
- Transcription: ~2 GB
- Summarization: ~5 GB
- Peak: ~6-7 GB

## Security Considerations

1. **File Validation**: Size and type checks
2. **Secure Filenames**: Werkzeug sanitization
3. **Rate Limiting**: Recommended for production
4. **Authentication**: Required for production
5. **HTTPS**: Required for production
6. **File Cleanup**: Regular cleanup recommended

## Scalability

### Current Design
- Single-threaded processing
- One video at a time
- Local storage

### Improvements for Scale
- Queue system (Celery/RQ)
- Cloud storage (S3/GCS)
- Load balancing
- Containerization (Docker)
- GPU pooling

## Testing

```bash
# System check
python test_utils.py --check

# Component tests
python test_utils.py --video test.mp4 --test all

# Language tests
python test_utils.py --video hindi.mp4 --language hi
```

## Troubleshooting Guide

### Issue: Models not downloading
**Solution**: Check internet connection, disk space (need 5GB free)

### Issue: GPU not detected
**Solution**: Install CUDA toolkit, check with `nvidia-smi`

### Issue: Out of memory
**Solution**: 
- Reduce model size (use 'base' or 'tiny')
- Close other GPU applications
- Process shorter videos

### Issue: Slow on CPU
**Solution**: Expected behavior, consider:
- Using GPU
- Smaller models
- Shorter videos

## Future Enhancements

1. **Speaker Diarization**: Identify different speakers
2. **Keyword Extraction**: Highlight important terms
3. **Action Items**: Detect and list action items
4. **Meeting Minutes**: Structured output format
5. **Real-time Processing**: Live transcription
6. **Mobile Support**: Responsive design improvements
7. **Multi-format Export**: PDF, Word, Markdown
8. **Cloud Deployment**: AWS/GCP deployment guides

## License & Credits

- **Whisper**: MIT License (OpenAI)
- **mBART**: Apache 2.0 (Facebook/Meta)
- **Transformers**: Apache 2.0 (HuggingFace)
- **Flask**: BSD License
- **FFmpeg**: LGPL/GPL

## Support

For technical issues:
1. Check README.md
2. Run system check: `python test_utils.py --check`
3. Check logs for error messages
4. Verify FFmpeg installation
5. Test GPU availability

## Version History

- **v1.0.0** (2024-11): Initial release
  - Multi-language transcription
  - Intelligent summarization
  - Web interface
  - GPU acceleration
  - Hinglish support
