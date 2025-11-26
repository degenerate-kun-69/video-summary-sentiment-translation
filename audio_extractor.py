import ffmpeg
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioExtractor:
    """Extracts audio from video files using FFmpeg"""
    
    def __init__(self, sample_rate=16000, audio_format='wav'):
        """
        Initialize AudioExtractor
        
        Args:
            sample_rate (int): Target sample rate for audio
            audio_format (str): Output audio format (wav, mp3, etc.)
        """
        self.sample_rate = sample_rate
        self.audio_format = audio_format
    
    def extract_audio(self, video_path, output_path=None):
        """
        Extract audio from video file
        
        Args:
            video_path (str): Path to input video file
            output_path (str): Path for output audio file (optional)
            
        Returns:
            str: Path to extracted audio file
        """
        try:
            if output_path is None:
                base_name = os.path.splitext(video_path)[0]
                output_path = f"{base_name}.{self.audio_format}"
            
            logger.info(f"Extracting audio from {video_path}")
            
            # Use FFmpeg to extract audio
            stream = ffmpeg.input(video_path)
            stream = ffmpeg.output(
                stream,
                output_path,
                acodec='pcm_s16le',
                ac=1,  # mono
                ar=str(self.sample_rate)
            )
            
            # Overwrite output file if it exists
            stream = ffmpeg.overwrite_output(stream)
            
            # Run FFmpeg
            ffmpeg.run(stream, capture_stdout=True, capture_stderr=True)
            
            logger.info(f"Audio extracted successfully to {output_path}")
            return output_path
            
        except ffmpeg.Error as e:
            error_message = e.stderr.decode() if e.stderr else str(e)
            logger.error(f"FFmpeg error: {error_message}")
            raise Exception(f"Failed to extract audio: {error_message}")
        except Exception as e:
            logger.error(f"Error extracting audio: {str(e)}")
            raise
    
    def get_audio_info(self, audio_path):
        """
        Get information about audio file
        
        Args:
            audio_path (str): Path to audio file
            
        Returns:
            dict: Audio information
        """
        try:
            probe = ffmpeg.probe(audio_path)
            audio_info = next(s for s in probe['streams'] if s['codec_type'] == 'audio')
            return {
                'duration': float(probe['format']['duration']),
                'sample_rate': int(audio_info['sample_rate']),
                'channels': int(audio_info['channels']),
                'codec': audio_info['codec_name']
            }
        except Exception as e:
            logger.error(f"Error getting audio info: {str(e)}")
            return None
