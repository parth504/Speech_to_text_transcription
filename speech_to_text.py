import whisper
import os
import warnings
import subprocess
import shutil
import numpy as np
from pydub import AudioSegment # type: ignore
from scipy.io import wavfile # type: ignore
import soundfile as sf # type: ignore

# Suppress the FP16 warning
warnings.filterwarnings("ignore", message="FP16 is not supported on CPU; using FP32 instead")

def check_ffmpeg():
    # Method 1: Check using shutil
    ffmpeg_path = shutil.which('ffmpeg')
    print(f"FFmpeg path found by shutil: {ffmpeg_path}")
    
    # Method 2: Try running ffmpeg directly
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
        print("FFmpeg version output:")
        print(result.stdout[:200])  # Print first 200 chars of version info
        return True
    except FileNotFoundError:
        print("FFmpeg not found using subprocess!")
    except Exception as e:
        print(f"Error running FFmpeg: {str(e)}")
    
    # Method 3: Check PATH environment
    print("\nChecking PATH environment:")
    path_dirs = os.environ.get('PATH', '').split(os.pathsep)
    for dir in path_dirs:
        if os.path.exists(os.path.join(dir, 'ffmpeg.exe')):
            print(f"Found ffmpeg.exe in: {dir}")
            return True
    
    print("\nFFmpeg not found! Please:")
    print("1. Download FFmpeg from: https://ffmpeg.org/download.html#build-windows")
    print("2. Extract the files")
    print("3. Add the bin folder to your PATH")
    print("4. Restart your terminal/IDE")
    return False

# Check if FFmpeg is installed
if not check_ffmpeg():
    exit(1)

# Use absolute path
audio_path = r"D:\html practice\vijay.ogg"

# Debug information
print(f"\nLooking for audio file at: {audio_path}")
print(f"File exists: {os.path.exists(audio_path)}")

# Try to open the file to verify permissions
try:
    with open(audio_path, 'rb') as f:
        print("Successfully opened the audio file")
except Exception as e:
    print(f"Error opening file: {str(e)}")
    raise

try:
    # Method 1: Using pydub
    def preprocess_with_pydub(audio_path):
        print("\nPreprocessing with pydub...")
        # Load audio file
        audio = AudioSegment.from_file(audio_path)
        
        # Convert to mono if stereo
        if audio.channels > 1:
            audio = audio.set_channels(1)
            
        # Normalize audio
        audio = audio.normalize()
        
        # Export to temporary file
        base_path = os.path.splitext(audio_path)[0]
        temp_path = f"{base_path}_pydub_preprocessed.mp3"
        audio.export(temp_path, format="mp3")
        return temp_path

    # Method 2: Using scipy
    def preprocess_with_scipy(audio_path):
        print("\nPreprocessing with scipy...")
        # Read audio file
        sample_rate, audio = wavfile.read(audio_path)
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
            
        # Normalize audio
        audio = audio / np.max(np.abs(audio))
        
        # Save to temporary file
        base_path = os.path.splitext(audio_path)[0]
        temp_path = f"{base_path}_scipy_preprocessed.wav"
        wavfile.write(temp_path, sample_rate, audio)
        return temp_path

    # Method 3: Using soundfile
    def preprocess_with_soundfile(audio_path):
        print("\nPreprocessing with soundfile...")
        # Read audio file
        audio, sample_rate = sf.read(audio_path)
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
            
        # Normalize audio
        audio = audio / np.max(np.abs(audio))
        
        # Save to temporary file
        base_path = os.path.splitext(audio_path)[0]
        temp_path = f"{base_path}_soundfile_preprocessed.wav"
        sf.write(temp_path, audio, sample_rate)
        return temp_path

    # Choose which preprocessing method to use
    preprocessing_method = "pydub"  # Change this to "scipy" or "soundfile" to use different methods
    
    if preprocessing_method == "pydub":
        temp_audio_path = preprocess_with_pydub(audio_path)
    elif preprocessing_method == "scipy":
        temp_audio_path = preprocess_with_scipy(audio_path)
    else:
        temp_audio_path = preprocess_with_soundfile(audio_path)

    print("Audio preprocessing completed successfully!")
    
    # Transcribe the preprocessed audio
    print(f"\nLoading model (this might take a few minutes the first time)...")
    model = whisper.load_model("medium")
    print(f"Model loaded successfully!")
    print(f"Transcribing audio file: {temp_audio_path}")
    print("This may take a few moments depending on the audio length...")
    result = model.transcribe(temp_audio_path)
    print("\nTranscription:")
    print(result["text"])
except Exception as e:
    print(f"\nError during transcription: {str(e)}")
    print("Make sure FFmpeg is properly installed and the audio file is not corrupted")
    

