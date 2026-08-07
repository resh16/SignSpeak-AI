import spaces
import gradio as gr
import os
import tempfile
import huggingface_hub
import shutil
import logging
import traceback
from features import SHuBERTProcessor


# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def ensure_ffmpeg_on_path():
    """
    Gradio video/webcam handling needs both `ffmpeg` and `ffprobe` on PATH.
    Prefer static-ffmpeg (ships both). Fall back to imageio-ffmpeg for ffmpeg only,
    and patch Gradio so a missing ffprobe does not crash app startup.
    """
    bin_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    os.makedirs(bin_dir, exist_ok=True)

    # 1) Prefer static-ffmpeg: provides ffmpeg + ffprobe
    try:
        import static_ffmpeg

        # Prefer static-ffmpeg on PATH even if an incomplete ffmpeg shim already exists
        static_ffmpeg.add_paths(weak=False)
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            logger.info(
                "Configured static-ffmpeg: ffmpeg=%s ffprobe=%s",
                shutil.which("ffmpeg"),
                shutil.which("ffprobe"),
            )
            _patch_gradio_video_playable_check()
            return True
    except Exception as e:
        logger.warning(f"static-ffmpeg setup failed: {e}")

    # 2) Fall back to imageio-ffmpeg for ffmpeg.exe only
    if not shutil.which("ffmpeg"):
        try:
            import imageio_ffmpeg

            bundled = imageio_ffmpeg.get_ffmpeg_exe()
            if bundled and os.path.exists(bundled):
                shim = os.path.join(
                    bin_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
                )
                if not os.path.exists(shim):
                    try:
                        os.link(bundled, shim)
                    except OSError:
                        shutil.copy2(bundled, shim)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                logger.info(f"Configured imageio-ffmpeg shim: {shutil.which('ffmpeg')}")
        except Exception as e:
            logger.warning(f"imageio-ffmpeg setup failed: {e}")

    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    if not ffmpeg_ok:
        logger.error(
            "ffmpeg not found. Install with: pip install static-ffmpeg "
            "(or install system FFmpeg)."
        )
    if not ffprobe_ok:
        logger.warning(
            "ffprobe not found. Patching Gradio video playable check so the app can start."
        )

    _patch_gradio_video_playable_check()
    return ffmpeg_ok


def _patch_gradio_video_playable_check():
    """
    Gradio's video_is_playable() raises if ffprobe is missing.
    Catch that case and assume the video is playable (Gradio already does this
    for other probe failures).
    """
    try:
        from gradio import processing_utils
        from ffmpy import FFExecutableNotFoundError, FFRuntimeError

        if getattr(processing_utils.video_is_playable, "_signspeak_patched", False):
            return

        original = processing_utils.video_is_playable

        def safe_video_is_playable(video_filepath: str) -> bool:
            try:
                return original(video_filepath)
            except (FFExecutableNotFoundError, FileNotFoundError, OSError) as e:
                logger.warning(
                    "video_is_playable probe failed (%s); assuming playable for %s",
                    e,
                    video_filepath,
                )
                return True

        safe_video_is_playable._signspeak_patched = True  # type: ignore[attr-defined]
        processing_utils.video_is_playable = safe_video_is_playable
        logger.info("Patched Gradio video_is_playable to tolerate missing ffprobe")
    except Exception as e:
        logger.warning(f"Could not patch Gradio video_is_playable: {e}")


# Must run before Gradio processes webcam/video conversions
ensure_ffmpeg_on_path()


# Set writable cache directories
def setup_cache_directories():
    """Set up cache directories with proper error handling"""
    try:
        # Hugging Face Spaces uses /tmp; on Windows use the system temp folder.
        base_tmp = '/tmp' if os.name != 'nt' else tempfile.gettempdir()
        matplotlib_dir = os.path.join(base_tmp, 'matplotlib')
        huggingface_dir = os.path.join(base_tmp, 'huggingface')
        fontconfig_dir = os.path.join(base_tmp, 'fontconfig')
        torch_dir = os.path.join(base_tmp, 'torch')
        xdg_cache_dir = os.path.join(base_tmp, 'cache')
        torch_hub_dir = os.path.join(torch_dir, 'hub')

        cache_dirs = {
            'MPLCONFIGDIR': matplotlib_dir,
            'TRANSFORMERS_CACHE': huggingface_dir,
            'HF_HOME': huggingface_dir,
            'FONTCONFIG_PATH': fontconfig_dir,
            'TORCH_HOME': torch_dir,  # PyTorch cache directory
        }
        
        for env_var, path in cache_dirs.items():
            os.environ[env_var] = path
            os.makedirs(path, exist_ok=True)
            logger.info(f"Cache directory created: {env_var} = {path}")
        
        # Also set XDG_CACHE_HOME to override default .cache location
        os.environ['XDG_CACHE_HOME'] = xdg_cache_dir
        os.makedirs(xdg_cache_dir, exist_ok=True)
        logger.info(f"Cache directory created: XDG_CACHE_HOME = {xdg_cache_dir}")
        
        # Clear any existing PyTorch Hub cache to avoid corruption issues
        if os.path.exists(torch_hub_dir):
            shutil.rmtree(torch_hub_dir)
            logger.info("Cleared existing PyTorch Hub cache")
        os.makedirs(torch_hub_dir, exist_ok=True)
        logger.info(f"Created clean PyTorch Hub cache directory: {torch_hub_dir}")
        
        # Copy updated DINOv2 files to torch cache after clearing
        # This ensures they're available when PyTorch Hub downloads the repo
        try:
            src_dir = os.path.dirname(os.path.abspath(__file__))
            target_dir = os.path.join(torch_hub_dir, 'facebookresearch_dinov2_main', 'dinov2', 'layers')
            
            for filename in ['attention.py', 'block.py']:
                src_path = os.path.join(src_dir, filename)
                if os.path.exists(src_path):
                    # We'll copy these after the initial hub download
                    logger.info(f"Found {filename} in project directory - will copy after hub download")
                else:
                    logger.warning(f"Could not find {filename} in project directory")
        except Exception as e:
            logger.warning(f"Error preparing DINOv2 files: {e}")
        
        return True
    except Exception as e:
        logger.error(f"Error creating cache directories: {str(e)}")
        return False

# Configuration for Hugging Face Spaces
MODEL_REPO = "ShesterG/SHuBERT"


def get_hf_token():
    """Read HF token at call time (not only at import time)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def validate_environment():
    """Validate required environment variables and setup"""
    token = get_hf_token()
    if token:
        logger.info("HF_TOKEN detected — will use authenticated Hugging Face downloads.")
    else:
        # ShesterG/SHuBERT is a public repo; token is optional but recommended.
        logger.warning(
            "HF_TOKEN is not set. Continuing with anonymous download from the public "
            "repo ShesterG/SHuBERT. If download fails, set a token:\n"
            "  PowerShell:  $env:HF_TOKEN = 'hf_...'"
        )
    
    # Check available disk space (use project drive on Windows)
    disk_root = os.path.splitdrive(os.path.abspath(__file__))[0] + '\\' if os.name == 'nt' else '/'
    free_space = shutil.disk_usage(disk_root).free / (1024*1024*1024)  # GB
    logger.info(f"Available disk space: {free_space:.2f} GB")
    
    if free_space < 2:  # Less than 2GB
        logger.warning("Low disk space available. This may cause issues.")
    
    return True

def download_models():
    """Download all required models from Hugging Face Hub with enhanced error handling"""
    logger.info("Starting model download process...")
    
    try:
        # Validate environment first
        validate_environment()
        token = get_hf_token()

        logger.info(f"Downloading models from repo: {MODEL_REPO}")

        # Download models needed for inference. Skip training-only checkpoint
        # extras (optimizer/rng/scheduler) to save time and disk (~several GB).
        models_path = huggingface_hub.snapshot_download(
            repo_id=MODEL_REPO,
            allow_patterns=["models/**", "models/*"],
            ignore_patterns=[
                "models/checkpoint-11625/optimizer.pt",
                "models/checkpoint-11625/rng_state_*.pth",
                "models/checkpoint-11625/scheduler.pt",
                "models/checkpoint-11625/trainer_state.json",
                "models/checkpoint-11625/training_args.bin",
            ],
            token=token,
            cache_dir=os.environ['TRANSFORMERS_CACHE']
        )
        

        # Build config dict with expected file paths
        config = {
            'yolov8_model_path': os.path.join(models_path, "models/yolov8n.pt"),
            'dino_face_model_path': os.path.join(models_path, "models/dinov2face.pth"),
            'dino_hands_model_path': os.path.join(models_path, "models/dinov2hand.pth"),
            'mediapipe_face_model_path': os.path.join(models_path, "models/face_landmarker_v2_with_blendshapes.task"),
            'mediapipe_hands_model_path': os.path.join(models_path, "models/hand_landmarker.task"),
            'shubert_model_path': os.path.join(models_path, "models/checkpoint_836_400000.pt"),
            'slt_model_config': os.path.join(models_path, "models/byt5_base/config.json"),
            'slt_model_checkpoint': os.path.join(models_path, "models/checkpoint-11625"),
            'slt_tokenizer_checkpoint': os.path.join(models_path, "models/byt5_base"),
            'temp_dir': 'temp'
        }

        # Verify all required files and folders exist
        logger.info("Verifying downloaded files...")
        missing_files = []

        for key, path in config.items():
            if key == 'temp_dir':  # Skip temp_dir check
                continue
            
            if not os.path.exists(path):
                missing_files.append(f"{key}: {path}")
                logger.error(f"Missing: {path}")
            else:
                logger.info(f"✓ Found: {path}")

        if missing_files:
            logger.error(f"Missing {len(missing_files)} required files/folders:")
            for missing in missing_files:
                logger.error(f"  - {missing}")
            raise FileNotFoundError(f"Required files not found: {missing_files}")

        logger.info("All models downloaded and verified successfully!")
        logger.info(f"Models root path: {models_path}")

        return config
        
    except Exception as e:
        logger.error(f"Error downloading models: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Additional debugging info
        try:
            cache_contents = os.listdir(os.environ['TRANSFORMERS_CACHE'])
            logger.info(f"Cache directory contents: {cache_contents}")
        except:
            logger.error("Cannot access cache directory")
            
        return None



def download_example_videos():
    """Download example videos from Hugging Face Hub with enhanced error handling"""

    # Download the entire example_videos folder
    example_video_path = huggingface_hub.snapshot_download(
        repo_id=MODEL_REPO,
        allow_patterns=["example_video/**", "example_video/*"],
        token=get_hf_token(),
        cache_dir=os.environ['TRANSFORMERS_CACHE']
    )

    example_video_path_list = [
        os.path.join(example_video_path, "rDUefZVPfmU_crop_1.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_2.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_3.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_4.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_5.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_6.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_7.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_8.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_9.mp4"),
        os.path.join(example_video_path, "rDUefZVPfmU_crop_10.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_1.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_2.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_3.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_4.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_5.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_6.mp4"),
        os.path.join(example_video_path, "L5hUxT5YbnY_crop_7.mp4"),
    ]

    return example_video_path_list
        


def initialize_processor(config):
    """Initialize SHuBERT processor with error handling"""
    try:
        logger.info("Initializing SHuBERT processor...")
        processor = SHuBERTProcessor(config)
        logger.info("SHuBERT processor initialized successfully!")
        return processor
    except Exception as e:
        logger.error(f"Error initializing SHuBERT processor: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return None

# Initialize the application
def initialize_app():
    """Initialize the entire application with comprehensive error handling"""
    try:
        # Setup cache directories
        if not setup_cache_directories():
            raise RuntimeError("Failed to setup cache directories")
        
        # Download models
        config = download_models()
        if config is None:
            raise RuntimeError("Failed to download models")
        
        # Initialize processor
        processor = initialize_processor(config)
        if processor is None:
            raise RuntimeError("Failed to initialize SHuBERT processor")
        
        logger.info("Application initialized successfully!")
        return config, processor
        
    except Exception as e:
        error_msg = f"Application initialization failed: {str(e)}"
        logger.error(error_msg)
        logger.error(f"Full traceback: {traceback.format_exc()}")
        raise RuntimeError(error_msg)

# Global variables for application state
config = None
processor = None
initialization_error = None


try:
    config, processor = initialize_app()
except Exception as e:
    initialization_error = str(e)
    logger.error(f"Startup failed: {initialization_error}")

def copy_dinov2_files_if_needed():
    """Copy updated DINOv2 files after PyTorch Hub download if needed"""
    try:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        torch_home = os.environ.get('TORCH_HOME', os.path.join(tempfile.gettempdir(), 'torch'))
        hub_main_dir = os.path.join(torch_home, 'hub', 'facebookresearch_dinov2_main')
        target_dir = os.path.join(hub_main_dir, 'dinov2', 'layers')
        
        # Check if PyTorch Hub has downloaded the repository
        
        if os.path.exists(hub_main_dir):
            # Ensure the target directory exists
            os.makedirs(target_dir, exist_ok=True)
            
            files_copied = 0
            for filename in ['attention.py', 'block.py']:
                src_path = os.path.join(src_dir, filename)
                target_path = os.path.join(target_dir, filename)
                
                if os.path.exists(src_path):
                    # Always overwrite with our robust versions
                    shutil.copy2(src_path, target_path)
                    # Make sure it's readable
                    os.chmod(target_path, 0o644)
                    logger.info(f"Replaced {filename} with robust version (numpy/Python 3.8 compatible)")
                    files_copied += 1
                else:
                    logger.error(f"Source file not found: {src_path}")
            
            if files_copied > 0:
                # Clear Python's import cache to ensure new files are used
                import importlib
                import sys
                
                # Remove any cached imports of dinov2 modules
                modules_to_remove = [key for key in sys.modules.keys() if 'dinov2' in key]
                for module in modules_to_remove:
                    del sys.modules[module]
                    logger.info(f"Cleared cached import: {module}")
                
                logger.info(f"Successfully replaced {files_copied} DINOv2 files with robust versions")
                return True
        else:
            logger.info("PyTorch Hub repository not yet downloaded")
            return False
            
    except Exception as e:
        logger.error(f"Error copying DINOv2 files: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False
    
def normalize_video_for_inference(video_path, temp_dir, target_fps=12.5, max_seconds=10):
    """
    Re-encode webcam/Gradio videos into a decord-friendly H.264 MP4.

    Browser webcam recordings are often WebM with missing duration/FPS metadata
    ('N/A'), which breaks Gradio length checks and decord.VideoReader.
    Long clips are trimmed to keep inference time reasonable.
    """
    import subprocess
    import time

    ensure_ffmpeg_on_path()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        logger.warning("ffmpeg unavailable; skipping video normalization")
        return video_path

    os.makedirs(temp_dir, exist_ok=True)
    out_path = os.path.join(
        temp_dir, f"normalized_{int(time.time() * 1000)}.mp4"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        video_path,
        "-t",
        str(max_seconds),
        "-vf",
        f"fps={target_fps}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-movflags",
        "+faststart",
        out_path,
    ]
    logger.info(
        f"Normalizing video for inference (max {max_seconds}s @ {target_fps} fps): "
        f"{video_path} -> {out_path}"
    )
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        logger.error(f"ffmpeg normalize failed: {result.stderr[-1000:] if result.stderr else ''}")
        raise RuntimeError(
            "Could not convert webcam recording for translation. "
            "Try recording again or use Upload with an MP4 file."
        )
    logger.info(f"Normalized video ready ({os.path.getsize(out_path)} bytes)")
    return out_path


def needs_video_normalization(video_path):
    """Return True when the file is likely a broken webcam/WebM recording."""
    ext = os.path.splitext(str(video_path))[1].lower()
    if ext in {".webm", ".mkv", ".avi"}:
        return True
    try:
        import decord

        vr = decord.VideoReader(video_path)
        if len(vr) <= 0:
            return True
        try:
            float(vr.get_avg_fps())
        except Exception:
            return True
        return False
    except Exception as e:
        logger.warning(f"decord could not open {video_path}: {e}")
        return True


@spaces.GPU
def process_video(video_file):
    """Process uploaded video file with enhanced error handling"""
    # Check if initialization was successful
    if initialization_error:
        return f"Application initialization failed: {initialization_error}\n\nPlease check the logs for more details."
    
    if processor is None:
        return "Error: Model not initialized properly. Please check the logs."
    
    if video_file is None:
        return "Please upload a video or record one with the webcam (under 20 seconds)."
    
    logger.info(f"=== Starting video processing ===")
    logger.info(f"Video file input: {video_file}")
    logger.info(f"Video file type: {type(video_file)}")
    
    try:
        # Create temp directory with proper permissions
        temp_dir = config['temp_dir']
        os.makedirs(temp_dir, exist_ok=True, mode=0o777)
        logger.info(f"Temp directory: {temp_dir}")
        
        # Generate unique filename to avoid conflicts
        import time
        timestamp = str(int(time.time() * 1000))
        file_extension = '.mp4'  # Default extension
        
        # Try to get original extension if available
        try:
            if hasattr(video_file, 'name') and video_file.name:
                file_extension = os.path.splitext(video_file.name)[1] or '.mp4'
            elif isinstance(video_file, str):
                file_extension = os.path.splitext(video_file)[1] or '.mp4'
        except:
            pass
            
        temp_video_path = os.path.join(temp_dir, f"video_{timestamp}{file_extension}")
        logger.info(f"Target temp video path: {temp_video_path}")
        
        # Handle Gradio file upload - video_file is typically a string path to temp file
        logger.info(f"Processing video file: {video_file} (type: {type(video_file)})")
        
        if isinstance(video_file, str):
            # Gradio provides a file path string
            source_path = video_file
            
            # Handle both absolute and relative paths
            if not os.path.isabs(source_path):
                # Try current working directory first
                abs_source_path = os.path.abspath(source_path)
                logger.info(f"Converting relative path {source_path} to absolute: {abs_source_path}")
                if os.path.exists(abs_source_path):
                    source_path = abs_source_path
                else:
                    # Try looking in common Gradio temp directories
                    tmp_root = tempfile.gettempdir()
                    possible_paths = [
                        source_path,
                        os.path.join(tmp_root, os.path.basename(source_path)),
                        os.path.join(tmp_root, 'gradio', os.path.basename(source_path)),
                        abs_source_path
                    ]
                    
                    found_path = None
                    for path in possible_paths:
                        logger.info(f"Checking path: {path}")
                        if os.path.exists(path):
                            found_path = path
                            logger.info(f"Found file at: {path}")
                            break
                    
                    if found_path:
                        source_path = found_path
                    else:
                        logger.error(f"Could not find source file in any expected location")
                        logger.error(f"Tried paths: {possible_paths}")
                        raise FileNotFoundError(f"Source video file not found in any expected location: {video_file}")
            
            logger.info(f"Final source file path: {source_path}")
            logger.info(f"Source file exists: {os.path.exists(source_path)}")
            
            if os.path.exists(source_path):
                try:
                    # Check source file permissions and size
                    stat_info = os.stat(source_path)
                    logger.info(f"Source file size: {stat_info.st_size} bytes, mode: {oct(stat_info.st_mode)}")
                    
                    # Try to read the file content
                    with open(source_path, 'rb') as src:
                        content = src.read()
                        logger.info(f"Successfully read {len(content)} bytes from source")
                    
                    # Write to destination (with a different name to avoid conflicts)
                    final_temp_path = os.path.join(temp_dir, f"processed_{timestamp}{file_extension}")
                    with open(final_temp_path, 'wb') as dst:
                        dst.write(content)
                        logger.info(f"Successfully wrote to destination: {final_temp_path}")
                    
                    # Update temp_video_path to the final location
                    temp_video_path = final_temp_path
                        
                except PermissionError as e:
                    logger.error(f"Permission error reading source file: {e}")
                    # Try alternative approach - use a completely different temp location
                    try:
                        import tempfile
                        # Create a new temporary file in system temp directory
                        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp:
                            alternative_temp_path = tmp.name
                        
                        logger.info(f"Trying alternative temp path: {alternative_temp_path}")
                        
                        # Cross-platform copy (avoid Unix-only `cp`, which fails on Windows)
                        shutil.copy2(source_path, alternative_temp_path)
                        logger.info("Successfully copied using shutil.copy2")
                        temp_video_path = alternative_temp_path
                    except Exception as e2:
                        logger.error(f"Alternative copy method also failed: {e2}")
                        raise PermissionError(f"Cannot read video file due to permission restrictions: {e}")
            else:
                raise FileNotFoundError(f"Source video file not found: {source_path}")
                
        elif hasattr(video_file, 'read'):
            # If it's a file-like object with read method
            try:
                content = video_file.read()
                with open(temp_video_path, 'wb') as f:
                    f.write(content)
                logger.info(f"Saved video from file object: {temp_video_path} ({len(content)} bytes)")
            except Exception as e:
                logger.error(f"Error reading from file object: {e}")
                raise ValueError(f"Cannot read from file object: {e}")
        else:
            # Handle other cases - try to extract file path or content
            logger.info(f"Attempting to handle unknown file type: {type(video_file)}")
            try:
                # Check if it has a name attribute (common for file objects)
                if hasattr(video_file, 'name'):
                    source_path = video_file.name
                    logger.info(f"Found name attribute: {source_path}")
                    
                    if os.path.exists(source_path):
                        with open(source_path, 'rb') as src:
                            content = src.read()
                        with open(temp_video_path, 'wb') as dst:
                            dst.write(content)
                        logger.info(f"Successfully copied from name attribute")
                    else:
                        raise FileNotFoundError(f"File from name attribute not found: {source_path}")
                else:
                    logger.error(f"Unsupported video file type: {type(video_file)}")
                    raise ValueError(f"Unsupported video file type: {type(video_file)}")
            except Exception as e:
                logger.error(f"Failed to handle unknown file type: {e}")
                raise ValueError(f"Cannot process video file: {e}")
        
        # Set proper permissions on the saved file
        os.chmod(temp_video_path, 0o666)
        
        # Verify file exists and has content
        if not os.path.exists(temp_video_path) or os.path.getsize(temp_video_path) == 0:
            raise ValueError("Video file is empty or could not be saved")
        
        # Copy DINOv2 files if needed before processing
        # This needs to happen right after PyTorch Hub downloads but before model loading
        logger.info("Ensuring DINOv2 files are ready for processing...")
        copy_dinov2_files_if_needed()
        
        # Set up a monitoring patch for torch.hub.load to replace files immediately after download
        original_torch_hub_load = None
        try:
            import torch.hub
            original_torch_hub_load = torch.hub.load
            
            def patched_torch_hub_load(*args, **kwargs):
                logger.info(f"PyTorch Hub load called with: {args[0] if args else 'unknown'}")
                
                # Call the original function first
                result = original_torch_hub_load(*args, **kwargs)
                
                # If this was a DINOv2 call, immediately replace the files
                if args and 'dinov2' in str(args[0]):
                    logger.info("DINOv2 downloaded! Immediately replacing with robust versions...")
                    
                    # Try multiple times to ensure files are replaced
                    import time
                    for attempt in range(5):
                        if copy_dinov2_files_if_needed():
                            logger.info("Successfully replaced DINOv2 files!")
                            break
                        else:
                            logger.info(f"Attempt {attempt + 1} failed, retrying in 1 second...")
                            time.sleep(1)
                
                return result
            
            # Temporarily patch torch.hub.load
            torch.hub.load = patched_torch_hub_load
            logger.info("Patched torch.hub.load to replace DINOv2 files after download")
        except Exception as e:
            logger.warning(f"Could not patch torch.hub.load: {e}")
        
        logger.info(f"Processing video: {temp_video_path}")
        # Webcam WebM (and some Gradio temps) need a clean MP4 before decord.
        if needs_video_normalization(temp_video_path):
            normalized_path = normalize_video_for_inference(temp_video_path, temp_dir)
            if normalized_path != temp_video_path and os.path.exists(temp_video_path):
                try:
                    os.remove(temp_video_path)
                except OSError:
                    pass
            temp_video_path = normalized_path

        try:
            output_text = processor.process_video(temp_video_path)
        finally:
            # Restore original function
            if original_torch_hub_load:
                try:
                    import torch.hub
                    torch.hub.load = original_torch_hub_load
                    logger.info("Restored original torch.hub.load")
                except:
                    pass
        
        logger.info(f"Video processed successfully. Output: {output_text[:100]}...")
        
        # Clean up temp file
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
            logger.info("Temporary video file cleaned up")
        
        return output_text
        
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return f"Error processing video: {str(e)}\n\nPlease check that your video is a valid ASL video under 10 seconds."

# # Create Gradio interface
# def create_interface():
#    """Create the Gradio interface"""
#    description = """
#    Upload an ASL* video to get an English translation.  *Sign languages belonging to the same sign language family as ASL (e.g. Ghanaian Sign Language, as well as others listed in Table 7, Row 1 of https://aclanthology.org/2023.findings-emnlp.664.pdf) might also have non-trivial performance, although the model is trained only on ASL data.


# This app uses TTIC's foundation model SHuBERT (introduced in an ACL 2025 paper, see http://shubert.pals.ttic.edu).
     
#    **Requirements:**
#    - We recommend that videos be under 20 seconds.  Performance for longer videos has not been tested.
#    - The signer should be the main part (e.g. 90% of the area) of the video. Videos recorded from a phone camera, tablet, or personal computer should work well. Studio recordings where the signer is farther from the camera may not work as well.
#    - Supported formats: MP4, MOV

#    **Note:**
#    - This is just a demo of a research project, and should NOT be used to replace an interpreter in any way.
#    - Videos will be deleted after the output is generated.
#    - Inquires or feedback? Please email us at shesterg@ttic.edu
#    """
  
#    if initialization_error:
#        description += f"\n\n:warning: **Initialization Error:** {initialization_error}"
  
    
# #    dailymoth_pathlist = download_example_videos()

#    src_dir = os.path.dirname(os.path.abspath(__file__))
#    dailymoth_pathlist = []
#    L5hUxT5YbnY_crop_1 = "dailymoth_examples/L5hUxT5YbnY_crop_1.mp4"
#    L5hUxT5YbnY_crop_2 = "dailymoth_examples/L5hUxT5YbnY_crop_2.mp4"
#    L5hUxT5YbnY_crop_3 = "dailymoth_examples/L5hUxT5YbnY_crop_3.mp4"
#    L5hUxT5YbnY_crop_4 = "dailymoth_examples/L5hUxT5YbnY_crop_4.mp4"
#    L5hUxT5YbnY_crop_5 = "dailymoth_examples/L5hUxT5YbnY_crop_5.mp4"
#    L5hUxT5YbnY_crop_6 = "dailymoth_examples/L5hUxT5YbnY_crop_6.mp4"
#    L5hUxT5YbnY_crop_7 = "dailymoth_examples/L5hUxT5YbnY_crop_7.mp4"
#    rDUefZVPfmU_crop_1 = "dailymoth_examples/rDUefZVPfmU_crop_1.mp4"
#    rDUefZVPfmU_crop_2 = "dailymoth_examples/rDUefZVPfmU_crop_2.mp4"
#    rDUefZVPfmU_crop_3 = "dailymoth_examples/rDUefZVPfmU_crop_3.mp4"
#    rDUefZVPfmU_crop_4 = "dailymoth_examples/rDUefZVPfmU_crop_4.mp4"
#    rDUefZVPfmU_crop_5 = "dailymoth_examples/rDUefZVPfmU_crop_5.mp4"
#    rDUefZVPfmU_crop_6 = "dailymoth_examples/rDUefZVPfmU_crop_6.mp4"
#    rDUefZVPfmU_crop_7 = "dailymoth_examples/rDUefZVPfmU_crop_7.mp4"
#    rDUefZVPfmU_crop_8 = "dailymoth_examples/rDUefZVPfmU_crop_8.mp4"
#    rDUefZVPfmU_crop_9 = "dailymoth_examples/rDUefZVPfmU_crop_9.mp4"
#    rDUefZVPfmU_crop_10 = "dailymoth_examples/rDUefZVPfmU_crop_10.mp4"
#    dailymoth_filenames = [L5hUxT5YbnY_crop_1, L5hUxT5YbnY_crop_2, L5hUxT5YbnY_crop_3, L5hUxT5YbnY_crop_4, L5hUxT5YbnY_crop_5, L5hUxT5YbnY_crop_6, L5hUxT5YbnY_crop_7, rDUefZVPfmU_crop_1, rDUefZVPfmU_crop_2, rDUefZVPfmU_crop_3, rDUefZVPfmU_crop_4, rDUefZVPfmU_crop_5, rDUefZVPfmU_crop_6, rDUefZVPfmU_crop_7, rDUefZVPfmU_crop_8, rDUefZVPfmU_crop_9, rDUefZVPfmU_crop_10]
   
#    for filename in dailymoth_filenames:
#        src_path = os.path.join(src_dir, filename)
#        if os.path.exists(src_path):
#            dailymoth_pathlist.append(src_path)
#        else:
#            print(f"Warning: File not found at {src_path}")
       
#    with gr.Blocks(title="ASL Video to English Text Translation") as interface:
#        gr.Markdown(f"# ASL Video to English Text Translation\n\n{description}")
    
#    with gr.Row():
#        with gr.Column():
#            video_input = gr.Video(label="ASL Video (under 20 seconds)", format="mp4", height=480, width=640)
#            submit_btn = gr.Button("Translate", variant="primary")
#        with gr.Column():
#            output_text = gr.Textbox(label="English Translation", lines=3)
#            # Add examples section
#            if dailymoth_pathlist:  # Only show examples if we have valid files
#                gr.Examples(
#                    examples=dailymoth_pathlist,
#                    inputs=video_input,
#                    label="Click a video to try an example"
#                )
                
#                # Add attribution note for the examples
#                gr.Markdown("""
#                ---
#                **Example Videos Attribution:**
#                The example videos used in this demo are from [The Daily Moth](https://www.youtube.com/@TheDailyMoth), 
#                a popular ASL news channel made by deaf creators. Specifically, they are from the Previews of [July 10](https://www.youtube.com/watch?v=rDUefZVPfmU) and [July 11](https://www.youtube.com/watch?v=L5hUxT5YbnY) 2025 Top Stories.
#                The videos are only used for illustrative purposes, and all rights to the content belong to The Daily Moth. In this light, we encourage to subscribe to their [channel](https://members.dailymoth.com/about).
#                """)
#            else:
#                gr.Markdown("*No example videos available at this time.*")

# #    video_input = gr.Video(label="ASL Video (under 20 seconds)", format="mp4", height=480, width=640)
# #    text_output = gr.Textbox(label="English Translation", lines=5)
  
  
  
# #    interface = gr.Interface(
# #        fn=process_video,
# #        inputs=video_input,
# #        outputs=text_output,
# #        title="ASL Video to English Text Translation",
# #        description=description,
# #        article="",
# #     #    examples=dailymoth_pathlist,  
# #     #    example_labels=["Officials with an EU force said they are searching for the missing."], 
# #        allow_flagging="never",    
# #    )
   
# #    gr.Examples(
# #         examples=dailymoth_pathlist,
# #         inputs=video_input,
# #         label="Click a video to try an example"
# #     )
#    submit_btn.click(fn=process_video, inputs=video_input, outputs=output_text)
   
#    return interface


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --asl-bg: #f5f7fa;
  --asl-surface: #ffffff;
  --asl-primary: #1a73e8;
  --asl-primary-hover: #1557b0;
  --asl-text: #111827;
  --asl-muted: #6b7280;
  --asl-border: #e5e7eb;
  --asl-radius: 14px;
  --asl-shadow: 0 1px 3px rgba(16, 24, 40, 0.06), 0 8px 24px rgba(16, 24, 40, 0.04);
}

.gradio-container,
.gradio-container.fillable,
div.gradio-container {
  font-family: 'Manrope', system-ui, sans-serif !important;
  max-width: 100% !important;
  width: 100% !important;
  margin: 0 !important;
  padding: 0 40px 48px !important;
  background: var(--asl-bg) !important;
  color: var(--asl-text) !important;
  box-sizing: border-box !important;
}

.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain {
  max-width: 100% !important;
  width: 100% !important;
  background: transparent !important;
}

footer, .svelte-1skrz9j { display: none !important; }

/* Header */
.asl-header {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  align-items: center;
  gap: 16px;
  padding: 20px 0 8px;
}
.asl-brand {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  font-size: 1.15rem;
  font-weight: 800;
  color: var(--asl-text);
  letter-spacing: -0.02em;
  white-space: nowrap;
  justify-self: start;
}
.asl-brand-logo {
  width: 36px;
  height: 36px;
  flex-shrink: 0;
  display: block;
  border-radius: 10px;
  box-shadow: 0 4px 12px rgba(26, 115, 232, 0.28);
}
.asl-nav {
  display: flex;
  gap: 28px;
  align-items: center;
  justify-self: center;
}
.asl-nav a {
  color: var(--asl-muted);
  text-decoration: none;
  font-size: 0.95rem;
  font-weight: 500;
  padding-bottom: 4px;
  border-bottom: 2px solid transparent;
}
.asl-nav a.active {
  color: var(--asl-primary);
  border-bottom-color: var(--asl-primary);
  font-weight: 600;
}
.asl-nav a:hover { color: var(--asl-text); }

/* Hero */
.asl-hero {
  text-align: left;
  padding: 28px 0 8px;
}
.asl-hero h1 {
  margin: 0 0 10px;
  font-size: clamp(1.75rem, 3.2vw, 2.35rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  color: var(--asl-text);
  line-height: 1.15;
}
.asl-hero p {
  margin: 0;
  max-width: 52rem;
  color: var(--asl-muted);
  font-size: 1.02rem;
  line-height: 1.55;
  font-weight: 500;
}

/* Section labels */
.asl-panel-label {
  display: flex;
  align-items: center;
  gap: 8px;
  color: var(--asl-primary);
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  margin: 8px 0 10px;
}
.asl-panel-label svg { flex-shrink: 0; }

/* Hide default component labels we replace visually */
#input-stream-col .label-wrap,
#output-col .label-wrap { display: none !important; }

#input-stream-col,
#output-col {
  background: transparent !important;
}

# Video dropzone / webcam panels
#video-input,
#webcam-input {
  border: 1.5px dashed #d1d5db !important;
  border-radius: var(--asl-radius) !important;
  background: var(--asl-surface) !important;
  box-shadow: var(--asl-shadow);
  min-height: 280px;
  overflow: hidden;
}
#video-input .wrap,
#video-input .empty,
#video-input .upload-container,
#webcam-input .wrap,
#webcam-input .empty,
#webcam-input .upload-container {
  min-height: 260px;
  background: transparent !important;
}
#video-input video,
#webcam-input video {
  border-radius: calc(var(--asl-radius) - 2px);
}

/* Input mode tabs */
#input-mode-tabs {
  margin-bottom: 4px;
}
#input-mode-tabs .tab-nav,
#input-mode-tabs .tabs {
  border: none !important;
}
#input-mode-tabs button {
  font-family: 'Manrope', system-ui, sans-serif !important;
  font-weight: 600 !important;
  font-size: 0.9rem !important;
}

/* Output panel */
#output-box textarea,
#output-box .scroll-hide textarea {
  min-height: 220px !important;
  font-size: 1.05rem !important;
  line-height: 1.55 !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  color: var(--asl-text) !important;
  font-style: italic;
}
#output-box {
  border: 1px solid var(--asl-border) !important;
  border-radius: var(--asl-radius) !important;
  background: var(--asl-surface) !important;
  box-shadow: var(--asl-shadow);
  padding-bottom: 4px;
}
#output-box .copy-button { display: none !important; }

.asl-output-meta {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 4px 2px 8px;
  flex-wrap: wrap;
}
.asl-model-badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: var(--asl-muted);
  font-size: 0.82rem;
  font-weight: 600;
}
.asl-model-badge .dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #22c55e;
  box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18);
}

/* Primary CTA */
#generate-btn,
#generate-webcam-btn {
  background: var(--asl-primary) !important;
  border: none !important;
  color: #fff !important;
  font-weight: 700 !important;
  font-size: 1rem !important;
  border-radius: 12px !important;
  min-height: 48px !important;
  box-shadow: 0 8px 20px rgba(26, 115, 232, 0.28);
}
#generate-btn:hover,
#generate-webcam-btn:hover {
  background: var(--asl-primary-hover) !important;
}

#copy-btn, #listen-btn {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--asl-muted) !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  min-width: auto !important;
  padding: 4px 10px !important;
}
#copy-btn:hover, #listen-btn:hover {
  color: var(--asl-text) !important;
  background: #f3f4f6 !important;
}

/* Examples */
.asl-examples-head {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 16px;
  margin-top: 36px;
  margin-bottom: 4px;
}
.asl-examples-head h2 {
  margin: 0 0 6px;
  font-size: 1.25rem;
  font-weight: 800;
  letter-spacing: -0.02em;
}
.asl-examples-head p {
  margin: 0;
  color: var(--asl-muted);
  font-size: 0.95rem;
}
.asl-carousel-nav {
  display: flex;
  gap: 8px;
}
.asl-carousel-nav button {
  width: 36px;
  height: 36px;
  border-radius: 999px;
  border: 1px solid var(--asl-border);
  background: var(--asl-surface);
  color: var(--asl-text);
  cursor: pointer;
  font-size: 1rem;
  line-height: 1;
}
.asl-carousel-nav button:hover {
  border-color: var(--asl-primary);
  color: var(--asl-primary);
}

#examples-wrap .gallery,
#examples-wrap .grid-wrap,
#examples-wrap .svelte-1b6s6s {
  gap: 14px !important;
}
#examples-wrap .thumbnail-item,
#examples-wrap .gallery-item,
#examples-wrap button.thumbnail-lg,
#examples-wrap .thumbnail-item img,
#examples-wrap video {
  border-radius: 12px !important;
}
#examples-wrap .label {
  color: var(--asl-muted) !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
}
#examples-wrap .table-wrap,
#examples-wrap .overflow-x-auto {
  overflow-x: auto;
  scroll-behavior: smooth;
}

.asl-attribution {
  margin-top: 10px;
  color: var(--asl-muted);
  font-size: 0.8rem;
  line-height: 1.45;
}
.asl-attribution a { color: var(--asl-primary); }

/* Footer */
.asl-footer {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 24px;
  flex-wrap: wrap;
  margin-top: 48px;
  padding-top: 28px;
  border-top: 1px solid var(--asl-border);
}
.asl-footer-brand {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-weight: 800;
  color: #374151;
  margin-bottom: 6px;
}
.asl-footer-brand .asl-brand-logo {
  width: 28px;
  height: 28px;
  border-radius: 8px;
  box-shadow: none;
}
.asl-footer-copy {
  color: var(--asl-muted);
  font-size: 0.82rem;
}
.asl-footer-links {
  display: flex;
  gap: 22px;
  flex-wrap: wrap;
}
.asl-footer-links a {
  color: var(--asl-muted);
  text-decoration: none;
  font-size: 0.85rem;
  font-weight: 500;
}
.asl-footer-links a:hover { color: var(--asl-text); }

.asl-alert {
  background: #fff7ed;
  border: 1px solid #fed7aa;
  color: #9a3412;
  border-radius: 12px;
  padding: 12px 14px;
  margin: 12px 0 0;
  font-size: 0.92rem;
}

@media (max-width: 768px) {
  .asl-nav { display: none; }
  .asl-hero h1 { font-size: 1.6rem; }
  .gradio-container { padding: 0 16px 32px !important; }
}
"""


def _collect_example_videos():
    """Resolve available Daily Moth example clips with display labels."""
    src_dir = os.path.dirname(os.path.abspath(__file__))
    labeled = [
        ("Daily Greeting (Formal)", "dailymoth_examples/L5hUxT5YbnY_crop_1.mp4"),
        ("Research Terms Discussion", "dailymoth_examples/L5hUxT5YbnY_crop_2.mp4"),
        ("Emergency Instructions", "dailymoth_examples/L5hUxT5YbnY_crop_3.mp4"),
        ("Weather Report Summary", "dailymoth_examples/L5hUxT5YbnY_crop_4.mp4"),
        ("Global News Update", "dailymoth_examples/L5hUxT5YbnY_crop_5.mp4"),
        ("Community Update", "dailymoth_examples/L5hUxT5YbnY_crop_6.mp4"),
        ("Top Story Preview", "dailymoth_examples/L5hUxT5YbnY_crop_7.mp4"),
        ("Daily Briefing A", "dailymoth_examples/rDUefZVPfmU_crop_1.mp4"),
        ("Daily Briefing B", "dailymoth_examples/rDUefZVPfmU_crop_2.mp4"),
        ("Daily Briefing C", "dailymoth_examples/rDUefZVPfmU_crop_3.mp4"),
        ("Daily Briefing D", "dailymoth_examples/rDUefZVPfmU_crop_4.mp4"),
        ("Daily Briefing E", "dailymoth_examples/rDUefZVPfmU_crop_5.mp4"),
        ("Daily Briefing F", "dailymoth_examples/rDUefZVPfmU_crop_6.mp4"),
        ("Daily Briefing G", "dailymoth_examples/rDUefZVPfmU_crop_7.mp4"),
        ("Daily Briefing H", "dailymoth_examples/rDUefZVPfmU_crop_8.mp4"),
        ("Daily Briefing I", "dailymoth_examples/rDUefZVPfmU_crop_9.mp4"),
        ("Daily Briefing J", "dailymoth_examples/rDUefZVPfmU_crop_10.mp4"),
    ]
    examples = []
    for label, rel_path in labeled:
        path = os.path.join(src_dir, rel_path)
        if os.path.exists(path):
            examples.append([path])
        else:
            print(f"Warning: File not found at {path}")
    return examples


def create_interface():
    """Create the Gradio interface for Sign Speak AI."""
    example_videos = _collect_example_videos()

    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Manrope"),
        font_mono=gr.themes.GoogleFont("IBM Plex Mono"),
    ).set(
        body_background_fill="#f5f7fa",
        body_background_fill_dark="#f5f7fa",
        block_background_fill="#ffffff",
        block_border_width="0px",
        block_shadow="none",
        button_primary_background_fill="#1a73e8",
        button_primary_background_fill_hover="#1557b0",
        button_primary_text_color="#ffffff",
        button_large_radius="12px",
    )

    brand_logo_header = """
    <svg class="asl-brand-logo" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="ss-bg-header" x1="6" y1="4" x2="34" y2="36" gradientUnits="userSpaceOnUse">
          <stop stop-color="#2B82F6"/>
          <stop offset="1" stop-color="#1557B0"/>
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="11" fill="url(#ss-bg-header)"/>
      <path d="M14.2 25.5c0 3.2 2.1 5.2 5.5 5.2 3.6 0 5.9-2.2 5.9-5.6v-8.2c0-.7-.5-1.2-1.2-1.2s-1.2.5-1.2 1.2v2.1c0 .4-.3.7-.7.7s-.7-.3-.7-.7v-3.4c0-.7-.5-1.2-1.2-1.2s-1.2.5-1.2 1.2v3.4c0 .4-.3.7-.7.7s-.7-.3-.7-.7V14c0-.7-.5-1.2-1.2-1.2S16 13.3 16 14v7.8c0 .4-.3.7-.7.7s-.7-.3-.7-.7v-4.1c0-.7-.5-1.2-1.2-1.2s-1.2.5-1.2 1.2v7.8z" fill="#fff"/>
      <path d="M28.2 16.2c1.1 1.2 1.8 2.8 1.8 4.5s-.7 3.3-1.8 4.5" stroke="#fff" stroke-width="1.7" stroke-linecap="round"/>
      <path d="M31.2 14c1.8 1.8 2.9 4.2 2.9 6.8s-1.1 5-2.9 6.8" stroke="#DCEBFF" stroke-width="1.7" stroke-linecap="round"/>
    </svg>
    """
    brand_logo_footer = """
    <svg class="asl-brand-logo" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="ss-bg-footer" x1="6" y1="4" x2="34" y2="36" gradientUnits="userSpaceOnUse">
          <stop stop-color="#2B82F6"/>
          <stop offset="1" stop-color="#1557B0"/>
        </linearGradient>
      </defs>
      <rect width="40" height="40" rx="11" fill="url(#ss-bg-footer)"/>
      <path d="M14.2 25.5c0 3.2 2.1 5.2 5.5 5.2 3.6 0 5.9-2.2 5.9-5.6v-8.2c0-.7-.5-1.2-1.2-1.2s-1.2.5-1.2 1.2v2.1c0 .4-.3.7-.7.7s-.7-.3-.7-.7v-3.4c0-.7-.5-1.2-1.2-1.2s-1.2.5-1.2 1.2v3.4c0 .4-.3.7-.7.7s-.7-.3-.7-.7V14c0-.7-.5-1.2-1.2-1.2S16 13.3 16 14v7.8c0 .4-.3.7-.7.7s-.7-.3-.7-.7v-4.1c0-.7-.5-1.2-1.2-1.2s-1.2.5-1.2 1.2v7.8z" fill="#fff"/>
      <path d="M28.2 16.2c1.1 1.2 1.8 2.8 1.8 4.5s-.7 3.3-1.8 4.5" stroke="#fff" stroke-width="1.7" stroke-linecap="round"/>
      <path d="M31.2 14c1.8 1.8 2.9 4.2 2.9 6.8s-1.1 5-2.9 6.8" stroke="#DCEBFF" stroke-width="1.7" stroke-linecap="round"/>
    </svg>
    """

    header_html = f"""
    <div class="asl-header">
      <div class="asl-brand">{brand_logo_header}<span>Sign Speak AI</span></div>
      <nav class="asl-nav">
        <a class="active" href="#translator">Dashboard</a>
        <a href="http://shubert.pals.ttic.edu" target="_blank" rel="noopener">Resources</a>
      </nav>
    </div>
    """

    hero_html = """
    <div class="asl-hero" id="translator">
      <h1>AI-Powered ASL Translation</h1>
      <p>A professional research tool facilitating global understanding through foundation-model-driven Sign Language translation.</p>
    </div>
    """

    input_label_html = """
    <div class="asl-panel-label">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 6h8a2 2 0 012 2v8a2 2 0 01-2 2H5a2 2 0 01-2-2V8a2 2 0 012-2z" stroke="#1a73e8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      INPUT STREAM
    </div>
    """

    output_label_html = """
    <div class="asl-panel-label">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <path d="M4 7h7M4 12h16M4 17h10M15 5l5 7-5 7" stroke="#1a73e8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      </svg>
      ENGLISH OUTPUT
    </div>
    """

    examples_head_html = """
    <div class="asl-examples-head" id="examples">
      <div>
        <h2>Try an Example</h2>
        <p>Experience the model's capabilities with curated reference clips.</p>
      </div>
      <div class="asl-carousel-nav">
        <button type="button" onclick="(function(){const el=document.querySelector('#examples-wrap .overflow-x-auto, #examples-wrap .table-wrap, #examples-wrap'); if(el) el.scrollBy({left:-320, behavior:'smooth'});})()">‹</button>
        <button type="button" onclick="(function(){const el=document.querySelector('#examples-wrap .overflow-x-auto, #examples-wrap .table-wrap, #examples-wrap'); if(el) el.scrollBy({left:320, behavior:'smooth'});})()">›</button>
      </div>
    </div>
    """

    footer_html = f"""
    <div class="asl-footer">
      <div>
        <div class="asl-footer-brand">{brand_logo_footer}<span>Sign Speak AI</span></div>
        <div class="asl-footer-copy">© 2024 Facilitating global understanding through research.</div>
      </div>
      <div class="asl-footer-links">
        <a href="https://huggingface.co/privacy" target="_blank" rel="noopener">Privacy Policy</a>
        <a href="https://huggingface.co/terms-of-service" target="_blank" rel="noopener">Terms of Service</a>
        <a href="http://shubert.pals.ttic.edu" target="_blank" rel="noopener">API Documentation</a>
      </div>
    </div>
    """

    with gr.Blocks(
        title="Sign Speak AI",
        theme=theme,
        css=CUSTOM_CSS,
        analytics_enabled=False,
        fill_width=True,
    ) as interface:
        gr.HTML(header_html)
        gr.HTML(hero_html)

        if initialization_error:
            gr.HTML(
                f'<div class="asl-alert"><strong>Initialization Error:</strong> '
                f'{initialization_error}</div>'
            )

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, elem_id="input-stream-col"):
                gr.HTML(input_label_html)
                with gr.Tabs(elem_id="input-mode-tabs"):
                    with gr.Tab("Upload"):
                        video_input = gr.Video(
                            label="Input Stream",
                            format="mp4",
                            height=300,
                            elem_id="video-input",
                            sources=["upload"],
                        )
                        gr.HTML(
                            '<div style="color:#9ca3af;font-size:0.8rem;margin:-4px 0 10px;'
                            'text-align:center;">Supported: MP4, MOV (max 20s)</div>'
                        )
                        submit_btn = gr.Button(
                            "Generate Translation",
                            variant="primary",
                            elem_id="generate-btn",
                            size="lg",
                        )

                    with gr.Tab("Live Webcam"):
                        webcam_input = gr.Video(
                            label="Webcam",
                            format="mp4",
                            height=300,
                            elem_id="webcam-input",
                            sources=["webcam"],
                            # mirror=False: Gradio otherwise hflips the *saved* clip,
                            # which swaps left/right hands and hurts ASL translation.
                            webcam_options=gr.WebcamOptions(
                                mirror=False,
                                constraints={"video": {"width": 640, "height": 480}},
                            ),
                        )
                        gr.HTML(
                            '<div style="color:#9ca3af;font-size:0.8rem;margin:-4px 0 10px;'
                            'text-align:left;line-height:1.45;padding:0 4px;">'
                            "<b>Tips for better/faster results:</b> record <b>5–10 seconds</b> "
                            "(longer clips are trimmed to ~10s); sit close so you fill most of the frame; "
                            "sign directly to the camera (not a phone screen); good lighting. "
                            "First run after restart is slower while models load; later runs are faster. "
                            "This model works best on continuous ASL, not isolated poster signs."
                            "</div>"
                        )
                        webcam_submit_btn = gr.Button(
                            "Generate Translation",
                            variant="primary",
                            elem_id="generate-webcam-btn",
                            size="lg",
                        )

            with gr.Column(scale=1, elem_id="output-col"):
                gr.HTML(output_label_html)
                output_text = gr.Textbox(
                    label="English Output",
                    lines=10,
                    max_lines=14,
                    placeholder="Awaiting input...",
                    elem_id="output-box",
                    show_copy_button=False,
                    interactive=False,
                )
                with gr.Row(elem_classes=["asl-output-meta"]):
                    with gr.Row():
                        copy_btn = gr.Button("Copy", elem_id="copy-btn", size="sm")
                        listen_btn = gr.Button("Listen", elem_id="listen-btn", size="sm")
                    gr.HTML(
                        '<div class="asl-model-badge"><span class="dot"></span>'
                        "Model: SHuBERT v2.1</div>"
                    )

        with gr.Accordion("Guidelines & notes", open=False, elem_id="guidelines"):
            gr.Markdown(
                """
Upload an ASL* video **or record with the webcam** to get an English translation.
*Sign languages belonging to the same sign language family as ASL may also show
non-trivial performance, although the model is trained only on ASL data.

This app uses TTIC's foundation model **SHuBERT**
([ACL 2025](http://shubert.pals.ttic.edu)).

**Requirements**
- Clips under 20 seconds recommended (upload or webcam recording)
- Signer should fill most of the frame
- Supported uploads: MP4, MOV
**Live Webcam tips**
- Record 5–10 seconds (not 1–2 quick gestures)
- Face the camera; upper body should fill most of the frame
- Preview is not mirrored (left/right stay correct for ASL)
- Best results: continuous natural signing — not isolated poster-style signs
- Compare quality with the Daily Moth examples under **Upload**

**Note:** Research demo only — not a replacement for a qualified interpreter.
Videos are deleted after translation.
                """
            )

        if example_videos:
            gr.HTML(examples_head_html)
            with gr.Column(elem_id="examples-wrap"):
                gr.Examples(
                    examples=example_videos,
                    inputs=video_input,
                    label="",
                    examples_per_page=5,
                )
            gr.HTML(
                """
                <div class="asl-attribution">
                  Example clips from
                  <a href="https://www.youtube.com/@TheDailyMoth" target="_blank" rel="noopener">The Daily Moth</a>
                  (previews of
                  <a href="https://www.youtube.com/watch?v=rDUefZVPfmU" target="_blank" rel="noopener">July 10</a>
                  and
                  <a href="https://www.youtube.com/watch?v=L5hUxT5YbnY" target="_blank" rel="noopener">July 11</a>
                  2025 Top Stories). Rights belong to The Daily Moth.
                </div>
                """
            )
        else:
            gr.Markdown("*No example videos available at this time.*")

        gr.HTML(footer_html)

        # Upload path (unchanged)
        submit_btn.click(fn=process_video, inputs=video_input, outputs=output_text)
        # Webcam Phase 1: recorded clip → same translation pipeline
        webcam_submit_btn.click(
            fn=process_video, inputs=webcam_input, outputs=output_text
        )

        copy_btn.click(
            fn=None,
            inputs=[output_text],
            js="(text) => { navigator.clipboard.writeText(text || ''); }",
        )
        listen_btn.click(
            fn=None,
            inputs=[output_text],
            js=(
                "(text) => { if (!text) return; "
                "window.speechSynthesis.cancel(); "
                "const u = new SpeechSynthesisUtterance(text); "
                "window.speechSynthesis.speak(u); }"
            ),
        )

    return interface


# Create the demo
demo = create_interface()

if __name__ == "__main__":
    # Launch with better configuration for Hugging Face Spaces
    logger.info("Launching Gradio interface...")
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )