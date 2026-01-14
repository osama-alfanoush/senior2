"""
Intelligent Voice Activity Detection (VAD) Service - OPTIMIZED VERSION
Uses multiple VAD methods and stores results in PostgreSQL
Optimizations: Model caching, vectorized operations, parallel processing, better segment merging
"""
import json
import logging
import time
import numpy as np
import soundfile as sf
import torch
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from scipy.signal import find_peaks
from concurrent.futures import ThreadPoolExecutor
import threading
import gc
import os

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    logging.warning("Librosa not available for advanced audio features")

from sqlalchemy.orm import Session
from models.vad_result import VadResult
from schemas.vad_result import VadResultCreate, VadResultResponse
from repositories.vad_result_repository import VadResultRepository

try:
    import webrtcvad
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False
    logging.warning("WebRTC VAD not available")

try:
    from speechbrain.inference import VAD
    SPEECHBRAIN_VAD_AVAILABLE = True
except ImportError:
    SPEECHBRAIN_VAD_AVAILABLE = False
    logging.warning("SpeechBrain VAD not available")

try:
    from config import settings
except ImportError:
    from config.settings import settings

try:
    from shared.exceptions import VADProcessingError
except ImportError:
    from core.exceptions import VADProcessingError

logger = logging.getLogger(__name__)

# Global VAD model cache - expensive to load
_speechbrain_vad_model = None
_speechbrain_vad_loaded = False
_vad_model_lock = threading.Lock()


def get_speechbrain_vad():
    """Get cached SpeechBrain VAD model (thread-safe singleton)"""
    global _speechbrain_vad_model, _speechbrain_vad_loaded
    
    if _speechbrain_vad_loaded:
        return _speechbrain_vad_model
    
    with _vad_model_lock:
        # Double-check locking
        if _speechbrain_vad_loaded:
            return _speechbrain_vad_model
        
        if SPEECHBRAIN_VAD_AVAILABLE:
            try:
                _speechbrain_vad_model = VAD.from_hparams(
                    source="speechbrain/vad-crdnn-libriparty"
                )
                logger.info("✅ SpeechBrain VAD model loaded (cached globally)")
            except Exception as e:
                logger.warning(f"⚠️ Failed to load SpeechBrain VAD: {e}")
                _speechbrain_vad_model = None
        
        _speechbrain_vad_loaded = True
    
    return _speechbrain_vad_model


class IntelligentVADService:
    """Advanced VAD service with multiple detection methods and PostgreSQL storage - OPTIMIZED"""
    
    # Processing configuration
    MAX_AUDIO_DURATION = 3600  # 1 hour max
    PARALLEL_CHUNK_SIZE = 60  # Process 60s chunks in parallel
    
    def __init__(self, db: Session):
        self.db = db
        self.repo = VadResultRepository(db)
        
        self.config = {
            "target_sample_rate": getattr(settings, 'target_sample_rate', 16000),
            "chunk_duration": 30.0,
            "min_speech_duration": getattr(settings, 'min_speech_duration', 0.5),
            "energy_threshold": getattr(settings, 'vad_energy_threshold', 0.5),
            "vad_aggressiveness": getattr(settings, 'vad_aggressiveness', 2),
            # New optimization settings
            "merge_gap_threshold": 0.3,  # Merge segments with gap < 0.3s
            "min_segment_duration": 0.25,  # Minimum valid segment
            "max_segment_duration": 60.0,  # Maximum segment before split
        }
        
        logger.info(f"🎵 VAD Service initialized with config: {self.config}")
        
        # Use cached VAD model
        self.vad_model = get_speechbrain_vad()
        self.use_advanced_vad = self.vad_model is not None
        
        # Initialize WebRTC VAD (lightweight, can be per-instance)
        self.webrtc_vad = None
        if WEBRTC_AVAILABLE:
            try:
                self.webrtc_vad = webrtcvad.Vad(self.config["vad_aggressiveness"])
                logger.info("✅ WebRTC VAD initialized")
            except Exception as e:
                logger.warning(f"⚠️ Failed to initialize WebRTC VAD: {e}")
        
        # Thread pool for parallel processing
        self._executor = ThreadPoolExecutor(
            max_workers=min(4, os.cpu_count() or 2),
            thread_name_prefix="vad"
        )
        
        self._performance_stats = {
            "total_processed_duration": 0.0,
            "total_speech_duration": 0.0,
            "total_segments": 0,
            "avg_speech_ratio": 0.0,
            "avg_processing_speed": 0.0
        }

    def run_intelligent_vad(
        self, 
        input_path: str, 
        out_dir: str, 
        file_id: int
    ) -> Dict[str, Any]:
        """Advanced VAD with multiple detection methods and post-processing + PostgreSQL storage - OPTIMIZED"""
        start_time = time.time()
        
        try:
            logger.info(f"🎤 Running intelligent VAD on: {input_path}")

            # Load and validate audio with memory-efficient loading
            audio, sr = sf.read(input_path, dtype='float32')
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1, dtype=np.float32)

            duration = len(audio) / sr
            logger.info(f"📊 Processing audio: {duration:.2f}s at {sr}Hz")
            
            # Truncate if too long
            if duration > self.MAX_AUDIO_DURATION:
                logger.warning(f"⚠️ Audio too long ({duration:.0f}s), truncating")
                audio = audio[:int(self.MAX_AUDIO_DURATION * sr)]
                duration = self.MAX_AUDIO_DURATION

            # Apply appropriate VAD method
            if self.use_advanced_vad and self.vad_model:
                speech_segments = self._speechbrain_vad(audio, sr)
                vad_method = "SpeechBrain VAD"
                logger.info("🤖 Using SpeechBrain VAD")
            elif self.webrtc_vad and sr == 16000:
                speech_segments = self._webrtc_vad_optimized(audio, sr)
                vad_method = "WebRTC VAD"
                logger.info("🎙️ Using WebRTC VAD")
            else:
                speech_segments = self._hybrid_energy_vad_vectorized(audio, sr)
                vad_method = "Hybrid Energy VAD"
                logger.info("⚡ Using hybrid energy-based VAD")

            # Advanced post-processing
            filtered_segments = self._post_process_segments_advanced(speech_segments, duration)
            
            logger.info(f"📌 Detected {len(filtered_segments)} speech segments after filtering")

            # Save segments efficiently
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            segment_files, segment_info = self._save_segments_parallel(audio, sr, filtered_segments, out_path)

            # Store result in database
            vad_result = VadResultCreate(
                audio_id=file_id,
                segments={
                    "segments": filtered_segments,
                    "segment_files": segment_files,
                    "total_segments": len(filtered_segments),
                    "vad_method": vad_method,
                    "sample_rate": sr
                }
            )
            db_result = self.repo.create(VadResult(**vad_result.model_dump()))
            result_db_id = db_result.id
            logger.info(f"💾 VAD result saved to database with ID: {result_db_id}")

            # Calculate statistics
            total_speech_duration = sum(end - start for start, end in filtered_segments)
            speech_ratio = total_speech_duration / duration if duration > 0 else 0
            processing_time = time.time() - start_time
            processing_speed = duration / processing_time if processing_time > 0 else 0

            # Update performance stats
            self._update_performance_stats(duration, total_speech_duration, len(filtered_segments), processing_speed)
            
            # Cleanup memory
            del audio
            gc.collect()
            
            result = {
                "input_file": input_path,
                "output_dir": out_dir,
                "file_id": file_id,
                "segments": segment_info,
                "raw_segments": filtered_segments,
                "total_segments": len(filtered_segments),
                "total_speech_duration": total_speech_duration,
                "original_duration": duration,
                "speech_ratio": speech_ratio,
                "processing_time": processing_time,
                "processing_speed": f"{processing_speed:.1f}x realtime",
                "vad_method": vad_method,
                "performance_stats": self._performance_stats.copy(),
                "vad_result_id": result_db_id
            }

            logger.info(
                f"✅ VAD completed: {len(filtered_segments)} segments, "
                f"{speech_ratio:.1%} speech ratio, {processing_speed:.1f}x realtime"
            )
            return result

        except Exception as e:
            logger.error(f"❌ Intelligent VAD failed: {str(e)}")
            raise VADProcessingError(f"VAD processing failed: {str(e)}")

    def _speechbrain_vad(self, audio: np.ndarray, sr: int) -> List[Tuple[float, float]]:
        """Use SpeechBrain VAD model for speech detection - OPTIMIZED"""
        try:
            # Process in chunks for long audio to avoid memory issues
            chunk_duration = 60  # seconds
            chunk_samples = chunk_duration * sr
            
            all_segments = []
            
            if len(audio) <= chunk_samples:
                # Process entire audio
                audio_tensor = torch.tensor(audio).unsqueeze(0).float()
                
                with torch.no_grad():
                    speech_probs = self.vad_model.get_speech_prob_chunk(
                        audio_tensor, 
                        sample_rate=sr
                    )
                    boundaries = self.vad_model.get_boundaries(
                        speech_probs,
                        output_value="seconds"
                    )
                
                all_segments = [(float(start), float(end)) for start, end in boundaries]
            else:
                # Process in chunks
                for i in range(0, len(audio), chunk_samples):
                    chunk = audio[i:i + chunk_samples]
                    offset = i / sr
                    
                    chunk_tensor = torch.tensor(chunk).unsqueeze(0).float()
                    
                    with torch.no_grad():
                        speech_probs = self.vad_model.get_speech_prob_chunk(
                            chunk_tensor, 
                            sample_rate=sr
                        )
                        boundaries = self.vad_model.get_boundaries(
                            speech_probs,
                            output_value="seconds"
                        )
                    
                    # Adjust segment times by offset
                    for start, end in boundaries:
                        all_segments.append((float(start) + offset, float(end) + offset))
            
            logger.debug(f"SpeechBrain detected {len(all_segments)} raw segments")
            return all_segments
            
        except Exception as e:
            logger.warning(f"⚠️ SpeechBrain VAD failed: {e}, falling back to energy VAD")
            return self._hybrid_energy_vad_vectorized(audio, sr)

    def _webrtc_vad_optimized(self, audio: np.ndarray, sr: int) -> List[Tuple[float, float]]:
        """Use WebRTC VAD for speech detection - OPTIMIZED with numpy operations"""
        try:
            audio_16bit = (audio * 32767).astype(np.int16)
            frame_duration = 30  # ms
            frame_size = int(sr * frame_duration / 1000)
            
            # Pre-compute all frames
            num_frames = (len(audio_16bit) - frame_size) // frame_size
            
            # Vectorized frame extraction
            frames = np.array([
                audio_16bit[i * frame_size:(i + 1) * frame_size]
                for i in range(num_frames)
            ])
            
            # Process frames
            segments = []
            in_speech = False
            start_time = 0

            for i, frame in enumerate(frames):
                time_offset = i * frame_size / sr
                is_speech = self.webrtc_vad.is_speech(frame.tobytes(), sr)

                if is_speech and not in_speech:
                    start_time = time_offset
                    in_speech = True
                elif not is_speech and in_speech:
                    if time_offset - start_time >= self.config["min_segment_duration"]:
                        segments.append((start_time, time_offset))
                    in_speech = False

            # Handle last segment
            if in_speech:
                final_time = len(audio) / sr
                if final_time - start_time >= self.config["min_segment_duration"]:
                    segments.append((start_time, final_time))

            logger.debug(f"WebRTC detected {len(segments)} segments")
            return segments
            
        except Exception as e:
            logger.warning(f"⚠️ WebRTC VAD failed: {e}, falling back to energy VAD")
            return self._hybrid_energy_vad_vectorized(audio, sr)

    def _hybrid_energy_vad_vectorized(self, audio: np.ndarray, sr: int) -> List[Tuple[float, float]]:
        """Hybrid VAD using energy, ZCR, and spectral features - FULLY VECTORIZED"""
        try:
            frame_length = int(0.025 * sr)  # 25ms frames
            hop_length = int(0.010 * sr)    # 10ms hop
            
            # Vectorized frame creation
            num_frames = (len(audio) - frame_length) // hop_length
            if num_frames <= 0:
                return self._simple_chunking_fallback(len(audio) / sr)
            
            # Create frames matrix using stride tricks for efficiency
            frames = np.lib.stride_tricks.as_strided(
                audio,
                shape=(num_frames, frame_length),
                strides=(audio.strides[0] * hop_length, audio.strides[0])
            ).copy()  # Copy to avoid issues with non-contiguous memory
            
            # Vectorized feature calculation
            energy = np.sum(frames ** 2, axis=1)
            zcr = np.sum(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1) / frame_length
            
            # Spectral centroid (simplified, vectorized)
            window = np.hanning(frame_length)
            windowed_frames = frames * window
            fft_result = np.fft.rfft(windowed_frames, axis=1)
            magnitude = np.abs(fft_result)
            
            freqs = np.fft.rfftfreq(frame_length, 1/sr)
            mag_sum = np.sum(magnitude, axis=1)
            # Avoid division by zero
            mag_sum = np.maximum(mag_sum, 1e-10)
            spectral_centroid = np.sum(magnitude * freqs, axis=1) / mag_sum
            
            # Adaptive thresholding using percentiles
            energy_threshold = np.percentile(energy, 30)
            zcr_threshold = np.percentile(zcr, 70)
            centroid_threshold = np.percentile(spectral_centroid, 40)
            
            # Vectorized decision making
            speech_score = (
                (energy > energy_threshold).astype(np.int32) + 
                (zcr > zcr_threshold).astype(np.int32) + 
                (spectral_centroid > centroid_threshold).astype(np.int32)
            )
            
            speech_frames = speech_score >= 2
            
            # Smoothing with convolution
            kernel_size = 5
            if len(speech_frames) >= kernel_size:
                kernel = np.ones(kernel_size) / kernel_size
                smoothed = np.convolve(speech_frames.astype(float), kernel, mode='same')
                speech_frames = smoothed > 0.5
            
            # Convert frames to segments
            segments = self._frames_to_segments_optimized(speech_frames, hop_length, sr)
            
            logger.debug(f"Hybrid VAD detected {len(segments)} segments")
            return segments
            
        except Exception as e:
            logger.error(f"❌ Energy VAD failed: {e}")
            return self._simple_chunking_fallback(len(audio) / sr)

    def _frames_to_segments_optimized(
        self, 
        speech_frames: np.ndarray, 
        hop_length: int, 
        sr: int
    ) -> List[Tuple[float, float]]:
        """Convert frame-level decisions to time segments - OPTIMIZED"""
        # Find boundaries using numpy
        padded = np.concatenate([[False], speech_frames, [False]])
        diff = np.diff(padded.astype(int))
        
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]
        
        # Convert to time
        time_scale = hop_length / sr
        segments = []
        
        min_duration = self.config["min_segment_duration"]
        
        for start_idx, end_idx in zip(starts, ends):
            start_time = start_idx * time_scale
            end_time = end_idx * time_scale
            
            if end_time - start_time >= min_duration:
                segments.append((start_time, end_time))
        
        return segments

    def _post_process_segments_advanced(
        self, 
        segments: List[Tuple[float, float]], 
        duration: float
    ) -> List[Tuple[float, float]]:
        """Advanced post-processing with smart merging and splitting"""
        if not segments:
            logger.warning("⚠️ No segments to post-process")
            return []
        
        # Sort by start time
        segments = sorted(segments, key=lambda x: x[0])
        
        # Stage 1: Merge close segments
        merge_gap = self.config["merge_gap_threshold"]
        merged = [segments[0]]
        merge_count = 0
        
        for start, end in segments[1:]:
            last_start, last_end = merged[-1]
            
            if start - last_end < merge_gap:
                # Merge
                merged[-1] = (last_start, max(end, last_end))
                merge_count += 1
            else:
                merged.append((start, end))
        
        logger.debug(f"Merged {merge_count} close segments")
        
        # Stage 2: Split long segments
        max_duration = self.config["max_segment_duration"]
        split_segments = []
        split_count = 0
        
        for start, end in merged:
            segment_duration = end - start
            
            if segment_duration > max_duration:
                # Split into smaller segments
                num_splits = int(np.ceil(segment_duration / max_duration))
                split_duration = segment_duration / num_splits
                
                for i in range(num_splits):
                    split_start = start + i * split_duration
                    split_end = min(start + (i + 1) * split_duration, end)
                    split_segments.append((split_start, split_end))
                    split_count += 1
            else:
                split_segments.append((start, end))
        
        if split_count > 0:
            logger.debug(f"Split {split_count} long segments")
        
        # Stage 3: Filter by minimum duration and bounds
        min_duration = self.config["min_speech_duration"]
        filtered = []
        filtered_count = 0
        
        for start, end in split_segments:
            # Clamp to audio bounds
            start = max(0, start)
            end = min(duration, end)
            
            if end - start >= min_duration:
                filtered.append((start, end))
            else:
                filtered_count += 1
        
        if filtered_count > 0:
            logger.debug(f"Filtered {filtered_count} short segments")
        
        return filtered

    def _save_segments_parallel(
        self, 
        audio: np.ndarray, 
        sr: int, 
        segments: List[Tuple[float, float]], 
        out_path: Path
    ) -> Tuple[List[str], List[Dict]]:
        """Save audio segments in parallel - FASTER for many segments"""
        if not segments:
            return [], []
        
        # For small number of segments, process sequentially
        if len(segments) <= 5:
            return self._save_segments(audio, sr, segments, out_path)
        
        # Parallel processing for many segments
        segment_data = []
        for i, (start, end) in enumerate(segments):
            start_sample = max(0, int(start * sr))
            end_sample = min(len(audio), int(end * sr))
            segment_audio = audio[start_sample:end_sample]
            segment_file = out_path / f"segment_{i:03d}.wav"
            
            segment_data.append({
                "audio": segment_audio,
                "sr": sr,
                "file_path": str(segment_file),
                "start": start,
                "end": end,
                "index": i
            })
        
        # Write files in parallel
        def write_segment(data):
            sf.write(data["file_path"], data["audio"], data["sr"], subtype='PCM_16')
            return {
                "file": data["file_path"],
                "start_time": data["start"],
                "end_time": data["end"],
                "duration": data["end"] - data["start"],
                "segment_id": data["index"],
                "sample_rate": data["sr"],
                "samples": len(data["audio"])
            }
        
        # Execute in parallel
        results = list(self._executor.map(write_segment, segment_data))
        
        segment_files = [r["file"] for r in results]
        segment_info = results
        
        logger.info(f"💾 Saved {len(segment_files)} segments in parallel to {out_path}")
        
        return segment_files, segment_info

    def _save_segments(
        self, 
        audio: np.ndarray, 
        sr: int, 
        segments: List[Tuple[float, float]], 
        out_path: Path
    ) -> Tuple[List[str], List[Dict]]:
        """Save audio segments sequentially (for small number of segments)"""
        segment_files = []
        segment_info = []
        
        for i, (start, end) in enumerate(segments):
            start_sample = max(0, int(start * sr))
            end_sample = min(len(audio), int(end * sr))
            segment_audio = audio[start_sample:end_sample]
            
            segment_file = out_path / f"segment_{i:03d}.wav"
            sf.write(str(segment_file), segment_audio, sr, subtype='PCM_16')
            segment_files.append(str(segment_file))
            
            segment_info.append({
                "file": str(segment_file),
                "start_time": start,
                "end_time": end,
                "duration": end - start,
                "segment_id": i,
                "sample_rate": sr,
                "samples": len(segment_audio)
            })
        
        logger.info(f"💾 Saved {len(segment_files)} segments to {out_path}")
        return segment_files, segment_info

    def _simple_chunking_fallback(self, duration: float) -> List[Tuple[float, float]]:
        """Fallback to simple chunking when all VAD methods fail"""
        logger.warning("⚠️ Using simple chunking fallback")
        chunk_duration = self.config["chunk_duration"]
        segments = []
        
        for i in range(0, int(duration), int(chunk_duration)):
            start = float(i)
            end = min(float(i + chunk_duration), duration)
            if end - start >= 5:
                segments.append((start, end))
        
        logger.info(f"Created {len(segments)} chunks as fallback")
        return segments

    def _get_vad_method_name(self) -> str:
        """Get the name of the VAD method being used"""
        if self.use_advanced_vad:
            return "SpeechBrain VAD"
        elif self.webrtc_vad:
            return "WebRTC VAD"
        else:
            return "Hybrid Energy VAD"

    def _update_performance_stats(
        self, 
        duration: float, 
        speech_duration: float, 
        num_segments: int,
        processing_speed: float
    ) -> None:
        """Update performance statistics"""
        self._performance_stats["total_processed_duration"] += duration
        self._performance_stats["total_speech_duration"] += speech_duration
        self._performance_stats["total_segments"] += num_segments
        
        if self._performance_stats["total_processed_duration"] > 0:
            self._performance_stats["avg_speech_ratio"] = (
                self._performance_stats["total_speech_duration"] / 
                self._performance_stats["total_processed_duration"]
            )
        
        # Update average processing speed
        total = self._performance_stats["total_segments"]
        if total > 0:
            current_avg = self._performance_stats["avg_processing_speed"]
            self._performance_stats["avg_processing_speed"] = (
                (current_avg * (total - 1) + processing_speed) / total
            )

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get current performance statistics"""
        return self._performance_stats.copy()

    # Legacy method for backward compatibility
    def run_vad(self, input_path: str, out_dir: str, audio_id: int) -> dict:
        """Legacy method - redirects to run_intelligent_vad"""
        return self.run_intelligent_vad(input_path, out_dir, audio_id)
    
    def cleanup(self):
        """Cleanup resources"""
        if self._executor:
            self._executor.shutdown(wait=False)


# Create service class reference
VADService = IntelligentVADService
logger.info("✅ VAD service class initialized")
