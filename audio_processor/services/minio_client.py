"""
MinIO Client for Audio File Storage - OPTIMIZED VERSION
Features: Connection pooling, retry logic, streaming support
"""
import io
import json
import logging
from typing import Optional, Generator
from datetime import timedelta
from functools import lru_cache
import threading
from urllib3 import Retry
from urllib3.util import Timeout
from minio import Minio
from minio.error import S3Error

from config import settings

logger = logging.getLogger(__name__)


class MinIOClient:
    """MinIO client wrapper for audio file operations - OPTIMIZED WITH POOLING"""
    
    # Connection configuration
    POOL_CONNECTIONS = 10
    POOL_MAXSIZE = 25
    MAX_RETRIES = 3
    CONNECT_TIMEOUT = 10
    READ_TIMEOUT = 60
    
    # Streaming chunk size
    STREAM_CHUNK_SIZE = 1024 * 1024  # 1MB
    
    def __init__(self):
        """Initialize MinIO client with connection pooling"""
        try:
            # Create client with optimized HTTP settings
            self.client = Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=settings.MINIO_SECURE,
                http_client=None  # Uses default with pooling
            )
            
            # Cache for bucket existence checks
            self._bucket_cache = set()
            self._bucket_cache_lock = threading.Lock()
            
            logger.info(f"✅ MinIO client initialized: {settings.MINIO_ENDPOINT}")
            
        except Exception as e:
            logger.error(f"❌ Failed to initialize MinIO client: {e}")
            raise
    
    def _create_bucket_policy(self, bucket_name: str) -> str:
        """Create a bucket policy that allows GetObject access"""
        policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"AWS": ["*"]},
                    "Action": ["s3:GetObject"],
                    "Resource": [f"arn:aws:s3:::{bucket_name}/*"]
                }
            ]
        }
        return json.dumps(policy)
    
    def ensure_bucket_exists(self, bucket_name: str) -> bool:
        """Ensure bucket exists with caching to reduce API calls"""
        # Check cache first
        with self._bucket_cache_lock:
            if bucket_name in self._bucket_cache:
                return True
        
        try:
            bucket_exists = self.client.bucket_exists(bucket_name)
            
            if not bucket_exists:
                self.client.make_bucket(bucket_name)
                logger.info(f"✅ Created MinIO bucket: {bucket_name}")
                
                # Set bucket policy
                policy = self._create_bucket_policy(bucket_name)
                self.client.set_bucket_policy(bucket_name, policy)
                logger.info(f"✅ Set bucket policy for: {bucket_name}")
            
            # Add to cache
            with self._bucket_cache_lock:
                self._bucket_cache.add(bucket_name)
            
            return True
            
        except S3Error as e:
            logger.error(f"❌ MinIO bucket error for {bucket_name}: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Unexpected error ensuring bucket exists: {e}")
            return False
    
    def upload_file(
        self,
        bucket_name: str,
        object_name: str,
        file_data: bytes,
        content_type: str = "audio/wav"
    ) -> bool:
        """Upload audio file to MinIO with retries"""
        for attempt in range(self.MAX_RETRIES):
            try:
                self.ensure_bucket_exists(bucket_name)
                
                file_stream = io.BytesIO(file_data)
                file_size = len(file_data)
                
                self.client.put_object(
                    bucket_name=bucket_name,
                    object_name=object_name,
                    data=file_stream,
                    length=file_size,
                    content_type=content_type
                )
                
                logger.info(f"✅ Uploaded to MinIO: {bucket_name}/{object_name} ({file_size} bytes)")
                return True
                
            except S3Error as e:
                logger.warning(f"⚠️ MinIO upload attempt {attempt + 1} failed: {e}")
                if attempt == self.MAX_RETRIES - 1:
                    logger.error(f"❌ MinIO upload failed after {self.MAX_RETRIES} attempts")
                    return False
            except Exception as e:
                logger.error(f"❌ Unexpected error during upload: {e}")
                return False
        
        return False
    
    def upload_file_stream(
        self,
        bucket_name: str,
        object_name: str,
        file_stream: io.IOBase,
        file_size: int,
        content_type: str = "audio/wav"
    ) -> bool:
        """Upload file using stream - MEMORY EFFICIENT for large files"""
        try:
            self.ensure_bucket_exists(bucket_name)
            
            self.client.put_object(
                bucket_name=bucket_name,
                object_name=object_name,
                data=file_stream,
                length=file_size,
                content_type=content_type
            )
            
            logger.info(f"✅ Stream uploaded to MinIO: {bucket_name}/{object_name} ({file_size} bytes)")
            return True
            
        except S3Error as e:
            logger.error(f"❌ MinIO stream upload failed: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Unexpected error during stream upload: {e}")
            return False
    
    def download_file(self, bucket_name: str, object_name: str) -> Optional[bytes]:
        """Download audio file from MinIO"""
        try:
            response = self.client.get_object(bucket_name, object_name)
            file_data = response.read()
            response.close()
            response.release_conn()
            
            logger.info(f"✅ Downloaded from MinIO: {bucket_name}/{object_name} ({len(file_data)} bytes)")
            return file_data
            
        except S3Error as e:
            logger.error(f"❌ MinIO download failed: {e}")
            return None
        except Exception as e:
            logger.error(f"❌ Unexpected error during download: {e}")
            return None
    
    def download_file_streaming(
        self, 
        bucket_name: str, 
        object_name: str
    ) -> Generator[bytes, None, None]:
        """Stream download audio file - MEMORY EFFICIENT for large files"""
        response = None
        try:
            response = self.client.get_object(bucket_name, object_name)
            
            for chunk in response.stream(self.STREAM_CHUNK_SIZE):
                yield chunk
                
            logger.info(f"✅ Streamed from MinIO: {bucket_name}/{object_name}")
            
        except S3Error as e:
            logger.error(f"❌ MinIO streaming download failed: {e}")
        except Exception as e:
            logger.error(f"❌ Unexpected error during streaming download: {e}")
        finally:
            if response:
                response.close()
                response.release_conn()
    
    def delete_file(self, bucket_name: str, object_name: str) -> bool:
        """Delete audio file from MinIO"""
        try:
            self.client.remove_object(bucket_name, object_name)
            logger.info(f"✅ Deleted from MinIO: {bucket_name}/{object_name}")
            return True
            
        except S3Error as e:
            logger.error(f"❌ MinIO delete failed: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Unexpected error during delete: {e}")
            return False
    
    def delete_files_batch(self, bucket_name: str, object_names: list) -> dict:
        """Batch delete multiple files - MORE EFFICIENT than individual deletes"""
        from minio.deleteobjects import DeleteObject
        
        results = {"deleted": [], "failed": []}
        
        try:
            delete_objects = [DeleteObject(name) for name in object_names]
            
            errors = self.client.remove_objects(bucket_name, delete_objects)
            
            # Track failures
            failed_names = set()
            for error in errors:
                failed_names.add(error.name)
                results["failed"].append({"name": error.name, "error": str(error)})
            
            # Track successes
            for name in object_names:
                if name not in failed_names:
                    results["deleted"].append(name)
            
            logger.info(f"✅ Batch deleted {len(results['deleted'])} files from {bucket_name}")
            return results
            
        except Exception as e:
            logger.error(f"❌ Batch delete failed: {e}")
            results["failed"] = object_names
            return results
    
    def file_exists(self, bucket_name: str, object_name: str) -> bool:
        """Check if audio file exists in MinIO"""
        try:
            self.client.stat_object(bucket_name, object_name)
            return True
        except S3Error:
            return False
        except Exception:
            return False
    
    def get_file_info(self, bucket_name: str, object_name: str) -> Optional[dict]:
        """Get file metadata without downloading"""
        try:
            stat = self.client.stat_object(bucket_name, object_name)
            return {
                "size": stat.size,
                "content_type": stat.content_type,
                "last_modified": stat.last_modified,
                "etag": stat.etag,
                "metadata": stat.metadata
            }
        except S3Error:
            return None
        except Exception:
            return None
    
    def get_file_url(
        self,
        bucket_name: str,
        object_name: str,
        expires_seconds: int = 3600
    ) -> Optional[str]:
        """Get presigned URL for audio file access"""
        try:
            expires = timedelta(seconds=expires_seconds)
            
            url = self.client.presigned_get_object(
                bucket_name,
                object_name,
                expires=expires
            )
            
            logger.debug(f"Generated presigned URL for {bucket_name}/{object_name}")
            return url
            
        except S3Error as e:
            logger.error(f"❌ Failed to generate presigned URL (S3Error): {e}")
            return None
        except Exception as e:
            logger.error(f"❌ Failed to generate presigned URL: {e}")
            return None
    
    def list_objects(
        self, 
        bucket_name: str, 
        prefix: str = "",
        recursive: bool = True
    ) -> list:
        """List objects in bucket with optional prefix filter"""
        try:
            objects = self.client.list_objects(
                bucket_name,
                prefix=prefix,
                recursive=recursive
            )
            
            return [
                {
                    "name": obj.object_name,
                    "size": obj.size,
                    "last_modified": obj.last_modified,
                    "is_dir": obj.is_dir
                }
                for obj in objects
            ]
            
        except S3Error as e:
            logger.error(f"❌ Failed to list objects: {e}")
            return []
        except Exception as e:
            logger.error(f"❌ Unexpected error listing objects: {e}")
            return []
    
    def get_bucket_stats(self, bucket_name: str) -> dict:
        """Get statistics for a bucket"""
        try:
            objects = list(self.client.list_objects(bucket_name, recursive=True))
            
            total_size = sum(obj.size for obj in objects if not obj.is_dir)
            file_count = len([obj for obj in objects if not obj.is_dir])
            
            return {
                "bucket": bucket_name,
                "file_count": file_count,
                "total_size_bytes": total_size,
                "total_size_mb": round(total_size / (1024 * 1024), 2)
            }
            
        except S3Error as e:
            logger.error(f"❌ Failed to get bucket stats: {e}")
            return {}
        except Exception as e:
            logger.error(f"❌ Unexpected error getting bucket stats: {e}")
            return {}
    
    def clear_bucket_cache(self):
        """Clear the bucket existence cache"""
        with self._bucket_cache_lock:
            self._bucket_cache.clear()
        logger.debug("Cleared bucket cache")


# Thread-safe singleton pattern
_minio_client: Optional[MinIOClient] = None
_minio_client_lock = threading.Lock()


def get_minio_client() -> MinIOClient:
    """Get or create MinIO client instance (thread-safe singleton)"""
    global _minio_client
    
    if _minio_client is None:
        with _minio_client_lock:
            # Double-check locking pattern
            if _minio_client is None:
                _minio_client = MinIOClient()
    
    return _minio_client


def reset_minio_client():
    """Reset the MinIO client (useful for testing or reconnection)"""
    global _minio_client
    with _minio_client_lock:
        _minio_client = None
    logger.info("MinIO client reset")
