"""
MinIO Client for File Storage
Handles file upload, download, and management in MinIO
"""
import io
import json
import logging
from typing import Optional, BinaryIO
from datetime import timedelta
from minio import Minio
from minio.error import S3Error

from config import settings

logger = logging.getLogger(__name__)

class MinIOClient:
    """MinIO client wrapper for file operations"""
    
    def __init__(self):
        """Initialize MinIO client"""
        try:
            self.client = Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=settings.MINIO_SECURE
            )
            logger.info(f"✅ MinIO client initialized: {settings.MINIO_ENDPOINT}")
        except Exception as e:
            logger.error(f"❌ Failed to initialize MinIO client: {e}")
            raise
    
    def _create_bucket_policy(self, bucket_name: str) -> str:
        """
        Create a bucket policy that allows GetObject access
        
        Args:
            bucket_name: Name of the bucket
            
        Returns:
            JSON string of the policy
        """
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
        """
        Ensure bucket exists, create if not, and set policy
        
        Args:
            bucket_name: Name of the bucket
            
        Returns:
            True if bucket exists or was created
        """
        try:
            bucket_exists = self.client.bucket_exists(bucket_name)
            
            if not bucket_exists:
                # Create bucket
                self.client.make_bucket(bucket_name)
                logger.info(f"✅ Created MinIO bucket: {bucket_name}")
                
                # Set bucket policy to allow downloads
                policy = self._create_bucket_policy(bucket_name)
                self.client.set_bucket_policy(bucket_name, policy)
                logger.info(f"✅ Set bucket policy for: {bucket_name}")
            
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
        content_type: str = "application/pdf"
    ) -> bool:
        """
        Upload file to MinIO
        
        Args:
            bucket_name: Target bucket
            object_name: Object path in bucket (e.g., "pdf/file.pdf")
            file_data: File content as bytes
            content_type: MIME type of the file
            
        Returns:
            True if upload successful
        """
        try:
            # Ensure bucket exists with proper policy
            self.ensure_bucket_exists(bucket_name)
            
            # Upload file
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
            logger.error(f"❌ MinIO upload failed: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ Unexpected error during upload: {e}")
            return False
    
    def download_file(self, bucket_name: str, object_name: str) -> Optional[bytes]:
        """
        Download file from MinIO
        
        Args:
            bucket_name: Source bucket
            object_name: Object path in bucket
            
        Returns:
            File content as bytes, or None if failed
        """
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
    
    def delete_file(self, bucket_name: str, object_name: str) -> bool:
        """
        Delete file from MinIO
        
        Args:
            bucket_name: Source bucket
            object_name: Object path in bucket
            
        Returns:
            True if deletion successful
        """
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
    
    def file_exists(self, bucket_name: str, object_name: str) -> bool:
        """
        Check if file exists in MinIO
        
        Args:
            bucket_name: Source bucket
            object_name: Object path in bucket
            
        Returns:
            True if file exists
        """
        try:
            self.client.stat_object(bucket_name, object_name)
            return True
        except S3Error:
            return False
        except Exception:
            return False
    
    def get_file_url(
        self,
        bucket_name: str,
        object_name: str,
        expires_seconds: int = 3600
    ) -> Optional[str]:
        """
        Get presigned URL for file access
        
        Args:
            bucket_name: Source bucket
            object_name: Object path in bucket
            expires_seconds: URL expiration time in seconds
            
        Returns:
            Presigned URL or None if failed
        """
        try:
            # Convert seconds to timedelta (required by newer MinIO versions)
            expires = timedelta(seconds=expires_seconds)
            
            url = self.client.presigned_get_object(
                bucket_name,
                object_name,
                expires=expires
            )
            
            logger.info(f"✅ Generated presigned URL for {bucket_name}/{object_name}")
            return url
            
        except S3Error as e:
            logger.error(f"❌ Failed to generate presigned URL (S3Error): {e}")
            return None
        except Exception as e:
            logger.error(f"❌ Failed to generate presigned URL: {e}")
            return None

# Global MinIO client instance
_minio_client: Optional[MinIOClient] = None

def get_minio_client() -> MinIOClient:
    """
    Get or create MinIO client instance
    
    Returns:
        MinIOClient instance
    """
    global _minio_client
    if _minio_client is None:
        _minio_client = MinIOClient()
    return _minio_client
