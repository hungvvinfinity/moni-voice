import os
import logging
import asyncio
from typing import Optional, Tuple
from minio import Minio
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class MinioHandler:
    """Handle MinIO operations for file upload/download"""
    
    def __init__(self):
    
        self.endpoint = os.getenv('MINIO_ENDPOINT', 'minios3.infinitydashboard.info')
        self.access_key = os.getenv('MINIO_ACCESS_KEY', 'BKGwP6KOJijG3GNIuyUf')
        self.secret_key = os.getenv('MINIO_SECRET_KEY', 'o0rsv0oyMICLRucJ63PegobIi1ZysT1tlvJRcb2v')
        self.bucket_name = os.getenv('MINIO_BUCKET_NAME', 'ai-inhouse')
        self.secure = os.getenv('MINIO_SECURE', 'true').lower() == 'true'
        self.client = self._init_client()
    
    def _init_client(self) -> Optional[Minio]:
        """Initialize MinIO client"""
        if not (self.access_key and self.secret_key):
            logger.info("MinIO disabled - no credentials")
            return None
        
        try:
            client = Minio(
                self.endpoint,
                self.access_key,
                self.secret_key,
                secure=self.secure
            )
            
            # Ensure bucket exists
            if not client.bucket_exists(self.bucket_name):
                client.make_bucket(self.bucket_name)
            
            logger.info(f"MinIO initialized - bucket: {self.bucket_name}")
            return client
            
        except Exception as e:
            llogger.error(f"MinIO init failed: {e}")
            return None
    
    def upload(self, filepath: str, request_id: str, folder: str = "tts_results", filename: Optional[str] = None) -> Tuple[str, bool]:
        """Upload file to MinIO
        
        Returns:
            Tuple[str, bool]: (url, success)
        """
        if not self.client:
            logger.warning("MinIO client not available")
            return "", False
        
        try:
            ext = os.path.splitext(filepath)[1]
            name = filename if filename else request_id
            object_name = f"{folder}/{name}{ext}"
            
            # Upload file
            with open(filepath, 'rb') as f:
                self.client.put_object(
                    self.bucket_name,
                    object_name,
                    f,
                    os.stat(filepath).st_size,
                    content_type=self._get_content_type(ext)
                )
            
            # Generate URL
            url = f"https://{self.endpoint}/{self.bucket_name}/{object_name}"
            logger.info(f"Uploaded to MinIO: {url}")
            return url, True
            
        except Exception as e:
            logger.error(f"MinIO upload failed: {e}")
            return "", False

    def get_predicted_url(self, request_id: str, folder: str = "tts_results", ext: str = ".m4a", filename: Optional[str] = None) -> str:
        """Predict the MinIO URL without uploading"""
        name = filename if filename else request_id
        object_name = f"{folder}/{name}{ext}"
        return f"https://{self.endpoint}/{self.bucket_name}/{object_name}"
    
    async def upload_async(self, filepath: str, request_id: str, folder: str = "tts_results", filename: Optional[str] = None) -> Tuple[str, bool]:
        """Async wrapper for upload method
        
        Returns:
            Tuple[str, bool]: (url, success)
        """
        return await asyncio.to_thread(self.upload, filepath, request_id, folder, filename)
        
    def object_exists(self, object_name: str) -> bool:
        """Check if an object exists on MinIO"""
        if not self.client: return False
        try:
            from minio.error import S3Error
            self.client.stat_object(self.bucket_name, object_name)
            return True
        except Exception as e:
            # S3Error doesn't always have .code, we handle generally
            if "NoSuchKey" in str(e) or "Not Found" in str(e):
                return False
            logger.error(f"MinIO check error: {e}")
            return False
            
    async def object_exists_async(self, object_name: str) -> bool:
        return await asyncio.to_thread(self.object_exists, object_name)
    
    def _get_content_type(self, ext: str) -> str:
        """Get content type for file extension"""
        content_types = {
            '.aac': 'audio/aac',
            '.m4a': 'audio/mp4',
            '.mp4': 'audio/mp4',
            '.wav': 'audio/wav',
            '.mp3': 'audio/mpeg',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg', 
            '.png': 'image/png',
            '.webp': 'image/webp',
            '.gif': 'image/gif'
        }
        return content_types.get(ext.lower(), 'application/octet-stream')
    
    def is_available(self) -> bool:
        """Check if MinIO is available"""
        return self.client is not None

    def list_objects(self, prefix: str) -> list:
        """List all objects with a given prefix, returns a list of object names."""
        if not self.client: return []
        try:
            objects = self.client.list_objects(self.bucket_name, prefix=prefix, recursive=True)
            return [obj.object_name for obj in objects]
        except Exception as e:
            logger.error(f"MinIO list_objects failed: {e}")
            return []

    async def list_objects_async(self, prefix: str) -> list:
        return await asyncio.to_thread(self.list_objects, prefix)

    def download_object(self, object_name: str) -> Optional[bytes]:
        """Download an object's content as bytes."""
        if not self.client: return None
        try:
            response = self.client.get_object(self.bucket_name, object_name)
            try:
                return response.read()
            finally:
                response.close()
                response.release_conn()
        except Exception as e:
            logger.error(f"MinIO download_object failed for {object_name}: {e}")
            return None

    async def download_object_async(self, object_name: str) -> Optional[bytes]:
        return await asyncio.to_thread(self.download_object, object_name)
