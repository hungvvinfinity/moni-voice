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
    
    def upload(self, filepath: str, request_id: str, folder: str = "tts_results") -> Tuple[str, bool]:
        """Upload file to MinIO
        
        Returns:
            Tuple[str, bool]: (url, success)
        """
        if not self.client:
            logger.warning("MinIO client not available")
            return "", False
        
        try:
            ext = os.path.splitext(filepath)[1]
            object_name = f"{folder}/{request_id}{ext}"
            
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
    
    async def upload_async(self, filepath: str, request_id: str, folder: str = "tts_results") -> Tuple[str, bool]:
        """Async wrapper for upload method
        
        Returns:
            Tuple[str, bool]: (url, success)
        """
        return await asyncio.to_thread(self.upload, filepath, request_id, folder)
    
    def _get_content_type(self, ext: str) -> str:
        """Get content type for file extension"""
        content_types = {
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
