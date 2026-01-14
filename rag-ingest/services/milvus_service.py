"""
Milvus Service - Multi-modal RAG with spatial linking
Final version: Supports 'chunk_id', 'id', and 'chunk_index' keys
"""
from pymilvus import Collection, CollectionSchema, FieldSchema, DataType, utility, connections
from typing import List, Dict, Optional
import logging
from config import settings

logger = logging.getLogger(__name__)


class MilvusService:
    """
    Multi-modal Milvus service with per-course collections
    Supports: Text chunks, Full page images (ColPali), Extracted figures (SigLIP)
    """
    
    METRIC_TYPE = "COSINE"
    TEXT_DIM = settings.TEXT_EMBEDDING_DIM  # 1024 for mxbai-embed-large
    COLPALI_DIM = settings.COLPALI_EMBEDDING_DIM  # 128
    SIGLIP_DIM = settings.SIGLIP_EMBEDDING_DIM  # 768
    
    def __init__(self):
        try:
            connections.connect("default", host="localhost", port="19530")
            logger.info("✅ Connected to Milvus")
        except Exception as e:
            logger.error(f"❌ Failed to connect to Milvus: {e}")
            raise
    
    def get_collection_name(self, course_id: int) -> str:
        """Get collection name for a course"""
        return f"course_{course_id}_chunks"
    
    def _create_schema(self) -> CollectionSchema:
        """Create multi-modal schema with spatial linking support"""
        fields = [
            # Primary key
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            
            # Basic metadata
            FieldSchema(name="course_id", dtype=DataType.INT64),
            FieldSchema(name="file_id", dtype=DataType.INT64),
            FieldSchema(name="chunk_type", dtype=DataType.VARCHAR, max_length=50),  # 'pdf_text', 'transcription', 'full_page_image', 'extracted_image'
            FieldSchema(name="chunk_id", dtype=DataType.INT64),  # ID in PostgreSQL
            
            # Text content
            FieldSchema(name="chunk_text", dtype=DataType.VARCHAR, max_length=32768),
            
            # Page information
            FieldSchema(name="page_number", dtype=DataType.INT64),
            
            # ✨ SPATIAL LINKING: Associated images/chunks
            FieldSchema(name="has_images", dtype=DataType.BOOL),  # Does this chunk have associated images?
            FieldSchema(name="image_ids", dtype=DataType.VARCHAR, max_length=1000),  # Comma-separated image IDs (e.g., "123,456,789")
            
            # Image-specific metadata
            FieldSchema(name="minio_path", dtype=DataType.VARCHAR, max_length=500),
            FieldSchema(name="image_type", dtype=DataType.VARCHAR, max_length=50),  # 'full_page', 'extracted_figure', 'N/A'
            
            # ✨ TEXT EMBEDDING (mxbai-embed-large: 1024 dims)
            FieldSchema(name="text_embedding", dtype=DataType.FLOAT_VECTOR, dim=self.TEXT_DIM),
            
            # ✨ IMAGE EMBEDDINGS
            # ColPali for full page screenshots (128 dims)
            FieldSchema(name="colpali_embedding", dtype=DataType.FLOAT_VECTOR, dim=self.COLPALI_DIM),
            
            # SigLIP for extracted figures (768 dims)
            FieldSchema(name="siglip_embedding", dtype=DataType.FLOAT_VECTOR, dim=self.SIGLIP_DIM),
        ]
        
        return CollectionSchema(fields, "Multi-modal RAG with spatial image-text linking")
    
    def init_collection(self, course_id: int) -> Collection:
        """Initialize or load collection for a course"""
        collection_name = self.get_collection_name(course_id)
        
        if utility.has_collection(collection_name):
            collection = Collection(collection_name)
            collection.load()
            logger.info(f"✅ Loaded existing collection: {collection_name}")
            return collection
        
        # Create new collection
        schema = self._create_schema()
        collection = Collection(collection_name, schema)
        
        # Create indexes for all embedding types
        index_params_text = {
            "index_type": "HNSW",
            "metric_type": self.METRIC_TYPE,
            "params": {"M": 16, "efConstruction": 200}
        }
        
        index_params_image = {
            "index_type": "HNSW",
            "metric_type": self.METRIC_TYPE,
            "params": {"M": 24, "efConstruction": 300}  # Higher for images
        }
        
        # Create indexes
        collection.create_index("text_embedding", index_params_text)
        collection.create_index("colpali_embedding", index_params_image)
        collection.create_index("siglip_embedding", index_params_image)
        
        collection.load()
        logger.info(f"✅ Created new multi-modal collection: {collection_name}")
        return collection
    
    def insert_text_chunks(self, course_id: int, data: List[Dict]) -> int:
        """
        Insert text chunks with spatial linking metadata
        
        Expected data format:
        {
            'chunk_id': int,  # OR 'id': int, OR 'chunk_index': int (supports all three)
            'file_id': int,
            'chunk_text': str,
            'page_number': int,
            'chunk_type': str,  # 'pdf_text' or 'transcription'
            'text_embedding': List[float],
            'has_images': bool,
            'image_ids': str  # Comma-separated IDs
        }
        """
        if not data:
            return 0
        
        collection = self.init_collection(course_id)
        
        # Prepare data
        course_ids = []
        file_ids = []
        chunk_types = []
        chunk_ids = []
        chunk_texts = []
        page_numbers = []
        has_images_list = []
        image_ids_list = []
        minio_paths = []
        image_types = []
        text_embeddings = []
        colpali_embeddings = []
        siglip_embeddings = []
        
        # Zero vectors for unused embeddings
        zero_colpali = [0.0] * self.COLPALI_DIM
        zero_siglip = [0.0] * self.SIGLIP_DIM
        
        for item in data:
            course_ids.append(course_id)
            file_ids.append(item['file_id'])
            chunk_types.append(item.get('chunk_type', 'pdf_text'))
            
            # ✅ FIX: Support 'chunk_id', 'id', and 'chunk_index' keys
            chunk_id = item.get('chunk_id') or item.get('id') or item.get('chunk_index')
            if chunk_id is None:
                logger.error(f"❌ Missing 'chunk_id', 'id', or 'chunk_index' in item. Available keys: {list(item.keys())}")
                raise KeyError("Missing 'chunk_id', 'id', or 'chunk_index' field in data")
            chunk_ids.append(chunk_id)
            
            chunk_texts.append(item['chunk_text'][:32000])  # Truncate if needed
            page_numbers.append(item.get('page_number', 0))
            has_images_list.append(item.get('has_images', False))
            image_ids_list.append(item.get('image_ids', ''))
            minio_paths.append('')  # Text chunks don't have MinIO paths
            image_types.append('N/A')  # Not an image
            text_embeddings.append(item['text_embedding'])
            colpali_embeddings.append(zero_colpali)
            siglip_embeddings.append(zero_siglip)
        
        # Insert (order must match schema without auto_id fields)
        insert_data = [
            course_ids,
            file_ids,
            chunk_types,
            chunk_ids,
            chunk_texts,
            page_numbers,
            has_images_list,
            image_ids_list,
            minio_paths,
            image_types,
            text_embeddings,
            colpali_embeddings,
            siglip_embeddings,
        ]
        
        try:
            result = collection.insert(insert_data)
            collection.flush()
            logger.info(f"✅ Inserted {len(data)} text chunks to {collection.name}")
            return len(data)
        except Exception as e:
            logger.error(f"❌ Failed to insert text chunks: {e}")
            raise
    
    def insert_image_vectors(
        self,
        course_id: int,
        data: List[Dict],
        embedding_type: str = 'colpali'
    ) -> int:
        """
        Insert image vectors (ColPali for full pages, SigLIP for extracted figures)
        
        Expected data format:
        {
            'chunk_id': int,  # OR 'id': int, OR 'chunk_index': int (supports all three)
            'file_id': int,
            'page_number': int,
            'minio_path': str,
            'image_type': str,  # 'full_page' or 'extracted_figure'
            'colpali_embedding': List[float]  # OR
            'siglip_embedding': List[float]
        }
        """
        if not data:
            return 0
        
        collection = self.init_collection(course_id)
        
        # Prepare data
        course_ids = []
        file_ids = []
        chunk_types = []
        chunk_ids = []
        chunk_texts = []
        page_numbers = []
        has_images_list = []
        image_ids_list = []
        minio_paths = []
        image_types = []
        text_embeddings = []
        colpali_embeddings = []
        siglip_embeddings = []
        
        # Zero vectors
        zero_text = [0.0] * self.TEXT_DIM
        zero_colpali = [0.0] * self.COLPALI_DIM
        zero_siglip = [0.0] * self.SIGLIP_DIM
        
        for item in data:
            course_ids.append(course_id)
            file_ids.append(item['file_id'])
            chunk_types.append('full_page_image' if embedding_type == 'colpali' else 'extracted_image')
            
            # ✅ FIX: Support 'chunk_id', 'id', and 'chunk_index' keys
            chunk_id = item.get('chunk_id') or item.get('id') or item.get('chunk_index')
            if chunk_id is None:
                logger.error(f"❌ Missing 'chunk_id', 'id', or 'chunk_index' in item. Available keys: {list(item.keys())}")
                raise KeyError("Missing 'chunk_id', 'id', or 'chunk_index' field in data")
            chunk_ids.append(chunk_id)
            
            chunk_texts.append(item.get('chunk_text', '')[:32000])
            page_numbers.append(item.get('page_number', 0))
            has_images_list.append(False)  # Images don't have associated images
            image_ids_list.append('')
            minio_paths.append(item.get('minio_path', ''))
            image_types.append(item.get('image_type', 'full_page'))
            text_embeddings.append(zero_text)
            
            if embedding_type == 'colpali':
                colpali_embeddings.append(item.get('colpali_embedding', zero_colpali))
                siglip_embeddings.append(zero_siglip)
            else:  # siglip
                colpali_embeddings.append(zero_colpali)
                siglip_embeddings.append(item.get('siglip_embedding', zero_siglip))
        
        # Insert (order must match schema)
        insert_data = [
            course_ids,
            file_ids,
            chunk_types,
            chunk_ids,
            chunk_texts,
            page_numbers,
            has_images_list,
            image_ids_list,
            minio_paths,
            image_types,
            text_embeddings,
            colpali_embeddings,
            siglip_embeddings,
        ]
        
        try:
            result = collection.insert(insert_data)
            collection.flush()
            logger.info(f"✅ Inserted {len(data)} {embedding_type} image vectors to {collection.name}")
            return len(data)
        except Exception as e:
            logger.error(f"❌ Failed to insert image vectors: {e}")
            raise
    
    def search_text(
        self,
        course_id: int,
        query_embedding: List[float],
        top_k: int = 5,
        filter_expr: Optional[str] = None
    ) -> List[Dict]:
        """Search for similar text chunks"""
        collection = self.init_collection(course_id)
        
        search_params = {"metric_type": self.METRIC_TYPE, "params": {"ef": 64}}
        
        results = collection.search(
            data=[query_embedding],
            anns_field="text_embedding",
            param=search_params,
            limit=top_k,
            expr=filter_expr,
            output_fields=["chunk_id", "chunk_text", "page_number", "has_images", "image_ids", "file_id"]
        )
        
        return [
            {
                "chunk_id": hit.entity.get("chunk_id"),
                "chunk_text": hit.entity.get("chunk_text"),
                "page_number": hit.entity.get("page_number"),
                "has_images": hit.entity.get("has_images"),
                "image_ids": hit.entity.get("image_ids"),
                "file_id": hit.entity.get("file_id"),
                "score": hit.distance
            }
            for hit in results[0]
        ]
    
    def search_images_colpali(
        self,
        course_id: int,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[Dict]:
        """Search for similar full page images using ColPali"""
        collection = self.init_collection(course_id)
        
        search_params = {"metric_type": self.METRIC_TYPE, "params": {"ef": 64}}
        
        results = collection.search(
            data=[query_embedding],
            anns_field="colpali_embedding",
            param=search_params,
            limit=top_k,
            expr="chunk_type == 'full_page_image'",
            output_fields=["chunk_id", "page_number", "minio_path", "file_id"]
        )
        
        return [
            {
                "image_id": hit.entity.get("chunk_id"),
                "page_number": hit.entity.get("page_number"),
                "minio_path": hit.entity.get("minio_path"),
                "file_id": hit.entity.get("file_id"),
                "score": hit.distance
            }
            for hit in results[0]
        ]
    
    def search_images_siglip(
        self,
        course_id: int,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[Dict]:
        """Search for similar extracted figures using SigLIP"""
        collection = self.init_collection(course_id)
        
        search_params = {"metric_type": self.METRIC_TYPE, "params": {"ef": 64}}
        
        results = collection.search(
            data=[query_embedding],
            anns_field="siglip_embedding",
            param=search_params,
            limit=top_k,
            expr="chunk_type == 'extracted_image'",
            output_fields=["chunk_id", "page_number", "minio_path", "file_id", "chunk_text"]
        )
        
        return [
            {
                "image_id": hit.entity.get("chunk_id"),
                "page_number": hit.entity.get("page_number"),
                "minio_path": hit.entity.get("minio_path"),
                "file_id": hit.entity.get("file_id"),
                "caption": hit.entity.get("chunk_text"),
                "score": hit.distance
            }
            for hit in results[0]
        ]
    
    def delete_course_data(self, course_id: int) -> bool:
        """Delete all data for a course"""
        collection_name = self.get_collection_name(course_id)
        
        try:
            if utility.has_collection(collection_name):
                utility.drop_collection(collection_name)
                logger.info(f"✅ Deleted collection: {collection_name}")
                return True
            else:
                logger.warning(f"⚠️ Collection not found: {collection_name}")
                return False
        except Exception as e:
            logger.error(f"❌ Failed to delete collection: {e}")
            return False
