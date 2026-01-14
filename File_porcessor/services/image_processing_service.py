"""
Image Processing Service - Dual-Track with Spatial Information
A. Full Page Screenshots (ColPali)
B. Extracted Figures (SigLIP)
✨ NEW: Precise bounding box extraction for spatial linking
"""
import io
import logging
import re
from typing import Dict, List, Optional, Tuple
from pathlib import Path


import fitz  # PyMuPDF
from PIL import Image
import numpy as np


from services.minio_client import get_minio_client


logger = logging.getLogger(__name__)



class ImageProcessingService:
    """Process PDF images: full pages + extracted figures with spatial information"""
    
    def __init__(self):
        self.minio_client = get_minio_client()
        logger.info("✅ ImageProcessingService initialized")
    
    async def generate_page_screenshots(
        self, 
        pdf_bytes: bytes, 
        dpi: int = 150
    ) -> List[Dict]:
        """
        Generate full-page screenshots for ColPali embedding
        
        Args:
            pdf_bytes: PDF content
            dpi: Resolution (150-200 optimal)
        
        Returns:
            [
                {
                    'page_num': int,
                    'image': PIL.Image,
                    'width': int,
                    'height': int,
                    'file_size': int,
                    'bbox': Dict  # ✨ NEW: Full page bbox
                }
            ]
        """
        images = []
        
        try:
            pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
            page_count = pdf_document.page_count
            
            for page_num in range(page_count):
                page = pdf_document[page_num]
                
                # Get page dimensions
                page_rect = page.rect
                page_width = page_rect.width
                page_height = page_rect.height
                
                # Render page to image
                mat = fitz.Matrix(dpi / 72, dpi / 72)  # Scale to DPI
                pix = page.get_pixmap(matrix=mat)
                
                # Convert to PIL Image
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                
                # Resize if too large (max 2000px width for efficiency)
                max_width = 2000
                if img.width > max_width:
                    ratio = max_width / img.width
                    new_height = int(img.height * ratio)
                    img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
                
                # Get size
                img_bytes = io.BytesIO()
                img.save(img_bytes, format='PNG', optimize=True)
                file_size = len(img_bytes.getvalue())
                
                # ✨ NEW: Full page bounding box
                bbox = {
                    "x0": 0.0,
                    "y0": 0.0,
                    "x1": float(page_width),
                    "y1": float(page_height),
                    "page": page_num + 1
                }
                
                images.append({
                    'page_num': page_num + 1,
                    'image': img,
                    'width': img.width,
                    'height': img.height,
                    'file_size': file_size,
                    'format': 'PNG',
                    'bbox': bbox  # ✨ NEW
                })
            
            pdf_document.close()
            logger.info(f"✅ Generated {len(images)} page screenshots with bounding boxes")
            
        except Exception as e:
            logger.error(f"❌ Failed to generate page screenshots: {e}")
            raise
        
        return images
    
    async def extract_embedded_images(self, pdf_bytes: bytes) -> List[Dict]:
        """
        Extract embedded figures/diagrams from PDF WITH precise bounding boxes
        
        Returns:
            [
                {
                    'page_num': int,
                    'image_index': int,
                    'image': PIL.Image,
                    'bbox': Dict,  # ✨ ENHANCED: Now a proper dict with x0, y0, x1, y1, page
                    'size': (width, height),
                    'format': 'PNG/JPEG'
                }
            ]
        """
        images = []
        
        try:
            pdf_document = fitz.open(stream=pdf_bytes, filetype="pdf")
            
            for page_num in range(pdf_document.page_count):
                page = pdf_document[page_num]
                
                # ✨ NEW: Get page dimensions
                page_rect = page.rect
                page_width = page_rect.width
                page_height = page_rect.height
                
                image_list = page.get_images(full=True)
                
                for img_index, img_info in enumerate(image_list):
                    try:
                        xref = img_info[0]
                        base_image = pdf_document.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # Convert to PIL Image
                        img = Image.open(io.BytesIO(image_bytes))
                        
                        # Convert to RGB if needed
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                        
                        # Filter by size (min 100x100 pixels, min 2KB)
                        if img.width < 100 or img.height < 100:
                            continue
                        
                        # Check file size
                        img_bytes = io.BytesIO()
                        img.save(img_bytes, format='PNG')
                        file_size = len(img_bytes.getvalue())
                        
                        if file_size < 2000:  # Skip very small images (likely logos)
                            continue
                        
                        # ✨ NEW: Get precise bounding box
                        bbox = self._get_image_bbox(page, xref, page_width, page_height, page_num)
                        
                        images.append({
                            'page_num': page_num + 1,
                            'image_index': img_index,
                            'image': img,
                            'bbox': bbox,  # ✨ ENHANCED: Now has actual coordinates
                            'size': (img.width, img.height),
                            'format': image_ext.upper(),
                            'file_size': file_size
                        })
                    
                    except Exception as e:
                        logger.warning(f"⚠️ Failed to extract image {img_index} from page {page_num + 1}: {e}")
                        continue
            
            pdf_document.close()
            logger.info(f"✅ Extracted {len(images)} embedded images with bounding boxes")
            
        except Exception as e:
            logger.error(f"❌ Failed to extract embedded images: {e}")
            raise
        
        return images
    
    def _get_image_bbox(
        self, 
        page, 
        xref: int, 
        page_width: float, 
        page_height: float,
        page_num: int
    ) -> Dict:
        """
        ✨ NEW: Get precise bounding box for an image on a page
        
        Uses multiple methods to find the most accurate position
        
        Returns:
            {"x0": float, "y0": float, "x1": float, "y1": float, "page": int}
        """
        try:
            # Method 1: Try get_image_info with xrefs (most accurate)
            image_list = page.get_image_info(xrefs=True)
            
            for img_info in image_list:
                if img_info.get("xref") == xref:
                    bbox = img_info.get("bbox")
                    if bbox:
                        return {
                            "x0": round(float(bbox[0]), 2),
                            "y0": round(float(bbox[1]), 2),
                            "x1": round(float(bbox[2]), 2),
                            "y1": round(float(bbox[3]), 2),
                            "page": page_num + 1
                        }
            
            # Method 2: Search in text blocks for image references
            blocks = page.get_text("dict")["blocks"]
            for block in blocks:
                if block.get("type") == 1:  # Image block
                    block_xref = block.get("number") or block.get("xref")
                    if block_xref == xref:
                        bbox = block.get("bbox")
                        if bbox:
                            return {
                                "x0": round(float(bbox[0]), 2),
                                "y0": round(float(bbox[1]), 2),
                                "x1": round(float(bbox[2]), 2),
                                "y1": round(float(bbox[3]), 2),
                                "page": page_num + 1
                            }
            
            # Method 3: Ultimate fallback - return page bounds
            logger.warning(f"⚠️ Could not find precise bbox for xref {xref} on page {page_num + 1}, using page bounds")
            return {
                "x0": 0.0,
                "y0": 0.0,
                "x1": round(float(page_width), 2),
                "y1": round(float(page_height), 2),
                "page": page_num + 1
            }
        
        except Exception as e:
            logger.warning(f"⚠️ Failed to get image bbox for xref {xref}: {e}")
            return {
                "x0": 0.0,
                "y0": 0.0,
                "x1": round(float(page_width), 2),
                "y1": round(float(page_height), 2),
                "page": page_num + 1
            }
    
    async def extract_image_context(
        self,
        full_text: str,
        page_text: str,
        image_bbox: Dict,  # ✨ CHANGED: Now expects Dict instead of List
        page_num: int
    ) -> Dict:
        """
        Extract comprehensive textual context for an image
        
        Returns:
            {
                'figure_label': str,
                'caption': str,
                'surrounding_text': str,
                'references': List[str]
            }
        """
        context = {
            'figure_label': None,
            'caption': '',
            'surrounding_text': '',
            'references': []
        }
        
        try:
            # Enhanced figure label detection
            figure_patterns = [
                r'شكل\s+(\d+)',
                r'الشكل\s+(\d+)',
                r'Figure\s+(\d+)',
                r'Fig\.\s*(\d+)',
                r'الصورة\s+(\d+)',
                r'صورة\s+(\d+)',
                r'Image\s+(\d+)',
                r'رسم\s+(\d+)',
                r'الرسم\s+(\d+)',
                r'Diagram\s+(\d+)'
            ]
            
            # Search in expanded context
            search_context = ""
            if page_text:
                page_length = len(page_text)
                estimated_pos = int(page_length * 0.5)
                start = max(0, estimated_pos - 500)
                end = min(page_length, estimated_pos + 500)
                search_context = page_text[start:end]
            
            figure_label = None
            for pattern in figure_patterns:
                match = re.search(pattern, search_context, re.IGNORECASE)
                if match:
                    number = match.group(1)
                    matched_text = match.group(0)
                    if any(arabic_word in matched_text for arabic_word in ['شكل', 'صورة', 'رسم']):
                        figure_label = f"شكل {number}"
                    elif 'Diagram' in matched_text:
                        figure_label = f"Diagram {number}"
                    else:
                        figure_label = f"Figure {number}"
                    break
            
            context['figure_label'] = figure_label
            
            # Enhanced caption extraction
            if figure_label and search_context:
                label_pos = search_context.find(figure_label)
                if label_pos != -1:
                    caption_start = label_pos + len(figure_label)
                    remaining_text = search_context[caption_start:].strip()
                    
                    sentence_endings = r'[.!?،؛]'
                    sentences = re.split(sentence_endings, remaining_text)
                    
                    caption_parts = []
                    char_count = 0
                    max_sentences = 3
                    
                    for sentence in sentences[:max_sentences]:
                        sentence = sentence.strip()
                        if sentence:
                            caption_parts.append(sentence)
                            char_count += len(sentence)
                            if char_count > 300:
                                break
                    
                    context['caption'] = ' '.join(caption_parts).strip()
                    
                    if not context['caption'] and remaining_text:
                        context['caption'] = remaining_text[:200].strip()
            
            # Extract surrounding text
            if full_text and page_text:
                page_pos = full_text.find(page_text.strip())
                if page_pos != -1:
                    start = max(0, page_pos - 300)
                    end = min(len(full_text), page_pos + len(page_text) + 300)
                    context['surrounding_text'] = full_text[start:end].strip()
            
            # Find references to this figure
            if figure_label:
                number_match = re.search(r'\d+', figure_label)
                if number_match:
                    number = number_match.group()
                    ref_patterns = [
                        rf'كما\s+في\s+الشكل\s+{number}',
                        rf'انظر\s+الشكل\s+{number}',
                        rf'في\s+الشكل\s+{number}',
                        rf'الشكل\s+{number}',
                        rf'شكل\s+{number}',
                        rf'see\s+figure\s+{number}',
                        rf'figure\s+{number}',
                        rf'fig\.\s*{number}'
                    ]
                    
                    for pattern in ref_patterns:
                        matches = re.finditer(pattern, full_text, re.IGNORECASE)
                        for match in matches:
                            ref_start = max(0, match.start() - 50)
                            ref_end = min(len(full_text), match.end() + 50)
                            reference_text = full_text[ref_start:ref_end].strip()
                            
                            if reference_text not in context['references']:
                                context['references'].append(reference_text)
            
        except Exception as e:
            logger.warning(f"⚠️ Failed to extract image context: {e}")
        
        return context
    
    async def determine_image_type(self, image: Image.Image, context: Dict) -> str:
        """
        Determine image type using advanced heuristics
        
        Returns: 'diagram', 'chart', 'screenshot', 'equation', 'photo', 'infographic', 'table'
        """
        try:
            # Get image properties
            width, height = image.size
            aspect_ratio = width / height if height > 0 else 1.0
            
            # Convert to RGB for analysis
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Analyze colors
            colors = list(image.getdata())
            color_counts = {}
            for color in colors:
                color_counts[color] = color_counts.get(color, 0) + 1
            
            # Calculate color diversity
            unique_colors = len(color_counts)
            total_pixels = width * height
            color_diversity = unique_colors / total_pixels if total_pixels > 0 else 0
            
            # Color concentration
            top_colors = sorted(color_counts.values(), reverse=True)[:10]
            color_concentration = sum(top_colors) / total_pixels if total_pixels > 0 else 0
            
            # Analyze context text
            caption = context.get('caption', '').lower()
            surrounding = context.get('surrounding_text', '').lower()
            figure_label = (context.get('figure_label') or '').lower()
            full_context = f"{figure_label} {caption} {surrounding}"
            
            # Type scores
            type_scores = {
                'chart': 0.0,
                'diagram': 0.0,
                'table': 0.0,
                'equation': 0.0,
                'screenshot': 0.0,
                'photo': 0.0,
                'infographic': 0.0
            }
            
            # Chart indicators
            chart_keywords = [
                'رسم بياني', 'مخطط', 'chart', 'graph', 'bar chart',
                'البياني', 'الرسم البياني'
            ]
            for keyword in chart_keywords:
                if keyword in full_context:
                    type_scores['chart'] += 1.0
            
            # Diagram indicators
            diagram_keywords = [
                'رسم', 'diagram', 'flowchart', 'schematic',
                'مخطط', 'التخطيطي', 'التدفق'
            ]
            for keyword in diagram_keywords:
                if keyword in full_context:
                    type_scores['diagram'] += 1.0
            
            # Table indicators
            table_keywords = ['جدول', 'table', 'matrix', 'الجدول']
            for keyword in table_keywords:
                if keyword in full_context:
                    type_scores['table'] += 1.0
            
            # Equation indicators
            equation_keywords = ['معادلة', 'equation', 'formula', 'المعادلة']
            for keyword in equation_keywords:
                if keyword in full_context:
                    type_scores['equation'] += 1.0
            
            # Screenshot indicators
            screenshot_keywords = [
                'لقطة', 'screenshot', 'واجهة', 'interface', 'application'
            ]
            for keyword in screenshot_keywords:
                if keyword in full_context:
                    type_scores['screenshot'] += 1.0
            
            # Photo indicators
            photo_keywords = ['صورة', 'photo', 'photograph', 'الصورة']
            for keyword in photo_keywords:
                if keyword in full_context:
                    type_scores['photo'] += 1.0
            
            # Infographic indicators
            infographic_keywords = ['إنفوجرافيك', 'infographic', 'visual', 'summary']
            for keyword in infographic_keywords:
                if keyword in full_context:
                    type_scores['infographic'] += 1.0
            
            # Boost scores based on image properties
            if color_concentration > 0.8:
                type_scores['diagram'] += 0.5
                type_scores['chart'] += 0.5
            
            if aspect_ratio > 2.0 or aspect_ratio < 0.5:
                type_scores['diagram'] += 0.3
            
            if color_diversity > 0.1:
                type_scores['photo'] += 0.4
                type_scores['screenshot'] += 0.3
            
            # Determine final type
            final_scores = {k: v for k, v in type_scores.items() if v > 0}
            
            if final_scores:
                best_type = max(final_scores.keys(), key=lambda k: final_scores[k])
                best_score = final_scores[best_type]
                
                if best_score < 0.5:
                    return 'diagram'
                return best_type
            
            # No context clues - use image properties
            if color_diversity > 0.2:
                return 'photo'
            elif color_concentration > 0.7:
                return 'diagram'
            return 'diagram'
            
        except Exception as e:
            logger.warning(f"⚠️ Image type detection failed: {e}")
            return 'diagram'
    
    async def save_images_to_minio(
        self,
        images: List[Dict],
        course_id: int,
        file_id: int,
        folder: str = "images"
    ) -> List[str]:
        """
        Save images to MinIO
        
        Returns: List of MinIO paths
        """
        paths = []
        bucket_name = f"course-{course_id:03d}"
        
        try:
            for img_data in images:
                page_num = img_data['page_num']
                image = img_data['image']
                
                # Generate object name
                if folder == 'full_pages':
                    object_name = f"{folder}/{file_id}/page_{page_num:03d}.png"
                else:
                    img_index = img_data.get('image_index', 0)
                    ext = img_data.get('format', 'PNG').lower()
                    object_name = f"{folder}/{file_id}/page_{page_num:03d}_img_{img_index:03d}.{ext}"
                
                # Convert image to bytes
                img_bytes = io.BytesIO()
                save_format = 'PNG' if folder == 'full_pages' else (image.format or 'PNG')
                image.save(img_bytes, format=save_format, optimize=True)
                img_bytes.seek(0)
                
                # Upload to MinIO
                success = self.minio_client.upload_file(
                    bucket_name=bucket_name,
                    object_name=object_name,
                    file_data=img_bytes.read(),
                    content_type=f"image/{img_data.get('format', 'png').lower()}"
                )
                
                if success:
                    minio_path = f"{bucket_name}/{object_name}"
                    paths.append(minio_path)
                    logger.debug(f"✅ Saved image: {minio_path}")
                else:
                    logger.warning(f"⚠️ Failed to save image: {object_name}")
            
            logger.info(f"✅ Saved {len(paths)} images to MinIO")
            
        except Exception as e:
            logger.error(f"❌ Failed to save images to MinIO: {e}")
            raise
        
        return paths
