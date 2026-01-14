"""
YouTube API Service
Searches for relevant YouTube videos based on questions
"""
import httpx
from typing import Optional, Dict, List
import logging
import os
from config import settings

logger = logging.getLogger(__name__)


class YouTubeService:
    def __init__(self):
        self.api_key = settings.youtube_api_key
        self.base_url = "https://www.googleapis.com/youtube/v3/search"
        
        if not self.api_key:
            logger.warning("⚠️ YouTube API key not found. YouTube search will be disabled.")
        else:
            logger.info("✅ YouTube API key configured")
    
    def search_videos(self, search_query: str, max_results: int = 5) -> List[Dict]:
        """
        Search for relevant YouTube videos based on the search query
        
        Args:
            search_query: The user's search query (can be question or any search term)
            max_results: Maximum number of results to return (default: 5)
        
        Returns:
            List of Dicts with video_id, title, description, and url, or empty list if not found
        """
        if not self.api_key:
            logger.warning("YouTube API key not configured")
            return []
        
        try:
            # Use the search query directly (user's input)
            search_query = search_query[:100]  # Limit query length
            
            params = {
                "part": "snippet",
                "q": search_query,
                "type": "video",
                "maxResults": max_results,
                "key": self.api_key,
                "relevanceLanguage": "ar",  # Prefer Arabic content
                "order": "relevance"
            }
            
            logger.info(f"🔍 Searching YouTube for: {search_query[:50]}... (max: {max_results})")
            
            with httpx.Client(timeout=10.0) as client:
                response = client.get(self.base_url, params=params)
                response.raise_for_status()
                
                data = response.json()
                
                if not data.get("items"):
                    logger.info("No YouTube videos found")
                    return []
                
                # Process all videos
                videos = []
                for item in data["items"]:
                    video_id = item["id"]["videoId"]
                    snippet = item["snippet"]
                    
                    video = {
                        "video_id": video_id,
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", "")[:200],  # Limit description length
                        "channel_title": snippet.get("channelTitle", ""),
                        "thumbnail": snippet.get("thumbnails", {}).get("default", {}).get("url", ""),
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                        "published_at": snippet.get("publishedAt", "")
                    }
                    videos.append(video)
                
                logger.info(f"✅ Found {len(videos)} YouTube videos")
                return videos
        
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 403:
                logger.error("❌ YouTube API quota exceeded or API key invalid")
            else:
                logger.error(f"❌ YouTube API HTTP error: {e}")
            return []
        except Exception as e:
            logger.error(f"❌ YouTube search failed: {e}")
            return []

