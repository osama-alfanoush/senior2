"""
Main entry point for API Gateway
Run with: python main.py
"""
import os
import sys
import logging
from pathlib import Path

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

import uvicorn
from config import settings


def main():
    """Run the API Gateway"""
    # Setup basic logging
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"🚀 Starting {settings.APP_NAME} on {settings.HOST}:{settings.PORT}")
    
    # Run with uvicorn
    uvicorn.run(
        "app:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=1 if settings.DEBUG else settings.WORKERS,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
        proxy_headers=True,
        forwarded_allow_ips="*"
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Gateway stopped by user")
    except Exception as e:
        print(f"\n❌ Gateway failed to start: {e}")
        sys.exit(1)
