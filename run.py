#!/usr/bin/env python3
"""
Entry point for the Deep Research System
"""

import sys
import os

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and run the main system
from src.core.deep_research_system import main

if __name__ == "__main__":
    main()