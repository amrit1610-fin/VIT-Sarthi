# app/api/phase4_guidance.py
import re
from pathlib import Path
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List

router = APIRouter(prefix="/phase4", tags=["Phase 4: Live Guidance"])

class CareerRequest(BaseModel):
    student_id: str
    career_interest: str

class GuidanceResponse(BaseModel):
    student_id: str
    base_interest: str
    core_roadmap: str  
    trending_skills: List[str]
    guidance_message: str

# Define the directory where markdown files are stored
ROADMAPS_DIR = Path("data/roadmaps")

def get_core_roadmap(interest: str) -> str:
    """
    Sanitizes the user's interest and flexibly searches the directory for a matching .md file.
    Falls back to default.md if the specific career file doesn't exist.
    """
    # Normalize input: "Data Science" -> "data_science"
    normalized_input = re.sub(r'[^a-z0-9]+', '_', interest.lower().strip())
    print(f"DEBUG: User asked for '{interest}'. Looking for roadmap matching: '{normalized_input}'")
    
    if ROADMAPS_DIR.exists():
        # Iterate through all .md files in the folder for a flexible, case-insensitive match
        for file_path in ROADMAPS_DIR.glob("*.md"):
            # Normalize the actual file name on the disk (removes spaces, dashes, etc.)
            normalized_filename = re.sub(r'[^a-z0-9]+', '_', file_path.stem.lower())
            
            if normalized_input == normalized_filename:
                print(f"DEBUG: Match found! Loading '{file_path.name}'")
                with open(file_path, "r", encoding="utf-8") as file:
                    return file.read().strip()
                    
    # Fallback to the default file
    print("DEBUG: No exact match found. Falling back to 'default.md'.")
    default_path = ROADMAPS_DIR / "default.md"
    if default_path.exists():
        with open(default_path, "r", encoding="utf-8") as file:
            return file.read().strip()
            
    return "**Error:** Roadmap files not found on the server."

@router.post("/guidance", response_model=GuidanceResponse)
async def generate_career_guidance(payload: CareerRequest):
    """
    Generates a hybrid skill map by reading a time-bound core roadmap (.md file) 
    and scraping dynamic edge skills from live NLP market data.
    """
    core_skills = get_core_roadmap(payload.career_interest)
    
    # Simulate the Live NLP Scraper 
    scraped_trending_skills = [] 
    
    if scraped_trending_skills:
        message = f"Master the core foundations below first, then differentiate yourself by learning trending tools like {scraped_trending_skills[0]}."
    else:
        message = f"Focus entirely on the core '{payload.career_interest}' roadmap right now to build a strong foundation."

    return GuidanceResponse(
        student_id=payload.student_id,
        base_interest=payload.career_interest,
        core_roadmap=core_skills,
        trending_skills=scraped_trending_skills,
        guidance_message=message
    )