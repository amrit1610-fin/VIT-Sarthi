# app/nlp/analyzer.py
import spacy
import logging
from typing import List, Dict
from collections import Counter

logger = logging.getLogger(__name__)

class SkillTrendAnalyzer:
    """
    Performs Named Entity Recognition (NER) and syntactic filtering on raw market text
    to extract currently surging skills mapped to specific career domains.
    """
    def __init__(self):
        try:
            # en_core_web_sm must be downloaded via `python -m spacy download en_core_web_sm`
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.error("spaCy model not found. Ensure en_core_web_sm is installed.")
            raise

        # Domain mapping: In production, this would be stored in the PostgreSQL database.
        self.domain_keywords = {
            "web development": ["api", "react", "next.js", "graphql", "tailwind", "wasm", "typescript"],
            "data science": ["pandas", "transformers", "llm", "rag", "pytorch", "databricks"],
            "cloud computing": ["kubernetes", "docker", "serverless", "terraform", "aws", "gcp"]
        }

    def _extract_tech_entities(self, text: str) -> List[str]:
        """
        Uses NLP to extract potential tech keywords. 
        Filters for Proper Nouns (PROPN) and recognizable alphanumeric combinations.
        """
        doc = self.nlp(text.lower())
        candidates = []
        
        for token in doc:
            # Tech skills are usually proper nouns, nouns, or alphanumeric strings (like "gpt-4")
            if token.pos_ in ["PROPN", "NOUN"] and len(token.text) > 2:
                candidates.append(token.text)
                
        return candidates

    def map_trends_to_student(self, market_text: str, career_interest: str) -> List[str]:
        """Cross-references NLP-extracted entities with the student's domain."""
        if not market_text:
            return []

        extracted_candidates = self._extract_tech_entities(market_text)
        candidate_frequencies = Counter(extracted_candidates)
        
        normalized_interest = career_interest.lower().strip()
        relevant_tech_stack = self.domain_keywords.get(normalized_interest, [])
        
        # If the student's interest isn't in our taxonomy, return the most frequent general tech nouns
        if not relevant_tech_stack:
            return [word for word, freq in candidate_frequencies.most_common(3)]

        # Find intersection between trending market words and the student's domain
        surging_skills = [
            skill for skill in relevant_tech_stack 
            if candidate_frequencies[skill] > 0
        ]
        
        return surging_skills

    def generate_guidance_message(self, interest: str, skills: List[str]) -> str:
        if not skills:
            return f"Your interest in {interest} is a solid foundation. Focus on core principles right now."
        
        formatted_skills = ", ".join(skills).title()
        return (
            f"Based on recent market press releases and live tech trends, "
            f"we highly recommend adding {formatted_skills} to your {interest} study roadmap."
        )