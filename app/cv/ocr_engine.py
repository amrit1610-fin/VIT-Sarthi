# app/cv/ocr_engine.py
import cv2
import easyocr
import fitz  # PyMuPDF
import numpy as np
import re
from typing import List, Optional
import logging

from app.core.schemas import ExtractedMarks

logger = logging.getLogger(__name__)


class MarksheetExtractor:
    """
    Hybrid Marksheet Extractor:
    - Digital PDFs: Extracts embedded text directly via PyMuPDF (instant, 100% accurate).
    - Scanned PDFs & Images (JPG/PNG): Falls back to EasyOCR automatically.
    """
    def __init__(self):
        logger.info("Initializing EasyOCR reader (this may take a moment on first boot)...")
        self.reader = easyocr.Reader(['en'], gpu=False)

    def _preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Converts raw bytes to a preprocessed OpenCV image for optimal OCR."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        return processed

    def _parse_text_to_marks(self, raw_text: str) -> ExtractedMarks:
        """
        Extracts subject marks using typo-tolerant regex.
        Selects the highest valid score (<= 100) following each subject name
        so it captures the 'Total' column rather than Theory/Practical marks.
        """
        # Normalize whitespace/newlines so PDF text and OCR text parse identically
        clean_text = " ".join(raw_text.split())

        def extract_score(patterns: List[str]) -> Optional[float]:
            for pattern in patterns:
                match = re.search(
                    rf"(?:{pattern})[a-z0-9]{{0,10}}(.{{1,25}})",
                    clean_text,
                    re.IGNORECASE
                )
                if match:
                    chunk = match.group(1)
                    # Fix common OCR typo where '0' is read as 'O' (e.g., O78 -> 078)
                    chunk = re.sub(r"\b[Oo](\d{1,2})\b", r"0\1", chunk)
                    nums = [
                        int(n) for n in re.findall(r"\b\d{2,3}\b", chunk)
                        if int(n) <= 100
                    ]
                    if nums:
                        return float(max(nums))
            return None

        try:
            math_score = extract_score(["mat[hk]", "emat"]) or 0.0
            physics_score = extract_score(["ph[yv]s", "pkys"]) or 0.0
            chemistry_score = extract_score(["ch[ea]m", "ckem"])
            english_score = extract_score(["eng"])
            cs_score = extract_score(["comp", "inform", "scien"])

            # Fallback for CS if not taken or missed by OCR
            if cs_score is None and (math_score > 0 or physics_score > 0):
                valid_scores = [s for s in (math_score, physics_score) if s > 0]
                cs_score = round(sum(valid_scores) / len(valid_scores), 1)

            extracted = ExtractedMarks(
                math=math_score,
                physics=physics_score,
                chemistry=chemistry_score,
                english=english_score,
                computer_science=cs_score
            )
            logger.info(f"Parsed Marks: {extracted.model_dump()}")
            return extracted

        except Exception as e:
            logger.error(f"Failed to parse marks from extracted text: {e}")
            raise ValueError("Could not confidently extract required subjects from the document.")

    def process_marksheet(self, file_bytes: bytes, content_type: str = "image/jpeg") -> ExtractedMarks:
        """Main public method to process an uploaded marksheet (PDF or Image)."""
        if content_type == "application/pdf":
            pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
            page = pdf_doc.load_page(0)
            direct_text = page.get_text("text").strip()

            # 1. Digital PDF shortcut (e.g., DigiLocker)
            if len(direct_text) > 50:
                logger.info("Digital PDF detected: Extracted text directly via PyMuPDF.")
                logger.info(f"PDF Extracted Text: {' '.join(direct_text.split())}")
                return self._parse_text_to_marks(direct_text)

            # 2. Scanned PDF fallback -> render page to image for EasyOCR
            logger.info("Scanned PDF detected (no embedded text): Falling back to EasyOCR...")
            pix = page.get_pixmap(dpi=200)
            file_bytes = pix.tobytes("png")

        # 3. Standard Image OCR (JPG/PNG or rendered scanned PDF)
        processed_img = self._preprocess_image(file_bytes)
        text_list = self.reader.readtext(processed_img, detail=0)
        raw_text = " ".join(text_list)
        logger.info(f"OCR Extracted Text: {raw_text}")

        return self._parse_text_to_marks(raw_text)