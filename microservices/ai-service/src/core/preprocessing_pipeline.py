#!/usr/bin/env python3
"""Pipeline de pré-processamento integrando componentes portados da v2."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from ..preprocessing.input_validator import InputValidator
from ..preprocessing.skew_detector import detect_and_correct_skew
from ..preprocessing.pdf_repairer import repair_pdf
from ..preprocessing.pdf_normalizer import normalize_pdf

logger = logging.getLogger(__name__)


class PreprocessingPipeline:
    """Executa validação e normalização básica antes do motor de IA."""

    def __init__(self):
        self.validator = InputValidator()

    def process(self, pdf_path: str) -> str:
        work_file = Path(pdf_path)
        temp_dir = Path(tempfile.mkdtemp(prefix="pdfxy_preproc_"))
        final_path: Optional[Path] = None
        try:
            self._validate_file(work_file)
            work_file = self._repair_pdf(work_file, temp_dir) or work_file
            work_file = self._deskew_pdf(work_file, temp_dir) or work_file
            work_file = self._normalize_pdf(work_file, temp_dir) or work_file
            final_path = self._persist_result(work_file)
            return str(final_path)
        finally:
            self._cleanup_temp(temp_dir, keep_file=final_path)

    # ------------------------------------------------------------------
    def _validate_file(self, pdf_path: Path) -> None:
        try:
            result = self.validator.validate_file_complete(str(pdf_path))
            if not result.get("is_valid", True):
                logger.warning("Arquivo %s falhou na validação: %s", pdf_path, result.get("error"))
        except Exception as exc:
            logger.warning("Falha ao validar %s: %s", pdf_path, exc)

    def _deskew_pdf(self, pdf_path: Path, temp_dir: Path) -> Optional[Path]:
        try:
            output = temp_dir / f"{pdf_path.stem}_deskew.pdf"
            result = detect_and_correct_skew(str(pdf_path), str(output))
            if result.get("success") and output.exists():
                return output
        except Exception as exc:
            logger.debug("Deskew falhou para %s: %s", pdf_path, exc)
        return None

    def _repair_pdf(self, pdf_path: Path, temp_dir: Path) -> Optional[Path]:
        try:
            output = temp_dir / f"{pdf_path.stem}_repair.pdf"
            result = repair_pdf(str(pdf_path), str(output))
            if result.get("success") and output.exists():
                return output
        except Exception as exc:
            logger.debug("Reparo falhou para %s: %s", pdf_path, exc)
        return None

    def _normalize_pdf(self, pdf_path: Path, temp_dir: Path) -> Optional[Path]:
        try:
            output = temp_dir / f"{pdf_path.stem}_normalized.pdf"
            result = normalize_pdf(str(pdf_path), str(output))
            if result.get("success") and output.exists():
                return output
        except Exception as exc:
            logger.debug("Normalização falhou para %s: %s", pdf_path, exc)
        return None

    def _persist_result(self, source: Path) -> Path:
        try:
            with tempfile.NamedTemporaryFile(prefix=\"pdfxy_processed_\", suffix=\".pdf\", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            shutil.copy2(source, tmp_path)
            return tmp_path
        except Exception as exc:
            logger.warning(\"Falha ao copiar PDF pré-processado (%s): %s\", source, exc)
            return source

    def _cleanup_temp(self, temp_dir: Path, keep_file: Optional[Path]) -> None:
        try:
            for child in temp_dir.iterdir():
                if keep_file and child == keep_file:
                    continue
                if child.is_file():
                    child.unlink(missing_ok=True)
                elif child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
            temp_dir.rmdir()
        except Exception:
            pass
