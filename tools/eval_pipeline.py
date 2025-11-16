#!/usr/bin/env python3
"""Avalia desempenho do pipeline CPU x GPU."""

import argparse
import json
import os
import time
from pathlib import Path

SAMPLE_PDFS = [
    "exemplos/contrato_490870218.pdf",
    "exemplos/dadosfamilia_socio_torcedor.pdf",
]


def run_pipeline(env: dict) -> dict:
    # Pseudocode: call AI Service per PDF (in practice, send HTTP to /api/process)
    import requests
    results = []
    for pdf_path in SAMPLE_PDFS:
        if not Path(pdf_path).exists():
            continue
        with open(pdf_path, "rb") as f:
            files = {"file": (Path(pdf_path).name, f, "application/pdf")}
            start = time.time()
            resp = requests.post("http://localhost:8001/api/process", files=files)
            elapsed = time.time() - start
            results.append({
                "pdf": pdf_path,
                "status": resp.status_code,
                "elapsed": elapsed,
                "success": resp.ok,
            })
    return {"config": env, "results": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["cpu", "gpu"], required=True)
    args = parser.parse_args()

    env = {}
    if args.profile == "gpu":
        env = {
            "USE_GPU_MODE": "1",
            "GPU_PROFILE": "gpu",
            "USE_YOLO_DETECTOR": "1",
            "USE_LAYOUTLM": "1",
            "USE_DONUT": "1",
        }
    else:
        env = {
            "USE_GPU_MODE": "0",
            "GPU_PROFILE": "cpu",
            "USE_YOLO_DETECTOR": "0",
            "USE_LAYOUTLM": "0",
            "USE_DONUT": "0",
        }

    print(json.dumps(run_pipeline(env), indent=2))


if __name__ == "__main__":
    main()
