import os
import pytest

pytestmark = pytest.mark.skip("GPU não disponível neste ambiente; execute em máquina com CUDA.")


def test_gpu_profile():
    env = os.environ.copy()
    env.update(
        GPU_PROFILE="gpu",
        USE_GPU_MODE="1",
        USE_YOLO_DETECTOR="1",
        USE_LAYOUTLM="1",
        USE_DONUT="1",
    )
    # TODO: implementar chamada ao AI Service e validar resposta
    assert env["GPU_PROFILE"] == "gpu"


def test_cpu_profile():
    env = os.environ.copy()
    env.update(
        GPU_PROFILE="cpu",
        USE_GPU_MODE="0",
        USE_YOLO_DETECTOR="0",
        USE_LAYOUTLM="0",
        USE_DONUT="0",
    )
    # TODO: implementar chamada ao AI Service e validar resposta
    assert env["GPU_PROFILE"] == "cpu"
