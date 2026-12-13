import json
from pathlib import Path

import yaml

from eviroute.pipeline import PipelineConfig


ROOT = Path(__file__).parents[1]


def test_gpu_smoke_notebook_has_valid_executable_cells() -> None:
    notebook = json.loads((ROOT / "notebooks" / "eviroute_kaggle_smoke.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    code_cells = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) >= 5
    for code in code_cells:
        compile(code, "eviroute_kaggle_smoke.ipynb", "exec")
    assert "run_pipeline" in code_cells[-1]
    assert "failed-trace.json" in code_cells[-1]


def test_kaggle_smoke_config_uses_real_model_paths() -> None:
    values = yaml.safe_load((ROOT / "configs" / "kaggle-smoke.yaml").read_text(encoding="utf-8"))
    config = PipelineConfig.from_mapping(values)
    assert config.mode == "kaggle"
    assert values["models"]["embedding_model_name"] == "BAAI/bge-m3"
    assert values["models"]["language_model_name"] == "Qwen/Qwen2.5-1.5B-Instruct"
