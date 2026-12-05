import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_saved_class_mix_results_and_altered_count(tmp_path):
    command = [sys.executable, "-I", "-S", str(ROOT / "scripts/verify_class_mix.py")]
    result = subprocess.run(command, capture_output=True, check=True, text=True)
    assert "4/5 positive pairs, mean +6.70 pp" in result.stdout

    data = json.loads((ROOT / "results/geographic/class_mix_fold3.json").read_text())
    data["seeds"][0]["margin_correct"][0] += 1
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(data))
    result = subprocess.run([*command, "--record", altered], capture_output=True, text=True)
    assert result.returncode != 0
    assert "weighted gain differs" in result.stderr
