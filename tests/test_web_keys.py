"""The demo page reads keys by their place, so a Korean input source or Caps Lock does not disable them."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from weaver.interactive_web import PAGE            # noqa: E402


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_keys_by_place():
    page = PAGE.decode() if isinstance(PAGE, bytes) else PAGE
    fn = re.search(r"const keyOf = .*?\n.*?};\n", page, re.S).group()
    ev = "[['KeyA','ㅁ'],['KeyW','W'],['KeyD','Process'],['Digit1','!'],['BracketLeft','['],['ArrowUp','ArrowUp']]"
    out = subprocess.run(["node", "-e", fn + f"console.log({ev}.map(([code,key])=>keyOf({{code,key}})).join(' '))"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert out == ["a", "w", "d", "1", "[", "ArrowUp"]
