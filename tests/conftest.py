import sys
from pathlib import Path

# 테스트에서 `src` 패키지를 바로 import할 수 있게 저장소 루트를 경로에 넣는다.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
