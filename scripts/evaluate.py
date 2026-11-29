import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.evaluate import run


if __name__ == "__main__":
    report = run()
    print(f"评测样本：{report['count']}  recall@{config.TOP_K}: {report['recall@k']}  answer_hit: {report['answer_hit']}")
    for item in report["details"]:
        print(f"- {item['question']} | recall={item['recall']} hit={item['answer_hit']}")
    out = config.DATA_DIR / "eval_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"报告已保存：{out}")
