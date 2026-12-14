import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.evaluate import run


def _fmt(value):
    return "-" if value is None else str(value)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    report = run(path)
    print(f"评测样本：{report['count']}  正样本：{report['positive_count']}  负样本：{report['negative_count']}")
    print(f"[legacy 全样本] recall@{config.TOP_K}: {report['recall@k']}  answer_hit: {report['answer_hit']}")
    print(f"[正样本] recall@{config.TOP_K}: {report['positive_recall@k']}  answer_hit: {report['positive_answer_hit']}")
    print(f"[负样本] 正确拒答率 rejection: {report['rejection']}")

    print("\n按题型分层（recall / hit / rejection）：")
    for name, s in report["by_type"].items():
        print(f"  {name:<12} n={s['count']:<3} recall={_fmt(s['recall@k']):<6} "
              f"hit={_fmt(s['answer_hit']):<6} rejection={_fmt(s['rejection'])}")

    print("\n按难度分层：")
    for name, s in report["by_difficulty"].items():
        print(f"  {name:<12} n={s['count']:<3} recall={_fmt(s['recall@k']):<6} "
              f"hit={_fmt(s['answer_hit']):<6} rejection={_fmt(s['rejection'])}")

    # 默认评测集沿用旧文件名保住历史基线；指定评测集则按文件名单独存，避免互相覆盖
    out = (
        config.DATA_DIR / "eval_report.json"
        if path is None
        else config.DATA_DIR / "eval" / f"{path.stem}_report.json"
    )
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n报告已保存：{out}")
