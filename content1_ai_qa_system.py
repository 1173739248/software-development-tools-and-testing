"""实验三 内容1：小型人工智能基础问答系统。

用法：
    python content1_ai_qa_system.py           # 绘制概览图并打开问答窗口
    python content1_ai_qa_system.py --demo    # 运行演示对话并保存记录
    python content1_ai_qa_system.py --chart   # 只生成知识库分类概览图
"""
import argparse
import re
import unicodedata
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
OUTPUT_DIR = BASE_DIR / "output"
HISTORY_PATH = OUTPUT_DIR / "qa_session_history.txt"
DEMO_PATH = OUTPUT_DIR / "qa_demo_dialogue.txt"

FALLBACK_ANSWER = "抱歉，未找到相关答案，请尝试其他问题"
EXIT_WORD = "退出"

RAW_QA = [
    ("什么是人工智能？",
     "人工智能是研究如何让机器模拟、延伸和扩展人的智能的科学与技术，"
     "涵盖机器学习、自然语言处理、计算机视觉等方向。",
     {"人工智能", "概念", "定义"}, "基础概念"),
    ("人工智能有哪些主要分支？",
     "主要分支包括机器学习、深度学习、自然语言处理、计算机视觉、"
     "知识表示与推理、机器人学等。",
     {"人工智能", "分支", "方向", "领域"}, "基础概念"),
    ("什么是机器学习？",
     "机器学习是人工智能的分支，研究让计算机从数据中归纳规律，"
     "并对新数据做出预测或决策的方法。",
     {"机器学习", "概念", "定义"}, "基础概念"),
    ("什么是深度学习？",
     "深度学习是机器学习的子领域，使用多层神经网络自动学习数据的层次化"
     "特征表示，常用于图像、语音和文本任务。",
     {"深度学习", "概念", "定义"}, "基础概念"),
    ("机器学习和深度学习的区别？",
     "机器学习是人工智能的分支，传统方法多依赖人工设计特征；深度学习是"
     "机器学习的子领域，用多层神经网络自动提取特征，需要更多数据和算力。",
     {"机器学习", "深度学习", "区别"}, "基础概念"),
    ("什么是神经网络？",
     "神经网络是由多层神经元组成的计算模型，每个神经元对输入加权求和"
     "并经激活函数输出，通过反向传播和梯度下降训练权重。",
     {"神经网络", "神经元"}, "模型与训练"),
    ("什么是激活函数？",
     "激活函数为神经元引入非线性变换，使网络能够拟合复杂函数，"
     "常见的有 ReLU、Sigmoid 和 Tanh。",
     {"激活函数", "非线性"}, "模型与训练"),
    ("什么是损失函数？",
     "损失函数衡量模型预测值与真实标签之间的差异，如均方误差和交叉熵，"
     "是模型优化的目标。",
     {"损失函数", "代价函数"}, "模型与训练"),
    ("什么是梯度下降？",
     "梯度下降是一种迭代优化算法，沿损失函数梯度的反方向更新参数，"
     "逐步减小损失直至收敛。",
     {"梯度下降", "优化"}, "模型与训练"),
    ("什么是反向传播？",
     "反向传播利用链式法则把输出误差逐层传回网络，计算各层参数的梯度，"
     "再配合优化算法更新权重。",
     {"反向传播", "链式法则"}, "模型与训练"),
    ("什么是过拟合？如何避免？",
     "过拟合指模型在训练集上表现很好、在新数据上表现变差。可通过增加"
     "数据、正则化、Dropout、早停和简化模型等方法避免。",
     {"过拟合", "避免", "正则化", "dropout"}, "模型与训练"),
    ("训练集、验证集和测试集有什么区别？",
     "训练集用于拟合模型参数，验证集用于调节超参数和选择模型，"
     "测试集用于最终评估模型的泛化能力。",
     {"训练集", "验证集", "测试集", "区别", "划分"}, "模型与训练"),
    ("什么是监督学习？",
     "监督学习使用带标签的数据训练模型，学习输入到输出的映射关系，"
     "常见任务有分类和回归。",
     {"监督学习", "标签"}, "学习方式"),
    ("什么是无监督学习？",
     "无监督学习在没有标签的数据中发现内在结构，常见任务有聚类和降维。",
     {"无监督学习", "聚类"}, "学习方式"),
    ("监督学习和无监督学习的区别？",
     "监督学习依赖带标签的数据学习输入到输出的映射；无监督学习没有标签，"
     "主要从数据中挖掘聚类、降维等结构规律。",
     {"监督学习", "无监督学习", "区别"}, "学习方式"),
    ("什么是强化学习？",
     "强化学习中智能体通过与环境交互、根据奖励信号调整动作策略，"
     "目标是获得长期累计回报的最大化。",
     {"强化学习", "奖励", "智能体"}, "学习方式"),
    ("Python在人工智能中的作用？",
     "Python 语法简洁、生态丰富，NumPy、Pandas、PyTorch、TensorFlow 和 "
     "scikit-learn 等库覆盖数据处理、建模与部署，是人工智能开发的主流语言。",
     {"python", "人工智能", "作用"}, "应用与技术"),
    ("什么是自然语言处理？",
     "自然语言处理是让计算机理解、处理和生成人类语言的技术，"
     "包括分词、机器翻译、文本分类和问答等任务。",
     {"自然语言处理", "文本"}, "应用与技术"),
    ("什么是计算机视觉？",
     "计算机视觉是让计算机从图像和视频中获取、处理并理解信息的技术，"
     "包括图像分类、目标检测和图像分割等任务。",
     {"计算机视觉", "图像"}, "应用与技术"),
    ("什么是大语言模型？",
     "大语言模型是基于 Transformer 架构、在海量文本上训练的超大规模"
     "神经网络，能够理解并生成自然语言。",
     {"大语言模型", "transformer"}, "应用与技术"),
]

# 问题 -> 答案、核心关键词集合、所属分类
KNOWLEDGE_BASE: dict[str, str] = {
    question: answer for question, answer, _, _ in RAW_QA}
QUESTION_KEYWORDS: dict[str, set[str]] = {
    question: set(keywords) for question, _, keywords, _ in RAW_QA}
QUESTION_CATEGORY: dict[str, str] = {
    question: category for question, _, _, category in RAW_QA}
KEYWORD_SET: set[str] = set().union(*QUESTION_KEYWORDS.values())
CATEGORY_ORDER = ["基础概念", "模型与训练", "学习方式", "应用与技术"]

# 用户口语和英文缩写到知识库关键词的归一映射
ALIASES = {
    "大模型": "大语言模型",
    "ai": "人工智能",
    "ml": "机器学习",
    "dl": "深度学习",
    "nlp": "自然语言处理",
    "cv": "计算机视觉",
    "llm": "大语言模型",
    "gpt": "大语言模型",
    "loss": "损失函数",
}

QUICK_QUESTIONS = ["什么是人工智能？", "Python在人工智能中的作用？",
                   "机器学习和深度学习的区别？", "什么是过拟合？如何避免？"]
DEMO_QUESTIONS = ["什么是人工智能？", "Python在人工智能中的作用？",
                  "机器学习和深度学习的区别？", "监督学习和无监督学习有什么区别？",
                  "大模型是什么？", "什么是过拟合？如何避免？", "今天天气怎么样？"]


def build_index(keywords_map: dict[str, set[str]], category_map: dict[str, str]):
    """由问题关键词表与分类表建立倒排索引、关键词分类表与分类问题表。"""
    keyword_index: dict[str, set[str]] = {}
    keyword_categories: dict[str, set[str]] = {}
    category_questions: dict[str, set[str]] = {}
    for question, keywords in keywords_map.items():
        category = category_map[question]
        category_questions.setdefault(category, set()).add(question)
        for keyword in keywords:
            keyword_index.setdefault(keyword, set()).add(question)
            keyword_categories.setdefault(keyword, set()).add(category)
    return keyword_index, keyword_categories, category_questions


# 关键词 -> 候选问题集合（倒排索引）、关键词 -> 所属分类、分类 -> 问题集合
KEYWORD_INDEX, KEYWORD_CATEGORIES, CATEGORY_QUESTIONS = build_index(
    QUESTION_KEYWORDS, QUESTION_CATEGORY)


def extract_keywords(text: str) -> set[str]:
    """从用户输入中提取核心关键词集合：先归一同义词与英文缩写，再长词优先匹配。"""
    normalized = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", text.lower())
    found: set[str] = set()
    alias_items = sorted(ALIASES.items(), key=lambda item: len(item[0]), reverse=True)
    for alias, canonical in alias_items:
        if alias.isascii():
            pattern = rf"(?<![a-z]){re.escape(alias)}(?![a-z])"
            if re.search(pattern, normalized):
                found.add(canonical)
                normalized = re.sub(pattern, " ", normalized)
        elif alias in normalized:
            found.add(canonical)
            normalized = normalized.replace(alias, " ")
    for keyword in sorted(KEYWORD_SET, key=len, reverse=True):
        if keyword in normalized:
            found.add(keyword)
            normalized = normalized.replace(keyword, " ")
    return found


def match_question(question: str) -> dict:
    """取关键词交集最大的知识库问题，同分保留先出现者；无交集时返回未匹配答复。"""
    user_keywords = extract_keywords(question)
    candidates: set[str] = set()
    for keyword in user_keywords:
        candidates |= KEYWORD_INDEX.get(keyword, set())
    best_question = None
    best_common: set[str] = set()
    for item in KNOWLEDGE_BASE:
        if item not in candidates:
            continue
        common = user_keywords & QUESTION_KEYWORDS[item]
        if len(common) > len(best_common):
            best_question, best_common = item, common
    return {
        "question": best_question,
        "answer": KNOWLEDGE_BASE[best_question] if best_question else FALLBACK_ANSWER,
        "keywords": user_keywords,
        "common": best_common,
        "score": len(best_common),
        "candidate_count": len(candidates),
    }


def format_match(result: dict) -> str:
    """把匹配结果整理成一行说明，供界面与演示共用。"""
    if result["question"]:
        common = "、".join(sorted(result["common"]))
        return (f"匹配问题：{result['question']}｜共同关键词：{common}｜"
                f"交集大小：{result['score']}｜"
                f"候选问题：{result['candidate_count']} 个")
    keywords = "、".join(sorted(result["keywords"])) or "无"
    return f"匹配问题：无｜提取关键词：{keywords}｜交集大小：0"


class QaSession:
    """对话会话：每轮调用 match_question 作答，并把提问依次记入历史列表。"""

    def __init__(self, history=None):
        self.history: list[dict] = [] if history is None else history
        self.finished = False

    def ask(self, question: str) -> dict:
        text = question.strip()
        result = match_question(text)
        self.history.append({
            "question": text,
            "matched": result["question"],
            "score": result["score"],
            "keywords": sorted(result["keywords"]),
        })
        return result

    def finish(self) -> str:
        self.finished = True
        return f"对话结束，本次共提问 {len(self.history)} 次。"

    def save_history(self, path: Path = HISTORY_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["序号\t用户提问\t匹配问题\t共同关键词\t交集大小"]
        for number, item in enumerate(self.history, 1):
            keywords = "、".join(item["keywords"]) or "无"
            row = (f"{number}\t{item['question']}\t{item['matched'] or '无'}\t"
                   f"{keywords}\t{item['score']}")
            lines.append(row)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
               for char in text)


def wrap_display(text: str, limit: int = 72) -> list[str]:
    """按显示宽度折行：英文单词整体保留，句末标点不落到下一行行首。"""
    tokens = re.findall(r"[0-9A-Za-z_.\-]+|.", text)
    lines: list[str] = []
    current, width = "", 0
    for token in tokens:
        token_width = _display_width(token)
        if current and width + token_width > limit:
            if token in "，。、；：？！）》】”’":
                lines.append((current + token).rstrip())
                current, width = "", 0
                continue
            lines.append(current.rstrip())
            current, width = "", 0
            if token == " ":
                continue
        current += token
        width += token_width
    if current.strip():
        lines.append(current.rstrip())
    return lines or [""]


def run_demo(save: bool = True) -> list[str]:
    """按预设问题运行一轮演示对话，打印并保存问答过程与提问记录列表。"""
    session = QaSession()
    lines = ["人工智能基础问答系统 · 演示对话",
             (f"知识库：{len(KNOWLEDGE_BASE)} 个问题｜"
              f"核心关键词 {len(KEYWORD_SET)} 个｜分类 {len(CATEGORY_ORDER)} 个"), ""]
    for number, question in enumerate(DEMO_QUESTIONS, 1):
        result = session.ask(question)
        lines.append(f"[第 {number} 问] 你：{question}")
        for index, part in enumerate(wrap_display(result["answer"])):
            lines.append(("    助手：" if index == 0 else "          ") + part)
        for index, part in enumerate(wrap_display(format_match(result), 70)):
            lines.append(("    ↳ " if index == 0 else "      ") + part)
        lines.append("")
    lines.append(f"[系统] {session.finish()}")
    lines.append(f"提问记录列表（共 {len(session.history)} 条）：")
    row = "  ["
    for index, item in enumerate(session.history):
        ending = "]" if index == len(session.history) - 1 else ","
        piece = f"'{item['question']}'{ending}"
        gap = 0 if row.strip() == "[" else 1
        if _display_width(row) + gap + _display_width(piece) > 74:
            lines.append(row.rstrip())
            row, gap = "   ", 0
        row += " " * gap + piece
    lines.append(row.rstrip())
    text = "\n".join(lines) + "\n"
    if save:
        DEMO_PATH.parent.mkdir(parents=True, exist_ok=True)
        DEMO_PATH.write_text(text, encoding="utf-8")
    print(text, end="")
    if save:
        print(f"\n演示记录已保存：output/{DEMO_PATH.name}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="实验三 内容1：人工智能基础问答系统")
    parser.add_argument("--demo", action="store_true", help="运行演示对话并保存记录")
    parser.parse_args()
    run_demo()


if __name__ == "__main__":
    main()
