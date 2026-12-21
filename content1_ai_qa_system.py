"""实验三 内容1：小型人工智能基础问答系统。

用法：
    python content1_ai_qa_system.py           # 绘制概览图并打开问答窗口
    python content1_ai_qa_system.py --demo    # 运行演示对话并保存记录
    python content1_ai_qa_system.py --chart   # 只生成知识库分类概览图
"""
import argparse
import re
import tkinter as tk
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


class QaApp:
    """tkinter 交互界面：聊天记录区、知识库分类栏、问题输入区与状态栏。"""

    BG = "#eef2f7"
    NAVY = "#15324f"
    BLUE = "#2563eb"

    def __init__(self, root: tk.Tk, history_path: Path = HISTORY_PATH):
        self.root = root
        self.history_path = history_path
        self.session = QaSession()
        self.last_result = None
        root.title("AI 基础问答系统")
        root.geometry("1040x760")
        root.minsize(920, 660)
        root.configure(bg=self.BG)
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)
        self._build_header()
        self._build_body()
        self._build_input()
        self._welcome()
        self.entry.focus_set()

    def _build_header(self) -> None:
        header = tk.Frame(self.root, bg=self.NAVY)
        header.grid(row=0, column=0, sticky="ew")
        title = tk.Label(header, text="人工智能基础问答系统", bg=self.NAVY,
                         fg="white", font=("Microsoft YaHei UI", 18, "bold"))
        title.pack(anchor="w", padx=24, pady=14)

    def _build_body(self) -> None:
        body = tk.Frame(self.root, bg=self.BG)
        body.grid(row=1, column=0, sticky="nsew", padx=18, pady=(14, 8))

        wrap = tk.Frame(body, bg="#cfd9e6")
        wrap.pack(side="left", fill="both", expand=True)
        self.chat = tk.Text(wrap, wrap="word", bd=0, bg="white", fg="#1f2937",
                            font=("Microsoft YaHei UI", 10), padx=14, pady=12,
                            spacing1=1, spacing3=1, cursor="arrow",
                            highlightthickness=0)
        scrollbar = tk.Scrollbar(wrap, command=self.chat.yview, bd=0,
                                 highlightthickness=0)
        self.chat.configure(yscrollcommand=scrollbar.set, state="disabled")
        scrollbar.pack(side="right", fill="y", padx=1, pady=1)
        self.chat.pack(side="left", fill="both", expand=True, padx=1, pady=1)
        self.chat.tag_configure(
            "user", foreground="#1d4ed8", font=("Microsoft YaHei UI", 10, "bold"))
        self.chat.tag_configure(
            "bot", foreground="#111827", font=("Microsoft YaHei UI", 10))
        self.chat.tag_configure(
            "meta", foreground="#6b7280", font=("Microsoft YaHei UI", 9))
        self.chat.tag_configure(
            "system", foreground="#64748b", font=("Microsoft YaHei UI", 9))

        side_wrap = tk.Frame(body, bg="#cfd9e6", width=286)
        side_wrap.pack(side="right", fill="y", padx=(14, 0))
        side_wrap.pack_propagate(False)
        side = tk.Frame(side_wrap, bg="white")
        side.pack(fill="both", expand=True, padx=1, pady=1)
        heading = tk.Label(side, text="知识库分类", bg="white", fg=self.NAVY,
                           font=("Microsoft YaHei UI", 11, "bold"))
        heading.pack(anchor="w", padx=14, pady=(12, 4))
        catalog = tk.Text(side, wrap="word", bd=0, bg="white",
                          highlightthickness=0, font=("Microsoft YaHei UI", 8),
                          fg="#334155", padx=14, pady=2, cursor="arrow",
                          spacing1=0, spacing3=0)
        catalog.tag_configure("category", foreground=self.BLUE,
                              font=("Microsoft YaHei UI", 9, "bold"), spacing1=3)
        for category in CATEGORY_ORDER:
            questions = [item for item in KNOWLEDGE_BASE
                         if QUESTION_CATEGORY[item] == category]
            catalog.insert("end", f"{category}（{len(questions)} 题）\n", "category")
            for item in questions:
                catalog.insert("end", f"· {item}\n")
        catalog.configure(state="disabled")
        catalog.pack(fill="both", expand=True, padx=0, pady=(0, 6))

    def _build_input(self) -> None:
        bottom = tk.Frame(self.root, bg=self.BG)
        bottom.grid(row=2, column=0, sticky="ew", padx=18, pady=(0, 10))

        chips = tk.Frame(bottom, bg=self.BG)
        chips.pack(fill="x", pady=(0, 8))
        tk.Label(chips, text="试一试", bg=self.BG, fg="#475569",
                 font=("Microsoft YaHei UI", 9)).pack(side="left", padx=(0, 6))
        for question in QUICK_QUESTIONS:
            button = tk.Button(chips, text=question, bd=0, padx=10, pady=4,
                               bg="#e2ecff", activebackground="#c9dcff",
                               fg="#1d4ed8", relief="flat", cursor="hand2",
                               font=("Microsoft YaHei UI", 9),
                               command=lambda item=question: self.fill(item))
            button.pack(side="left", padx=3)

        row = tk.Frame(bottom, bg=self.BG)
        row.pack(fill="x")
        self.entry = tk.Entry(row, font=("Microsoft YaHei UI", 11), bd=0,
                              relief="flat", bg="white", fg="#111827",
                              insertbackground=self.BLUE, highlightthickness=1,
                              highlightbackground="#cbd5e1",
                              highlightcolor=self.BLUE)
        self.entry.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", self.send)
        self.send_button = tk.Button(
            row, text="发送", command=self.send, bg=self.BLUE, bd=0,
            padx=22, pady=8, activebackground="#1d4ed8", fg="white",
            activeforeground="white", relief="flat", cursor="hand2",
            font=("Microsoft YaHei UI", 10, "bold"))
        self.send_button.pack(side="left")
        self.clear_button = tk.Button(
            row, text="清空", command=self.reset, bg="#e2e8f0", bd=0, padx=16,
            pady=8, activebackground="#cbd5e1", fg="#334155", relief="flat",
            cursor="hand2", font=("Microsoft YaHei UI", 10))
        self.clear_button.pack(side="left", padx=(8, 0))

        self.status = tk.Label(bottom, text="就绪：输入问题后点击“发送”或按回车",
                               bg=self.BG, fg="#64748b", anchor="w",
                               font=("Microsoft YaHei UI", 9))
        self.status.pack(fill="x", pady=(6, 0))

    def _write_chat(self, text: str, tag: str) -> None:
        self.chat.configure(state="normal")
        self.chat.insert("end", text, tag)
        self.chat.configure(state="disabled")
        self.chat.see("end")

    def _welcome(self) -> None:
        self._write_chat(
            "助手：你好！我是 AI 基础问答助手，可以回答人工智能的概念、模型训练、"
            "学习方式和应用技术问题。\n"
            f"      输入问题后按回车即可对话，输入“{EXIT_WORD}”结束；"
            "右侧分类与上方示例可点击填入。\n\n", "system")

    def fill(self, question: str) -> None:
        if self.session.finished:
            return
        self.entry.delete(0, "end")
        self.entry.insert(0, question)
        self.entry.focus_set()

    def send(self, event=None):
        if self.session.finished:
            return "break"
        text = self.entry.get().strip()
        if not text:
            hint = "请输入问题，例如：什么是机器学习？"
            self.status.configure(text=hint, fg="#b45309")
            return "break"
        self.entry.delete(0, "end")
        if text == EXIT_WORD:
            self._write_chat(f"系统：{self.session.finish()}\n"
                             "      提问记录已保存至 "
                             f"output/{self.history_path.name}\n", "system")
            self.session.save_history(self.history_path)
            self._set_finished()
            return "break"
        self._write_chat(f"你：{text}\n", "user")
        result = self.session.ask(text)
        self.last_result = result
        self._write_chat(f"助手：{result['answer']}\n", "bot")
        self._write_chat(f"    ↳ {format_match(result)}\n\n", "meta")
        if result["question"]:
            common = "、".join(sorted(result["common"]))
            self.status.configure(
                text=f"第 {len(self.session.history)} 问命中「{result['question']}」"
                     f"，共同关键词 {common}，交集大小 {result['score']}",
                fg="#0f766e")
        else:
            self.status.configure(
                text=f"第 {len(self.session.history)} 问未命中，返回统一的未匹配答复",
                fg="#b45309")
        return "break"

    def _set_finished(self) -> None:
        self.entry.configure(state="disabled", disabledbackground="#f1f5f9")
        self.send_button.configure(state="disabled")
        self.clear_button.configure(text="重新开始", command=self.reset)
        self.status.configure(
            text=f"会话已结束，共提问 {len(self.session.history)} 次", fg="#64748b")

    def reset(self) -> None:
        self.session = QaSession()
        self.last_result = None
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        self.entry.configure(state="normal")
        self.send_button.configure(state="normal")
        self.clear_button.configure(text="清空", command=self.reset)
        self._welcome()
        self.status.configure(text="已清空会话，可以继续提问", fg="#64748b")
        self.entry.focus_set()

    def on_close(self) -> None:
        if self.session.history:
            self.session.save_history(self.history_path)
        self.root.destroy()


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


def plot_knowledge_overview(
        path: Path = FIG_DIR / "qa_knowledge_overview.png") -> Path:
    """绘制知识库四个分类的问题数与关联关键词数柱状图。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    question_counts = [len(CATEGORY_QUESTIONS[category])
                       for category in CATEGORY_ORDER]
    keyword_counts = [
        len(set().union(*(QUESTION_KEYWORDS[item]
                          for item in CATEGORY_QUESTIONS[category])))
        for category in CATEGORY_ORDER]
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
    positions = list(range(len(CATEGORY_ORDER)))
    width = 0.36
    bars_questions = ax.bar([x - width / 2 for x in positions], question_counts,
                            width, label="问题数", color="#3b82f6")
    bars_keywords = ax.bar([x + width / 2 for x in positions], keyword_counts,
                           width, label="关联关键词数", color="#f59e0b")
    ax.bar_label(bars_questions, padding=2, fontsize=9)
    ax.bar_label(bars_keywords, padding=2, fontsize=9)
    ax.set_xticks(positions)
    ax.set_xticklabels(CATEGORY_ORDER, fontsize=10)
    ax.set_ylabel("数量（个）", fontsize=10)
    ax.set_ylim(0, max(keyword_counts) * 1.2)
    ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="y", color="#e5e7eb", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.95)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def run_gui(history_path: Path = HISTORY_PATH) -> None:
    root = tk.Tk()
    app = QaApp(root, history_path)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


def main() -> None:
    parser = argparse.ArgumentParser(description="实验三 内容1：人工智能基础问答系统")
    parser.add_argument("--demo", action="store_true",
                        help="不打开窗口，运行演示对话并保存记录")
    parser.add_argument("--chart", action="store_true", help="只生成知识库分类概览图")
    args = parser.parse_args()
    if args.demo:
        run_demo()
        return
    plot_knowledge_overview()
    if args.chart:
        print("知识库分类概览图已保存：figures/qa_knowledge_overview.png")
        return
    run_gui()


if __name__ == "__main__":
    main()
