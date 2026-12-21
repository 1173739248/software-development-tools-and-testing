"""实验三 内容1：AI 基础问答系统的单元测试。

运行：
    python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import content1_ai_qa_system as qa


class KnowledgeBaseTest(unittest.TestCase):
    def test_knowledge_base_size_and_content(self):
        self.assertTrue(15 <= len(qa.KNOWLEDGE_BASE) <= 20)
        self.assertEqual(len(qa.KNOWLEDGE_BASE), 20)
        for question, answer in qa.KNOWLEDGE_BASE.items():
            self.assertTrue(question.endswith("？"), question)
            self.assertGreater(len(answer), 10, question)
        self.assertEqual(set(qa.QUESTION_KEYWORDS), set(qa.KNOWLEDGE_BASE))
        self.assertEqual(set(qa.QUESTION_CATEGORY), set(qa.KNOWLEDGE_BASE))

    def test_keyword_set_and_categories(self):
        self.assertIsInstance(qa.KEYWORD_SET, set)
        self.assertEqual(qa.KEYWORD_SET, set().union(*qa.QUESTION_KEYWORDS.values()))
        self.assertEqual(len(qa.KEYWORD_SET), 42)
        self.assertEqual(set(qa.CATEGORY_QUESTIONS), set(qa.CATEGORY_ORDER))
        counts = {category: len(qa.CATEGORY_QUESTIONS[category])
                  for category in qa.CATEGORY_ORDER}
        self.assertEqual(counts, {"基础概念": 5, "模型与训练": 7,
                                  "学习方式": 4, "应用与技术": 4})
        for keyword, questions in qa.KEYWORD_INDEX.items():
            for question in questions:
                self.assertIn(keyword, qa.QUESTION_KEYWORDS[question])

    def test_build_index_reproducible(self):
        index, keyword_categories, category_questions = qa.build_index(
            qa.QUESTION_KEYWORDS, qa.QUESTION_CATEGORY)
        self.assertEqual(index, qa.KEYWORD_INDEX)
        self.assertEqual(keyword_categories, qa.KEYWORD_CATEGORIES)
        self.assertEqual(category_questions, qa.CATEGORY_QUESTIONS)
        expected_index = {"什么是人工智能？", "人工智能有哪些主要分支？",
                          "Python在人工智能中的作用？"}
        self.assertEqual(qa.KEYWORD_INDEX["人工智能"], expected_index)
        self.assertEqual(qa.KEYWORD_CATEGORIES["人工智能"],
                         {"基础概念", "应用与技术"})


class ExtractKeywordsTest(unittest.TestCase):
    def test_chinese_keywords(self):
        self.assertEqual(qa.extract_keywords("请问什么是人工智能？"), {"人工智能"})
        self.assertEqual(qa.extract_keywords("训练集、验证集和测试集怎么划分"),
                         {"训练集", "验证集", "测试集", "划分"})

    def test_aliases_and_case(self):
        self.assertEqual(qa.extract_keywords("AI 和 ML 有什么区别"),
                         {"人工智能", "机器学习", "区别"})
        self.assertEqual(qa.extract_keywords("GPT 是什么"), {"大语言模型"})
        self.assertEqual(qa.extract_keywords("大模型"), {"大语言模型"})
        self.assertEqual(qa.extract_keywords("NLP"), {"自然语言处理"})
        self.assertEqual(qa.extract_keywords("OpenAI 的人工智能"), {"人工智能"})

    def test_longest_match_masks_shorter_keyword(self):
        self.assertEqual(qa.extract_keywords("什么是无监督学习"), {"无监督学习"})
        self.assertNotIn("监督学习", qa.extract_keywords("什么是无监督学习"))
        self.assertEqual(qa.extract_keywords("监督学习和无监督学习"),
                         {"监督学习", "无监督学习"})

    def test_noise_returns_empty_set(self):
        self.assertEqual(qa.extract_keywords("今天天气怎么样？"), set())
        self.assertEqual(qa.extract_keywords("   "), set())
        self.assertEqual(qa.extract_keywords("帮我写一首诗"), set())


class MatchQuestionTest(unittest.TestCase):
    def test_definition_match(self):
        result = qa.match_question("什么是人工智能？")
        self.assertEqual(result["question"], "什么是人工智能？")
        self.assertEqual(result["answer"], qa.KNOWLEDGE_BASE["什么是人工智能？"])
        self.assertEqual(result["keywords"], {"人工智能"})
        self.assertEqual(result["common"], {"人工智能"})
        self.assertEqual(result["score"], 1)
        self.assertEqual(result["candidate_count"], 3)

    def test_comparison_match(self):
        result = qa.match_question("机器学习和深度学习的区别？")
        self.assertEqual(result["question"], "机器学习和深度学习的区别？")
        self.assertEqual(result["common"], {"机器学习", "深度学习", "区别"})
        self.assertEqual(result["score"], 3)

    def test_python_role_match(self):
        result = qa.match_question("Python在人工智能中有什么作用")
        self.assertEqual(result["question"], "Python在人工智能中的作用？")
        self.assertEqual(result["score"], 3)
        self.assertEqual(result["common"], {"python", "人工智能", "作用"})

    def test_alias_question_match(self):
        self.assertEqual(qa.match_question("AI是什么")["question"],
                         "什么是人工智能？")
        self.assertEqual(qa.match_question("大模型是什么")["question"],
                         "什么是大语言模型？")
        self.assertEqual(qa.match_question("GPT的原理")["question"],
                         "什么是大语言模型？")

    def test_tie_keeps_earlier_question(self):
        result = qa.match_question("什么是深度学习？")
        self.assertEqual(result["question"], "什么是深度学习？")
        self.assertEqual(result["score"], 1)

    def test_every_question_matches_itself(self):
        for question in qa.KNOWLEDGE_BASE:
            with self.subTest(question=question):
                result = qa.match_question(question)
                self.assertEqual(result["question"], question)
                self.assertEqual(result["answer"], qa.KNOWLEDGE_BASE[question])
                self.assertGreater(result["score"], 0)

    def test_unmatched_returns_fallback(self):
        for text in ("今天天气怎么样？", "帮我写一首诗", "你好"):
            with self.subTest(text=text):
                result = qa.match_question(text)
                self.assertIsNone(result["question"])
                self.assertEqual(result["answer"],
                                 "抱歉，未找到相关答案，请尝试其他问题")
                self.assertEqual(result["score"], 0)
                self.assertEqual(result["common"], set())

    def test_index_candidates_match_full_scan(self):
        cases = ("损失函数是什么", "强化学习的奖励", "如何避免过拟合",
                 "无监督学习", "激活函数的作用是什么")
        for text in cases:
            with self.subTest(text=text):
                user_keywords = qa.extract_keywords(text)
                indexed = set()
                for keyword in user_keywords:
                    indexed |= qa.KEYWORD_INDEX.get(keyword, set())
                brute = {item for item in qa.KNOWLEDGE_BASE
                         if user_keywords & qa.QUESTION_KEYWORDS[item]}
                self.assertEqual(indexed, brute)
                best, best_score = None, 0
                for item, keywords in qa.QUESTION_KEYWORDS.items():
                    score = len(user_keywords & keywords)
                    if score > best_score:
                        best, best_score = item, score
                result = qa.match_question(text)
                self.assertEqual((result["question"], result["score"]),
                                 (best, best_score))


class QaSessionTest(unittest.TestCase):
    def test_history_records_each_question(self):
        session = qa.QaSession()
        first = session.ask("什么是神经网络？")
        second = session.ask("今天天气怎么样？")
        third = session.ask(" 什么是过拟合？如何避免？ ")
        self.assertEqual(first["question"], "什么是神经网络？")
        self.assertIsNone(second["question"])
        self.assertEqual(third["question"], "什么是过拟合？如何避免？")
        self.assertEqual(len(session.history), 3)
        self.assertEqual(
            [item["question"] for item in session.history],
            ["什么是神经网络？", "今天天气怎么样？", "什么是过拟合？如何避免？"])
        self.assertEqual([item["matched"] for item in session.history],
                         ["什么是神经网络？", None, "什么是过拟合？如何避免？"])
        self.assertEqual([item["score"] for item in session.history], [1, 0, 2])

    def test_finish_message_and_save_history(self):
        session = qa.QaSession()
        session.ask("什么是梯度下降？")
        session.ask("你好")
        message = session.finish()
        self.assertTrue(session.finished)
        self.assertEqual(message, "对话结束，本次共提问 2 次。")
        with tempfile.TemporaryDirectory() as directory:
            path = session.save_history(Path(directory) / "history.txt")
            text = path.read_text(encoding="utf-8")
            self.assertIn("序号\t用户提问\t匹配问题\t共同关键词\t交集大小", text)
            self.assertIn("1\t什么是梯度下降？\t什么是梯度下降？\t梯度下降\t1", text)
            self.assertIn("2\t你好\t无\t无\t0", text)


class QaAppTest(unittest.TestCase):
    def test_gui_send_exit_and_reset(self):
        import tkinter as tk
        with tempfile.TemporaryDirectory() as directory:
            history_path = Path(directory) / "history.txt"
            root = tk.Tk()
            root.withdraw()
            try:
                app = qa.QaApp(root, history_path)
                app.entry.insert(0, "什么是损失函数？")
                app.send()
                self.assertEqual(app.last_result["question"], "什么是损失函数？")
                self.assertEqual(len(app.session.history), 1)
                self.assertIn("第 1 问命中", app.status.cget("text"))

                app.entry.delete(0, "end")
                app.entry.insert(0, "退出")
                app.send()
                self.assertTrue(app.session.finished)
                self.assertEqual(len(app.session.history), 1)
                self.assertEqual(str(app.entry.cget("state")), "disabled")
                self.assertTrue(history_path.exists())
                text = history_path.read_text(encoding="utf-8")
                self.assertIn("什么是损失函数？", text)

                app.reset()
                self.assertFalse(app.session.finished)
                self.assertEqual(app.session.history, [])
                self.assertEqual(str(app.entry.cget("state")), "normal")
            finally:
                root.destroy()


if __name__ == "__main__":
    unittest.main(verbosity=2)
