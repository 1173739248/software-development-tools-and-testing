# 实验三 软件开发工具与测试

环境：Python 3.9+（标准库 tkinter、unittest）、matplotlib、Git。

## 运行

```bat
python content1_ai_qa_system.py           # 生成知识库概览图并打开问答窗口
python content1_ai_qa_system.py --demo    # 不打开窗口，运行演示对话并保存记录
python content1_ai_qa_system.py --chart   # 只生成知识库分类概览图
```

窗口内输入问题后按回车或点击“发送”，可连续提问；输入“退出”结束对话，提问记录保存到 `output/qa_session_history.txt`。点击示例问题可快速填入输入框，“清空”可重新开始。

## 测试

```bat
python -m unittest discover -s tests -v
```

## 文件

- `content1_ai_qa_system.py`：知识库（20个问题、42个关键词、4个分类）、关键词提取与交集匹配、tkinter问答界面、演示与图表
- `tests/test_ai_qa_system.py`：知识库、关键词提取、匹配逻辑、无匹配答复、会话记录与界面的单元测试
- `figures/`：知识库分类概览图、问答界面截图
- `output/`：演示对话记录、单元测试结果、界面会话提问记录
