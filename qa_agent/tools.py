"""Agent自定义工具：文档检索、数值计算、本地文件读取、时间查询"""
import os
import ast
import math
import operator
from datetime import datetime
from typing import Type

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field
from langchain_core.callbacks import CallbackManagerForToolRun

from .vectorstore import search_documents


# ---- 文档检索工具 ----
class DocSearchInput(BaseModel):
    query: str = Field(description="要在知识库中检索的问题或关键词")


class DocSearchTool(BaseTool):
    name: str = "document_search"
    description: str = (
        "从本地PDF知识库中检索与问题相关的文档片段。"
        "当用户询问专业知识、文档内容、概念解释时使用此工具。"
    )
    args_schema: Type[BaseModel] = DocSearchInput

    def _run(
        self, query: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> str:
        try:
            docs = search_documents(query, k=4)
        except Exception:
            return "知识库未初始化，请先上传PDF文档"

        if not docs:
            return "未在知识库中找到相关内容。"

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "未知")
            results.append(f"[片段{i}] (来源: {source})\n{doc.page_content}")
        return "\n\n".join(results)


# ---- 数值计算工具 ----
class CalculatorInput(BaseModel):
    expression: str = Field(
        description="要计算的数学表达式，如 '2 + 3 * 4' 或 'sqrt(16)'"
    )


class CalculatorTool(BaseTool):
    name: str = "calculator"
    description: str = (
        "执行数学计算。支持加减乘除、幂运算、开方、三角函数等。"
        "当用户提出需要数值计算的问题时使用此工具。"
    )
    args_schema: Type[BaseModel] = CalculatorInput

    # 安全数学计算：使用 AST 解析替代 eval，防止代码注入
    _SAFE_OPS = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }
    _SAFE_FUNCS = {
        "abs": abs, "round": round, "min": min, "max": max,
        "pow": pow, "sqrt": math.sqrt, "log": math.log,
        "log10": math.log10, "sin": math.sin, "cos": math.cos,
        "tan": math.tan, "pi": math.pi, "e": math.e,
        "ceil": math.ceil, "floor": math.floor,
    }

    def _safe_eval_node(self, node):
        if isinstance(node, ast.Expression):
            return self._safe_eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in self._SAFE_OPS:
                raise ValueError(f"不支持的运算符: {op_type.__name__}")
            return self._SAFE_OPS[op_type](
                self._safe_eval_node(node.left),
                self._safe_eval_node(node.right),
            )
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in self._SAFE_OPS:
                raise ValueError(f"不支持的运算符: {op_type.__name__}")
            return self._SAFE_OPS[op_type](self._safe_eval_node(node.operand))
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in self._SAFE_FUNCS:
                args = [self._safe_eval_node(a) for a in node.args]
                return self._SAFE_FUNCS[node.func.id](*args)
            raise ValueError(f"不支持的函数调用")
        raise ValueError(f"不支持的表达式: {type(node).__name__}")

    def _safe_calculate(self, expression: str):
        tree = ast.parse(expression, mode="eval")
        return self._safe_eval_node(tree)

    def _run(
        self, expression: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> str:
        try:
            result = self._safe_calculate(expression)
            if result is None or (isinstance(result, float) and not (result == result)):
                return "计算错误"
            return f"计算结果: {expression} = {result}"
        except ZeroDivisionError:
            return "计算错误：除数不能为零"
        except Exception:
            return "计算错误"


# ---- 本地文件读取工具 ----
class FileReadInput(BaseModel):
    file_path: str = Field(description="要读取的文件路径")


class FileReadTool(BaseTool):
    name: str = "file_reader"
    description: str = (
        "读取本地文件内容。支持txt、csv、json、md等文本文件。"
        "当用户要求查看某个文件的内容时使用此工具。"
    )
    args_schema: Type[BaseModel] = FileReadInput
    base_dir: str = os.path.join(os.path.dirname(__file__), "..", "data", "files")

    def _run(
        self, file_path: str, run_manager: CallbackManagerForToolRun | None = None
    ) -> str:
        # 拒绝绝对路径和包含盘符的路径
        if os.path.isabs(file_path) or (len(file_path) >= 2 and file_path[1] == ":"):
            return "安全限制：不允许使用绝对路径。"
        # 拒绝路径穿越
        if ".." in file_path:
            return "安全限制：不允许路径穿越。"
        full_path = os.path.normpath(os.path.join(self.base_dir, file_path))
        base = os.path.normpath(self.base_dir)
        # 双重校验：startswith + 确保在同一目录下
        if not full_path.startswith(base + os.sep) and full_path != base:
            return "安全限制：不允许访问该路径。"
        if not os.path.exists(full_path):
            return f"文件不存在: {file_path}"
        if not os.path.isfile(full_path):
            return f"不是文件: {file_path}"
        try:
            with open(full_path, "r", encoding="utf-8") as f:
                content = f.read(10000)
            if len(content) >= 10000:
                content += "\n... (内容已截断)"
            return content
        except Exception:
            return "读取文件出错"


# ---- 时间查询工具 ----
class TimeQueryInput(BaseModel):
    dummy: str = Field(default="", description="不需要输入参数")


class TimeQueryTool(BaseTool):
    name: str = "get_current_time"
    description: str = (
        "获取当前的日期和时间。当用户询问今天星期几、现在几点、"
        "当前日期等时间相关问题时使用此工具。"
    )
    args_schema: Type[BaseModel] = TimeQueryInput

    def _run(
        self, dummy: str = "", run_manager: CallbackManagerForToolRun | None = None, **kwargs
    ) -> str:
        now = datetime.now()
        weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
        weekday = weekdays[now.weekday()]
        return f"当前时间: {now.strftime('%Y年%m月%d日 %H:%M:%S')}，{weekday}"


def get_agent_tools() -> list[BaseTool]:
    """获取Agent可用的所有工具"""
    return [DocSearchTool(), CalculatorTool(), FileReadTool(), TimeQueryTool()]
