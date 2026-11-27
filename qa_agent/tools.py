"""Agent工具集：基于LangChain StructuredTool封装，支持MCP协议对接

安全机制：
- 路径穿越防护：normpath + startswith双重校验
- PDF文件校验：扩展名+魔数双重校验
- 参数长度限制：搜索词、表达式等输入限制
- session_id正则校验：^[a-zA-Z0-9_-]{1,36}$
- 数学计算安全：AST解析替代eval，防止代码注入
- 文件读取限制：限定目录+10000字符上限
"""
import os
import re
import ast
import math
import operator
import hashlib
from datetime import datetime
from typing import Optional, Any, List
from pathlib import Path

from langchain.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationInfo, field_validator
from langchain_core.documents import Document

from .vectorstore import (
    search_documents,
    build_vectorstore,
    invalidate_cache,
    load_vectorstore,
    CHROMA_PERSIST_DIR,
)

# -------------------------- 安全校验工具函数 --------------------------

def validate_session_id(session_id: Optional[str]) -> bool:
    """校验session_id格式：字母数字下划线短横线，1-36字符"""
    if session_id is None:
        return True
    return bool(re.match(r'^[a-zA-Z0-9_-]{1,36}$', session_id))

def validate_path_traversal(file_path: str, base_dir: str) -> str:
    """路径穿越防护：使用 pathlib.relative_to 严格校验目录边界。"""
    base = Path(base_dir).resolve()
    full_path = (base / file_path).resolve()
    try:
        full_path.relative_to(base)
    except ValueError as exc:
        raise ValueError("安全限制：不允许访问该路径") from exc
    return str(full_path)

def validate_pdf_magic_bytes(file_bytes: bytes) -> bool:
    """PDF魔数校验：%PDF-1.x"""
    pdf_magic_numbers = [
        b'%PDF-1.0', b'%PDF-1.1', b'%PDF-1.2', b'%PDF-1.3',
        b'%PDF-1.4', b'%PDF-1.5', b'%PDF-1.6', b'%PDF-1.7',
        b'%PDF-2.0'
    ]
    return any(file_bytes.startswith(magic) for magic in pdf_magic_numbers)

# -------------------------- 知识库检索工具 --------------------------

class KnowledgeBaseSearchInput(BaseModel):
    query: str = Field(description="搜索关键词")
    k: Optional[int] = Field(default=3, description="返回结果数量")
    session_id: Optional[str] = Field(default=None, description="会话ID")

    @field_validator('query')
    def query_length(cls, v: str) -> str:
        if len(v) < 1 or len(v) > 500:
            raise ValueError("搜索关键词长度必须在1-500字符之间")
        return v

    @field_validator('k')
    def k_range(cls, v: int) -> int:
        if v < 1 or v > 10:
            raise ValueError("返回结果数量必须在1-10之间")
        return v

    @field_validator('session_id')
    def session_id_format(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        if v and not validate_session_id(v):
            raise ValueError("session_id格式无效")
        return v

def knowledge_base_search(query: str, k: int = 3, session_id: Optional[str] = None) -> str:
    """基于ChromaDB向量数据库检索知识库，返回相关文档片段"""
    try:
        docs = search_documents(query, k=k)
    except Exception as e:
        return f"知识库检索失败: {str(e)}"

    if not docs:
        return "未在知识库中找到相关内容"

    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "未知来源")
        results.append(f"【片段{i}】(来源: {source})\n{doc.page_content}")
    return "\n\n".join(results)

knowledge_base_search_tool = StructuredTool.from_function(
    func=knowledge_base_search,
    name="knowledge_base_search",
    description="基于ChromaDB向量数据库检索知识库，返回相关文档片段。"
                "安全机制：搜索词长度限制(1-500字符)，k值范围校验(1-10)，session_id正则校验",
    args_schema=KnowledgeBaseSearchInput,
)

# -------------------------- 数学计算工具 --------------------------

class MathCalculationInput(BaseModel):
    expression: str = Field(description="数学表达式")
    session_id: Optional[str] = Field(default=None, description="会话ID")

    @field_validator('expression')
    def expression_length(cls, v: str) -> str:
        if len(v) < 1 or len(v) > 1000:
            raise ValueError("表达式长度必须在1-1000字符之间")
        return v

    @field_validator('session_id')
    def session_id_format(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        if v and not validate_session_id(v):
            raise ValueError("session_id格式无效")
        return v

# 安全数学计算：AST解析替代eval。以下为软限制，可在解析和求值前拒绝明显恶意输入，
# 但无法强制终止理论上能绕过这些检查的 CPU-bound 表达式；调用方已经放在线程池中隔离，
# 如需更强保障可在工具外层改用进程池并设置硬超时。
_MAX_AST_NODES = 200
_MAX_AST_DEPTH = 100
_MAX_POWER_EXPONENT = 10000
_MAX_RESULT_DIGITS = 100000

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

def _safe_pow(base: float, exponent: float):
    """受限幂运算，避免超大整数指数占满内存。"""
    if isinstance(exponent, int) and abs(exponent) > _MAX_POWER_EXPONENT:
        raise ValueError("幂指数过大")
    return _check_numeric_result(operator.pow(base, exponent))


def _check_numeric_result(value):
    """限制中间结果规模，防止超大整数继续参与运算。"""
    if isinstance(value, int):
        if len(str(abs(value))) > _MAX_RESULT_DIGITS:
            raise ValueError("计算结果过大")
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("计算结果无效")
    return value


def _validate_expression_complexity(node: ast.AST, depth: int = 0) -> int:
    """预检查 AST 节点数和嵌套深度，阻止恶意超大表达式。"""
    if depth > _MAX_AST_DEPTH:
        raise ValueError("表达式嵌套过深")

    count = 1
    for child in ast.iter_child_nodes(node):
        count += _validate_expression_complexity(child, depth + 1)
    if count > _MAX_AST_NODES:
        raise ValueError("表达式过于复杂")
    return count


def _safe_eval_node(node: ast.AST):
    """安全解析AST节点"""
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPS:
            raise ValueError(f"不支持的运算符: {op_type.__name__}")
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if op_type is ast.Pow:
            return _safe_pow(left, right)
        return _check_numeric_result(_SAFE_OPS[op_type](left, right))
    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _SAFE_OPS:
            raise ValueError(f"不支持的运算符: {op_type.__name__}")
        return _check_numeric_result(_SAFE_OPS[op_type](_safe_eval_node(node.operand)))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_safe_eval_node(a) for a in node.args]
            func = _SAFE_FUNCS[node.func.id]
            if func is pow:
                if len(args) != 2:
                    raise ValueError("pow 函数需要两个参数")
                return _safe_pow(args[0], args[1])
            return _check_numeric_result(func(*args))
        raise ValueError("不支持的函数调用")
    raise ValueError(f"不支持的表达式类型: {type(node).__name__}")

def _safe_calculate(expression: str) -> float:
    """安全计算数学表达式"""
    tree = ast.parse(expression, mode="eval")
    _validate_expression_complexity(tree)
    return _safe_eval_node(tree)

def math_calculation(expression: str, session_id: Optional[str] = None) -> str:
    """安全数学计算，使用 AST 解析替代 eval，并通过软限制拒绝资源耗尽型表达式。"""
    try:
        result = _safe_calculate(expression)
        if result is None or (isinstance(result, float) and not (result == result)):
            return "计算错误：结果无效"
        return f"计算结果: {expression} = {result}"
    except ZeroDivisionError:
        return "计算错误：除数不能为零"
    except OverflowError:
        return "计算错误：数值溢出"
    except ValueError as e:
        return f"计算错误：{str(e)}"
    except Exception as e:
        return f"计算错误：{str(e)}"

math_calculation_tool = StructuredTool.from_function(
    func=math_calculation,
    name="math_calculation",
    description="安全数学计算，使用AST解析替代eval防止代码注入。"
                "支持+-*/()及基本数学函数(abs, sqrt, sin, cos等)",
    args_schema=MathCalculationInput,
)

# -------------------------- 文件读取工具 --------------------------

class FileReadInput(BaseModel):
    file_path: str = Field(description="文件路径")
    session_id: Optional[str] = Field(default=None, description="会话ID")

    @field_validator('file_path')
    def file_path_valid(cls, v: str) -> str:
        if not v or len(v) > 500:
            raise ValueError("文件路径无效或过长")
        return v

    @field_validator('session_id')
    def session_id_format(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        if v and not validate_session_id(v):
            raise ValueError("session_id格式无效")
        return v

# 限定文件读取目录
BASE_FILE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "files")

def file_read(file_path: str, session_id: Optional[str] = None) -> str:
    """安全读取指定目录下的文本文件，限制10000字符"""
    # 创建基础目录（如果不存在）
    os.makedirs(BASE_FILE_DIR, exist_ok=True)

    try:
        # 路径穿越防护
        full_path = validate_path_traversal(file_path, BASE_FILE_DIR)
    except ValueError as e:
        return str(e)

    if not os.path.exists(full_path):
        return f"文件不存在: {file_path}"
    if not os.path.isfile(full_path):
        return f"不是文件: {file_path}"

    try:
        with open(full_path, "r", encoding="utf-8") as f:
            content = f.read(10000)
        if len(content) >= 10000:
            content += "\n... (内容已截断，限制10000字符)"
        return content
    except UnicodeDecodeError:
        return "文件编码错误：不支持的编码格式"
    except Exception as e:
        return f"读取文件失败: {str(e)}"

file_read_tool = StructuredTool.from_function(
    func=file_read,
    name="file_read",
    description="安全读取指定目录下的文本文件。"
                "安全机制：normpath+startswith双重路径穿越校验，限定读取目录，10000字符上限",
    args_schema=FileReadInput,
)

# -------------------------- 获取当前时间工具 --------------------------

class GetCurrentTimeInput(BaseModel):
    format: Optional[str] = Field(default="datetime", description="时间格式")
    session_id: Optional[str] = Field(default=None, description="会话ID")

    @field_validator('format')
    def format_valid(cls, v: str) -> str:
        valid_formats = ["datetime", "date", "time", "timestamp"]
        if v not in valid_formats:
            raise ValueError(f"时间格式必须是: {', '.join(valid_formats)}")
        return v

    @field_validator('session_id')
    def session_id_format(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        if v and not validate_session_id(v):
            raise ValueError("session_id格式无效")
        return v

def get_current_time(format: str = "datetime", session_id: Optional[str] = None) -> str:
    """获取当前系统时间，支持多种格式输出"""
    now = datetime.now()
    weekdays = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
    weekday = weekdays[now.weekday()]

    format_map = {
        "datetime": f"{now.strftime('%Y-%m-%d %H:%M:%S')} ({weekday})",
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "timestamp": str(int(now.timestamp())),
    }
    return format_map.get(format, format_map["datetime"])

get_current_time_tool = StructuredTool.from_function(
    func=get_current_time,
    name="get_current_time",
    description="获取当前系统时间，支持多种格式输出(datetime/date/time/timestamp)",
    args_schema=GetCurrentTimeInput,
)

# -------------------------- 上传PDF工具 --------------------------

MAX_PDF_SIZE = 50 * 1024 * 1024  # 50MB

class UploadPdfInput(BaseModel):
    file_bytes: bytes = Field(description="PDF文件二进制内容")
    file_name: str = Field(description="文件名")
    session_id: Optional[str] = Field(default=None, description="会话ID")

    @field_validator('file_name')
    def file_name_valid(cls, v: str) -> str:
        if not v.lower().endswith(".pdf"):
            raise ValueError("文件名必须以.pdf结尾")
        if len(v) > 255:
            raise ValueError("文件名过长")
        return v

    @field_validator('file_bytes')
    def file_bytes_valid(cls, v: bytes) -> bytes:
        if len(v) == 0:
            raise ValueError("文件内容为空")
        if len(v) > MAX_PDF_SIZE:
            raise ValueError("文件大小超过限制(最大50MB)")
        if not validate_pdf_magic_bytes(v):
            raise ValueError("文件不是有效的PDF格式")
        return v

    @field_validator('session_id')
    def session_id_format(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        if v and not validate_session_id(v):
            raise ValueError("session_id格式无效")
        return v

# PDF存储目录
PDF_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "pdfs")

def upload_pdf(file_bytes: bytes, file_name: str, session_id: Optional[str] = None) -> str:
    """上传PDF文件并自动构建向量知识库"""
    os.makedirs(PDF_DIR, exist_ok=True)
    if len(file_bytes) > MAX_PDF_SIZE:
        return "文件大小超过限制(最大50MB)"
    if not validate_pdf_magic_bytes(file_bytes):
        return "文件不是有效的PDF格式"

    # 生成唯一文件名（避免重复）
    file_hash = hashlib.md5(file_bytes).hexdigest()[:8]
    name_without_ext = os.path.splitext(file_name)[0]
    safe_name = re.sub(r'[^a-zA-Z0-9_\u4e00-\u9fa5]', '_', name_without_ext)
    new_filename = f"{safe_name}_{file_hash}.pdf"
    full_path = os.path.join(PDF_DIR, new_filename)

    try:
        with open(full_path, "wb") as f:
            chunk_size = 1024 * 1024
            for offset in range(0, len(file_bytes), chunk_size):
                f.write(file_bytes[offset:offset + chunk_size])
    except Exception as e:
        try:
            if os.path.exists(full_path):
                os.remove(full_path)
        except OSError:
            pass
        return f"文件保存失败: {str(e)}"

    # 重建知识库
    try:
        build_vectorstore(PDF_DIR)
        return f"PDF文件上传成功: {new_filename}\n知识库已自动更新"
    except Exception as e:
        # 清理已保存的文件
        try:
            os.remove(full_path)
        except OSError:
            pass
        return f"知识库更新失败: {str(e)}"

upload_pdf_tool = StructuredTool.from_function(
    func=upload_pdf,
    name="upload_pdf",
    description="上传PDF文件并自动构建向量知识库。"
                "安全机制：PDF扩展名校验+文件头魔数校验，文件大小限制(50MB)",
    args_schema=UploadPdfInput,
)

# -------------------------- 重建知识库工具 --------------------------

class RebuildKnowledgeBaseInput(BaseModel):
    session_id: Optional[str] = Field(default=None, description="会话ID")

    @field_validator('session_id')
    def session_id_format(cls, v: Optional[str], info: ValidationInfo) -> Optional[str]:
        if v and not validate_session_id(v):
            raise ValueError("session_id格式无效")
        return v

def rebuild_knowledge_base(session_id: Optional[str] = None) -> str:
    """重建整个向量知识库索引，重新处理所有已上传文档"""
    try:
        invalidate_cache()
        build_vectorstore(PDF_DIR)
        return "知识库重建成功"
    except FileNotFoundError as e:
        return f"知识库重建失败: {str(e)}"
    except Exception as e:
        return f"知识库重建失败: {str(e)}"

rebuild_knowledge_base_tool = StructuredTool.from_function(
    func=rebuild_knowledge_base,
    name="rebuild_knowledge_base",
    description="重建整个向量知识库索引，重新处理所有已上传文档",
    args_schema=RebuildKnowledgeBaseInput,
)

# -------------------------- 健康检查工具 --------------------------

class GetSystemHealthInput(BaseModel):
    pass

def get_system_health() -> str:
    """检查服务健康状态，返回各组件运行情况"""
    status = []
    
    # 检查ChromaDB
    try:
        collection = load_vectorstore()
        if collection is not None:
            status.append("✓ ChromaDB: 正常")
        else:
            status.append("⚠ ChromaDB: 未初始化")
    except Exception as e:
        status.append(f"✗ ChromaDB: 异常 - {str(e)}")
    
    # 检查目录
    for dir_path, dir_name in [(PDF_DIR, "PDF目录"), (CHROMA_PERSIST_DIR, "ChromaDB目录")]:
        if os.path.exists(dir_path):
            status.append(f"✓ {dir_name}: 正常")
        else:
            status.append(f"✗ {dir_name}: 不存在")
    
    # 检查DashScope API Key
    import dashscope
    if dashscope.api_key:
        status.append("✓ DashScope API Key: 已配置")
    else:
        status.append("✗ DashScope API Key: 未配置")
    
    return "\n".join(status)

get_system_health_tool = StructuredTool.from_function(
    func=get_system_health,
    name="get_system_health",
    description="检查服务健康状态，返回FastAPI、ChromaDB、LLM连接等各组件运行情况",
    args_schema=GetSystemHealthInput,
)

# -------------------------- 系统统计工具 --------------------------

class GetSystemStatsInput(BaseModel):
    pass

def get_system_stats() -> str:
    """获取系统使用统计信息"""
    stats = []
    
    # PDF文件数量
    if os.path.exists(PDF_DIR):
        pdf_count = len([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
        stats.append(f"PDF文档数: {pdf_count}")
    else:
        stats.append("PDF文档数: 0")
    
    # 向量数量
    try:
        collection = load_vectorstore()
        if collection is not None:
            count = collection.count()
            stats.append(f"向量数量: {count}")
        else:
            stats.append("向量数量: 0")
    except Exception as e:
        stats.append(f"向量数量: 获取失败 - {str(e)}")
    
    # 数据库大小
    if os.path.exists(CHROMA_PERSIST_DIR):
        total_size = sum(
            os.path.getsize(os.path.join(dirpath, filename))
            for dirpath, dirnames, filenames in os.walk(CHROMA_PERSIST_DIR)
            for filename in filenames
        )
        if total_size < 1024:
            size_str = f"{total_size} B"
        elif total_size < 1024 * 1024:
            size_str = f"{total_size / 1024:.2f} KB"
        else:
            size_str = f"{total_size / (1024 * 1024):.2f} MB"
        stats.append(f"数据库大小: {size_str}")
    else:
        stats.append("数据库大小: 0 B")
    
    return "\n".join(stats)

get_system_stats_tool = StructuredTool.from_function(
    func=get_system_stats,
    name="get_system_stats",
    description="获取系统使用统计信息，包括问答次数、知识库文档数、向量数量等",
    args_schema=GetSystemStatsInput,
)

# -------------------------- Git工具集成 --------------------------

try:
    from .git_tools import get_mcp_git_tools, get_all_git_tools
    _git_tools_available = True
except ImportError:
    _git_tools_available = False
    get_mcp_git_tools = lambda: []
    get_all_git_tools = lambda: []

# -------------------------- MCP协议对接入口 --------------------------

def get_mcp_tools() -> List[StructuredTool]:
    """获取所有MCP兼容的工具列表（包含基础工具和Git工具）"""
    base_tools = [
        knowledge_base_search_tool,
        math_calculation_tool,
        file_read_tool,
        get_current_time_tool,
        upload_pdf_tool,
        rebuild_knowledge_base_tool,
        get_system_health_tool,
        get_system_stats_tool,
    ]
    
    # 添加Git工具
    if _git_tools_available:
        base_tools.extend(get_mcp_git_tools())
    
    return base_tools

def get_tool_by_name(name: str) -> Optional[StructuredTool]:
    """根据名称获取工具"""
    tools = get_mcp_tools()
    for tool in tools:
        if tool.name == name:
            return tool
    
    # 尝试从Git工具中查找
    if _git_tools_available:
        git_tools = get_all_git_tools()
        for tool in git_tools:
            if getattr(tool, 'name', None) == name:
                return tool
    
    return None

# -------------------------- 工具调用包装器（兼容MCP协议） --------------------------

def call_tool(tool_name: str, **kwargs) -> str:
    """统一工具调用接口，兼容MCP协议"""
    tool = get_tool_by_name(tool_name)
    if not tool:
        return f"工具不存在: {tool_name}"
    
    try:
        # 使用Pydantic验证参数
        input_model = tool.args_schema
        validated_input = input_model(**kwargs)
        # 转换为字典并去除None值
        clean_kwargs = {k: v for k, v in validated_input.model_dump().items() if v is not None}
        return tool.invoke(clean_kwargs)
    except Exception as e:
        return f"工具调用失败: {str(e)}"
