"""Git工具集：基于LangChain @tool装饰器封装，支持MCP协议对接

安全机制：
- 工作目录锁定：限定只能在指定目录操作
- 路径穿越防护：normpath + startswith双重校验
- 只读/修改工具分离：明确区分安全级别
- 高危命令黑名单：禁止危险操作
- 全局开关控制：可一键禁用修改类操作
"""
import os
import re
import subprocess
from typing import Optional, List, Dict
from pathlib import Path

from langchain.tools import tool
from pydantic import BaseModel, Field, field_validator

# -------------------------- 安全配置 --------------------------

# 工作目录锁定（默认项目根目录）
GIT_WORK_DIR = os.path.join(os.path.dirname(__file__), "..")

# 全局开关：是否允许修改类操作。默认禁用，需管理员显式开启。
ALLOW_GIT_MODIFICATIONS = False

# 高危命令序列，按 token 精确匹配，避免 commit message 等自由文本误伤。
DANGEROUS_COMMAND_SEQUENCES = {
    ("git", "reset", "--hard"),
    ("git", "clean", "-f"),
    ("git", "clean", "-df"),
    ("git", "push", "--force"),
    ("git", "push", "-f"),
    ("git", "rebase"),
    ("git", "cherry-pick"),
    ("git", "revert"),
}

# -------------------------- 安全校验工具函数 --------------------------

def validate_git_work_dir(repo_path: str) -> str:
    """工作目录锁定校验"""
    base = Path(GIT_WORK_DIR).resolve()
    full_path = (base / repo_path).resolve()
    try:
        full_path.relative_to(base)
    except ValueError as exc:
        raise ValueError("安全限制：不允许访问该目录") from exc
    if not full_path.is_dir():
        raise ValueError(f"目录不存在: {full_path}")
    return str(full_path)

def validate_git_repo(repo_path: str) -> str:
    """校验是否为有效的Git仓库"""
    full_path = validate_git_work_dir(repo_path)
    git_dir = os.path.join(full_path, ".git")
    if not os.path.isdir(git_dir):
        raise ValueError(f"不是有效的Git仓库: {full_path}")
    return full_path

def validate_git_path_within_cwd(cwd: str, file_path: str) -> str:
    """校验仓库内文件路径，禁止目录穿越。"""
    base = Path(cwd).resolve()
    candidate = (base / file_path).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise ValueError("安全限制：不允许访问该文件") from exc
    return str(candidate)

_VALUE_CONSUMING_OPTIONS = {"-m", "--message", "-F", "--file"}


def _tokens_for_blacklist(args: List[str]) -> List[str]:
    """构造用于黑名单匹配的 token，跳过自由文本参数值。"""
    tokens = ["git"] + [str(arg) for arg in args]
    filtered: List[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        filtered.append(token)
        if token in _VALUE_CONSUMING_OPTIONS and index + 1 < len(tokens):
            index += 2
        else:
            index += 1
    return filtered


def check_blacklist(args: List[str]) -> None:
    """按连续 token 序列检查高危命令，不用字符串子串匹配。"""
    tokens = [token.lower() for token in _tokens_for_blacklist(args)]
    for dangerous in DANGEROUS_COMMAND_SEQUENCES:
        pattern = list(dangerous)
        for start in range(len(tokens) - len(pattern) + 1):
            if tokens[start:start + len(pattern)] == pattern:
                raise ValueError(f"禁止执行高危命令: {' '.join(dangerous)}")

def check_modification_allowed() -> None:
    """检查是否允许修改操作"""
    if not ALLOW_GIT_MODIFICATIONS:
        raise ValueError("Git修改操作已被管理员禁用")

def run_git_command(args: List[str], cwd: str) -> str:
    """执行Git命令并返回结果"""
    try:
        check_blacklist(args)
        result = subprocess.run(
            ["git"] + args,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return result.stdout.strip()
    except ValueError as e:
        return str(e)
    except subprocess.CalledProcessError as e:
        return f"命令执行失败: {e.stderr.strip()}"
    except subprocess.TimeoutExpired:
        return "命令执行超时"
    except Exception as e:
        return f"执行错误: {str(e)}"

# -------------------------- Git只读工具（安全） --------------------------

@tool("git_status")
def git_status(repo_path: str = ".") -> str:
    """获取Git仓库状态（只读）"""
    """获取Git仓库状态
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        
    Returns:
        Git状态信息
    """
    try:
        cwd = validate_git_repo(repo_path)
        return run_git_command(["status"], cwd)
    except ValueError as e:
        return str(e)

@tool("git_log")
def git_log(repo_path: str = ".", max_entries: int = 10) -> str:
    """获取提交日志（只读）"""
    """获取提交日志
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        max_entries: 最大返回条目数，默认10条
        
    Returns:
        提交日志列表
    """
    try:
        cwd = validate_git_repo(repo_path)
        if max_entries < 1:
            max_entries = 1
        if max_entries > 50:
            max_entries = 50
        return run_git_command(["log", f"--oneline", f"-{max_entries}"], cwd)
    except ValueError as e:
        return str(e)

@tool("git_diff")
def git_diff(repo_path: str = ".", file_path: Optional[str] = None) -> str:
    """查看文件差异（只读）"""
    """查看文件差异
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        file_path: 可选，指定文件名，不指定则查看所有差异
        
    Returns:
        文件差异内容
    """
    try:
        cwd = validate_git_repo(repo_path)
        args = ["diff"]
        if file_path:
            # 验证文件路径安全
            validate_git_path_within_cwd(cwd, file_path)
            args.append(file_path)
        return run_git_command(args, cwd)
    except ValueError as e:
        return str(e)

@tool("git_branch")
def git_branch(repo_path: str = ".", all: bool = False) -> str:
    """列出分支（只读）"""
    """列出分支
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        all: 是否显示所有分支（包括远程），默认False
        
    Returns:
        分支列表
    """
    try:
        cwd = validate_git_repo(repo_path)
        args = ["branch"]
        if all:
            args.append("-a")
        return run_git_command(args, cwd)
    except ValueError as e:
        return str(e)

@tool("git_show")
def git_show(repo_path: str = ".", commit_hash: Optional[str] = None) -> str:
    """查看提交详情（只读）"""
    """查看提交详情
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        commit_hash: 可选，提交哈希值，不指定则查看最近一次提交
        
    Returns:
        提交详情
    """
    try:
        cwd = validate_git_repo(repo_path)
        args = ["show"]
        if commit_hash:
            # 验证提交哈希格式
            if not re.match(r'^[0-9a-fA-F]{4,40}$', commit_hash):
                return "无效的提交哈希格式"
            args.append(commit_hash)
        return run_git_command(args, cwd)
    except ValueError as e:
        return str(e)

@tool("git_stash_list")
def git_stash_list(repo_path: str = ".") -> str:
    """查看暂存列表（只读）"""
    """查看暂存列表
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        
    Returns:
        暂存列表
    """
    try:
        cwd = validate_git_repo(repo_path)
        return run_git_command(["stash", "list"], cwd)
    except ValueError as e:
        return str(e)

@tool("git_remote")
def git_remote(repo_path: str = ".") -> str:
    """查看远程仓库配置（只读）"""
    """查看远程仓库配置
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        
    Returns:
        远程仓库列表
    """
    try:
        cwd = validate_git_repo(repo_path)
        return run_git_command(["remote", "-v"], cwd)
    except ValueError as e:
        return str(e)

@tool("git_tag")
def git_tag(repo_path: str = ".") -> str:
    """查看标签列表（只读）"""
    """查看标签列表
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        
    Returns:
        标签列表
    """
    try:
        cwd = validate_git_repo(repo_path)
        return run_git_command(["tag"], cwd)
    except ValueError as e:
        return str(e)

# -------------------------- Git修改工具（高危） --------------------------

@tool("git_add")
def git_add(repo_path: str = ".", file_path: str = ".") -> str:
    """添加文件到暂存区（修改操作）"""
    """添加文件到暂存区
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        file_path: 要添加的文件路径，默认为全部（.）
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        # 验证文件路径安全
        if file_path != ".":
            validate_git_path_within_cwd(cwd, file_path)
        
        return run_git_command(["add", file_path], cwd)
    except ValueError as e:
        return str(e)

@tool("git_commit")
def git_commit(repo_path: str = ".", message: str = "Update") -> str:
    """提交更改（修改操作）"""
    """提交更改
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        message: 提交消息，默认为"Update"
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        if not message or len(message.strip()) == 0:
            return "提交消息不能为空"
        if len(message) > 500:
            return "提交消息过长（最大500字符）"
        
        return run_git_command(["commit", "-m", message], cwd)
    except ValueError as e:
        return str(e)

@tool("git_pull")
def git_pull(repo_path: str = ".", remote: str = "origin", branch: str = "main") -> str:
    """拉取远程更新（修改操作）"""
    """拉取远程更新
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        remote: 远程仓库名称，默认为origin
        branch: 分支名称，默认为main
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        # 验证远程和分支名称安全
        if not re.match(r'^[a-zA-Z0-9_-]+$', remote):
            return "无效的远程仓库名称"
        if not re.match(r'^[a-zA-Z0-9/_-]+$', branch):
            return "无效的分支名称"
        
        return run_git_command(["pull", remote, branch], cwd)
    except ValueError as e:
        return str(e)

@tool("git_push")
def git_push(repo_path: str = ".", remote: str = "origin", branch: str = "main") -> str:
    """推送提交（修改操作）"""
    """推送提交
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        remote: 远程仓库名称，默认为origin
        branch: 分支名称，默认为main
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        # 验证远程和分支名称安全
        if not re.match(r'^[a-zA-Z0-9_-]+$', remote):
            return "无效的远程仓库名称"
        if not re.match(r'^[a-zA-Z0-9/_-]+$', branch):
            return "无效的分支名称"
        
        return run_git_command(["push", remote, branch], cwd)
    except ValueError as e:
        return str(e)

@tool("git_checkout")
def git_checkout(repo_path: str = ".", branch: str = "main") -> str:
    """切换分支（修改操作）"""
    """切换分支
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        branch: 分支名称，默认为main
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        # 验证分支名称安全
        if not re.match(r'^[a-zA-Z0-9/_-]+$', branch):
            return "无效的分支名称"
        
        return run_git_command(["checkout", branch], cwd)
    except ValueError as e:
        return str(e)

@tool("git_stash")
def git_stash(repo_path: str = ".", message: Optional[str] = None) -> str:
    """暂存更改（修改操作）"""
    """暂存更改
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        message: 可选，暂存消息
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        args = ["stash"]
        if message:
            if len(message) > 100:
                return "暂存消息过长（最大100字符）"
            args.extend(["push", "-m", message])
        
        return run_git_command(args, cwd)
    except ValueError as e:
        return str(e)

@tool("git_stash_pop")
def git_stash_pop(repo_path: str = ".", stash_index: int = 0) -> str:
    """恢复暂存的更改（修改操作）"""
    """恢复暂存的更改
    
    Args:
        repo_path: 仓库路径，默认为当前目录
        stash_index: 暂存索引，默认为0（最近一次）
        
    Returns:
        操作结果
    """
    try:
        check_modification_allowed()
        cwd = validate_git_repo(repo_path)
        
        return run_git_command(["stash", "pop", f"stash@{stash_index}"], cwd)
    except ValueError as e:
        return str(e)

# -------------------------- 工具管理函数 --------------------------

def get_git_readonly_tools() -> List:
    """获取所有Git只读工具"""
    return [
        git_status,
        git_log,
        git_diff,
        git_branch,
        git_show,
        git_stash_list,
        git_remote,
        git_tag,
    ]

def get_git_modify_tools() -> List:
    """获取所有Git修改工具"""
    return [
        git_add,
        git_commit,
        git_pull,
        git_push,
        git_checkout,
        git_stash,
        git_stash_pop,
    ]

def get_all_git_tools() -> List:
    """获取所有Git工具"""
    return get_git_readonly_tools() + get_git_modify_tools()

def set_git_modification_enabled(enabled: bool) -> str:
    """设置Git修改操作的全局开关"""
    """设置Git修改操作的全局开关
    
    Args:
        enabled: 是否允许修改操作
        
    Returns:
        设置结果
    """
    global ALLOW_GIT_MODIFICATIONS
    ALLOW_GIT_MODIFICATIONS = enabled
    return f"Git修改操作已{'启用' if enabled else '禁用'}"

def get_git_modification_status() -> str:
    """获取Git修改操作的全局开关状态"""
    return f"Git修改操作状态: {'已启用' if ALLOW_GIT_MODIFICATIONS else '已禁用'}"

# -------------------------- MCP协议对接入口 --------------------------

def get_mcp_git_tools() -> List:
    """获取所有MCP兼容的Git工具（LangChain工具对象）"""
    return get_all_git_tools()
