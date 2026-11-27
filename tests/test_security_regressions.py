import asyncio
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app as app_module
from qa_agent.git_tools import (
    ALLOW_GIT_MODIFICATIONS,
    check_modification_allowed,
    run_git_command,
    set_git_modification_enabled,
)
from qa_agent.tools import call_tool, math_calculation, upload_pdf, validate_path_traversal


def test_mcp_memory_list_and_call():
    async def scenario():
        from mcp.shared.memory import create_connected_server_and_client_session
        from mcp_server import server

        async with create_connected_server_and_client_session(server) as session:
            listed = await session.list_tools()
            names = [tool.name for tool in listed.tools]
            assert "math_calculation" in names
            assert "get_current_time" in names

            called = await session.call_tool("get_current_time", {"format": "date"})
            assert called.content
            assert called.content[0].text

    asyncio.run(scenario())


def test_mcp_stdio_list_and_call():
    async def scenario():
        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        project_dir = Path(__file__).resolve().parents[1]
        params = StdioServerParameters(
            command=sys.executable,
            args=["mcp_server.py"],
            cwd=project_dir,
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = await session.list_tools()
                names = [tool.name for tool in listed.tools]
                assert "get_current_time" in names

                called = await session.call_tool("get_current_time", {"format": "date"})
                assert called.content
                assert called.content[0].text

    asyncio.run(scenario())


def test_mcp_client_memory_mode_uses_real_server():
    async def scenario():
        from mcp_client import MCPToolAdapter

        client = MCPToolAdapter()
        await client.connect()
        try:
            assert len(client.get_tools_info()) >= 20
            result = await client.call_tool("math_calculation", {"expression": "2**10"})
            assert "1024" in result
        finally:
            await client.close()

    asyncio.run(scenario())


def test_mcp_client_stdio_mode_uses_subprocess():
    async def scenario():
        from mcp_client import MCPToolAdapter

        project_dir = Path(__file__).resolve().parents[1]
        client = MCPToolAdapter(
            stdio_command=sys.executable,
            stdio_args=["mcp_server.py"],
            stdio_cwd=str(project_dir),
        )
        await client.connect()
        try:
            assert len(client.get_tools_info()) >= 20
            result = await client.call_tool("get_current_time", {"format": "date"})
            assert len(result) == 10  # YYYY-MM-DD
        finally:
            await client.close()

    asyncio.run(scenario())


def test_git_modification_default_disabled():
    assert ALLOW_GIT_MODIFICATIONS is False
    with pytest.raises(ValueError):
        check_modification_allowed()

    set_git_modification_enabled(True)
    try:
        check_modification_allowed()
    finally:
        set_git_modification_enabled(False)


def test_git_blacklist_is_connected_to_execution():
    result = run_git_command(["reset", "--hard"], ".")
    assert "禁止执行高危命令" in result


def test_git_blacklist_does_not_match_commit_message():
    completed = SimpleNamespace(stdout="ok\n", stderr="", returncode=0)
    with patch("qa_agent.git_tools.subprocess.run", return_value=completed):
        result = run_git_command(
            ["commit", "-m", "release notes mention git reset --hard"],
            ".",
        )

    assert result == "ok"


def _make_temp_git_repo(tmp_path):
    """在临时目录创建真实 git 仓库（不依赖被测仓库自身是否有 .git）。"""
    git = shutil.which("git")
    if not git:
        pytest.skip("未找到 git 可执行文件，跳过需要真实仓库的用例")
    repo = tmp_path / "temp-repo"
    repo.mkdir()
    subprocess.run(
        [git, "init", "-q"], cwd=repo, check=True, capture_output=True, text=True
    )
    return repo


def test_git_readonly_tool_still_available(tmp_path, monkeypatch):
    import qa_agent.git_tools as git_tools

    repo = _make_temp_git_repo(tmp_path)
    # 把工具的工作目录锁指向临时仓库：tarball / zip 解压目录（无 .git）也能跑
    monkeypatch.setattr(git_tools, "GIT_WORK_DIR", str(repo))

    completed = SimpleNamespace(stdout="clean\n", stderr="", returncode=0)
    with patch("qa_agent.git_tools.subprocess.run", return_value=completed) as mock_run:
        result = call_tool("git_status", repo_path=".")

    assert "clean" in result
    assert mock_run.call_args.args[0] == ["git", "status"]


def test_math_calculation_rejects_huge_power_without_blocking():
    start = time.monotonic()
    result = math_calculation("9**999999999")
    elapsed = time.monotonic() - start

    assert "幂指数过大" in result
    assert elapsed < 2
    assert math_calculation("2 + 2").startswith("计算结果")


def test_path_traversal_rejects_pdf_evil_prefix_sibling(tmp_path):
    base = tmp_path / "files"
    base.mkdir()
    with pytest.raises(ValueError):
        validate_path_traversal("../pdfs_evil", str(base))


def test_rebuild_rejects_prefix_path_bypass():
    evil_dir = Path(app_module.UPLOAD_DIR).parent / "pdfs_evil"
    with TestClient(app_module.app) as client:
        response = client.post("/api/rebuild_kb", json={"pdf_dir": str(evil_dir)})

    assert response.status_code == 400


def test_upload_rejects_non_pdf_without_writing():
    with TestClient(app_module.app) as client:
        response = client.post(
            "/api/upload_pdf",
            files={"file": ("not_pdf.txt", b"plain text", "text/plain")},
        )

    assert response.status_code == 400


def test_upload_rejects_invalid_pdf_magic_without_writing():
    with TestClient(app_module.app) as client:
        response = client.post(
            "/api/upload_pdf",
            files={"file": ("fake.pdf", b"%PDF-1.9\nfake", "application/pdf")},
        )

    assert response.status_code == 400


def test_upload_streams_pdf_into_upload_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "UPLOAD_DIR", str(tmp_path))
    content = b"%PDF-1.4\nhello pdf"

    with TestClient(app_module.app) as client:
        response = client.post(
            "/api/upload_pdf",
            files={"file": ("sample.pdf", content, "application/pdf")},
        )

    assert response.status_code == 200
    saved = list(tmp_path.glob("*.pdf"))
    assert len(saved) == 1
    assert saved[0].read_bytes() == content


def test_agent_upload_cleans_partial_file_when_build_fails(tmp_path, monkeypatch):
    def fail_build(_pdf_dir):
        raise RuntimeError("boom")

    monkeypatch.setattr("qa_agent.tools.PDF_DIR", str(tmp_path))
    monkeypatch.setattr("qa_agent.tools.build_vectorstore", fail_build)

    result = upload_pdf(b"%PDF-1.4\nhello", "sample.pdf")

    assert "知识库更新失败" in result
    assert list(tmp_path.glob("*.pdf")) == []
