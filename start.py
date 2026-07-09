"""一键启动脚本：启动后端 + 前端 + 自动打开浏览器"""
import subprocess
import sys
import time
import webbrowser
import os
import socket

# 项目根目录
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_DIR)

BACKEND_PORT = 8000
FRONTEND_PORT = 8501


def is_port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for_port(port: int, timeout: int = 10) -> bool:
    for i in range(timeout):
        time.sleep(0.5)
        if is_port_in_use(port):
            return True
    return False


def main():
    print("=" * 50)
    print("  企业知识库问答 Agent - 启动中...")
    print("=" * 50)

    # 1. 启动后端
    if is_port_in_use(BACKEND_PORT):
        print(f"[!] 后端端口 {BACKEND_PORT} 已被占用，跳过启动")
    else:
        print(f"[1/3] 启动后端服务 (端口 {BACKEND_PORT})...")
        subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=PROJECT_DIR,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if wait_for_port(BACKEND_PORT, timeout=10):
            print(f"      后端已就绪!")
        else:
            print("      [警告] 后端启动超时，继续尝试启动前端...")

    # 2. 启动前端（不等待就绪，直接后台运行）
    if is_port_in_use(FRONTEND_PORT):
        print(f"[!] 前端端口 {FRONTEND_PORT} 已被占用，跳过启动")
    else:
        print(f"[2/3] 启动前端界面 (端口 {FRONTEND_PORT})...")
        subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "frontend.py",
                "--server.port", str(FRONTEND_PORT),
                "--server.headless", "true",
                "--browser.gatherUsageStats", "false",
            ],
            cwd=PROJECT_DIR,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        print(f"      前端启动中...")

    # 3. 等待前端就绪后打开浏览器（最多等10秒）
    print(f"[3/3] 打开浏览器...")
    if wait_for_port(FRONTEND_PORT, timeout=20):
        webbrowser.open(f"http://localhost:{FRONTEND_PORT}")
        print(f"      已打开 http://localhost:{FRONTEND_PORT}")
    else:
        print(f"      [警告] 前端启动较慢，请稍后手动访问 http://localhost:{FRONTEND_PORT}")

    print("=" * 50)
    print("  启动完成！关闭此窗口将停止监控（服务继续运行）")
    print("=" * 50)

    # 保持脚本运行，防止 PyCharm 立即退出
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n监控结束，服务仍在后台运行。")


if __name__ == "__main__":
    main()
