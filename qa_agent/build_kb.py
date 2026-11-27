"""构建知识库脚本：从PDF目录生成向量数据库"""
import os
import sys

# 确保项目根目录在Python路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv(override=False)

from qa_agent.vectorstore import build_vectorstore

DEFAULT_PDF_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "pdfs")


def main():
    pdf_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PDF_DIR
    pdf_dir = os.path.abspath(pdf_dir)

    if not os.path.isdir(pdf_dir):
        print(f"PDF目录不存在: {pdf_dir}")
        print("用法: python build_kb.py [pdf目录路径]")
        sys.exit(1)

    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"目录中没有PDF文件: {pdf_dir}")
        sys.exit(1)

    print(f"找到 {len(pdf_files)} 个PDF文件:")
    for f in pdf_files:
        print(f"  - {f}")

    print("\n开始构建向量数据库...")
    collection = build_vectorstore(pdf_dir)
    count = collection.count()
    print(f"构建完成！共存储 {count} 个文档片段。")


if __name__ == "__main__":
    main()
