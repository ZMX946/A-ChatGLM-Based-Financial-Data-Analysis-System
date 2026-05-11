import os
import shutil
from config import cfg
from file import load_pdf_info, load_pdf_pure_text, load_pdf_tables, load_total_tables
    

# 初始化错误检查目录
def init_check_dir():
    # 构建错误PDF目录路径
    check_dir = os.path.join(cfg.DATA_PATH, cfg.ERROR_PDF_DIR)
    # 如果目录已存在，先删除
    if os.path.exists(check_dir):
        shutil.rmtree(check_dir)
    # 创建新的错误PDF目录
    os.mkdir(check_dir)


# 检查PDF文本提取是否成功
def check_text(copy_error_pdf=True):
    # 加载PDF信息
    pdf_info = load_pdf_info()
    
    # 构建错误PDF目录路径
    check_dir = os.path.join(cfg.DATA_PATH, cfg.ERROR_PDF_DIR)

    # 遍历所有PDF文件
    for k, v in pdf_info.items():
        # 加载PDF纯文本
        text_lines = load_pdf_pure_text(k)
        # 如果文本为空且需要复制错误PDF
        if len(text_lines) == 0 and copy_error_pdf:
            # 构建错误PDF的目标路径
            dst_path = os.path.join(check_dir, 'TextError_{}.pdf'.format(k))
            # 如果目标文件不存在
            if not os.path.exists(dst_path):
                # 复制错误PDF到目标路径
                shutil.copy(v['pdf_path'], dst_path)


# 检查PDF表格提取是否成功
def check_tables(copy_error_pdf=True):
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 加载所有表格
    all_tables = load_total_tables()

    # 构建错误PDF目录路径
    check_dir = os.path.join(cfg.DATA_PATH, cfg.ERROR_PDF_DIR)
    
    # 遍历所有PDF文件
    for k, v in pdf_info.items():
        # 加载PDF表格
        tables = load_pdf_tables(k, all_tables)
        # 遍历所有表格
        for name, table in tables.items():
            # 如果表格为空且需要复制错误PDF
            if len(table) == 0 and copy_error_pdf:
                # 构建错误PDF的目标路径
                dst_path = os.path.join(check_dir, 'TableError_{}_{}.pdf'.format(name, k))
                # 如果目标文件不存在
                if not os.path.exists(dst_path):
                    # 复制错误PDF到目标路径
                    shutil.copy(v['pdf_path'], dst_path)
                
