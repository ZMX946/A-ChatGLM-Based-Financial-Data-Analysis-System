# 导入操作系统模块
import os
# 导入JSON处理模块
import json
# 导入文件操作模块
import shutil
# 导入多进程处理模块
from multiprocessing import Pool
# 导入日志模块
from loguru import logger
# 导入配置文件
from config import cfg
# 导入文件操作函数
from file import load_pdf_info
# 导入PDF提取工具
from pdf_util import PdfExtractor
# 导入财务数据提取函数
from financial_state import (extract_basic_info, extract_employee_info,
    extract_cbs_info, extract_cscf_info, extract_cis_info, extract_dev_info, merge_info)


# 设置XPDF工具函数
def setup_xpdf():
    # 切换到XPDF目录
    os.chdir(cfg.XPDF_PATH)
    # 设置pdftotext可执行权限
    cmd = 'chmod +x pdftotext'
    os.system(cmd)


# 提取PDF纯文本内容函数
def extract_pure_content(idx, key, pdf_path):
    # 记录开始提取文本
    logger.info('Extract text for {}:{}'.format(idx, key))
    # 保存目录
    save_dir = os.path.join(cfg.DATA_PATH, cfg.PDF_TEXT_DIR)
    # 每个PDF对应的子目录
    key_dir = os.path.join(save_dir, key)
    # 如果子目录不存在，创建它
    if not os.path.exists(key_dir):
        os.mkdir(key_dir)
    # 文本保存路径
    save_path = os.path.join(key_dir, 'pure_content.txt')
    # 如果文件已存在，删除它
    if os.path.exists(save_path):
        os.remove(save_path)
    # 提取纯文本内容并保存
    PdfExtractor(pdf_path).extract_pure_content_and_save(save_path)


# 提取PDF文本函数
def extract_pdf_text(extract_func=extract_pure_content):
    # 设置XPDF
    setup_xpdf()

    # 保存目录
    save_dir = os.path.join(cfg.DATA_PATH, cfg.PDF_TEXT_DIR)
    # 如果目录不存在，创建它
    if not os.path.exists(save_dir):
       os.mkdir(save_dir)

    # 加载PDF信息
    pdf_info = load_pdf_info()

    # 使用多进程提取文本
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.starmap(extract_func, [(i, k, v['pdf_path']) for i, (k, v) in enumerate(pdf_info.items())])


# 提取PDF表格函数
def extract_pdf_tables():
    # 加载PDF信息
    pdf_info = load_pdf_info()
    # 获取PDF键列表
    pdf_keys = list(pdf_info.keys())

    # 提取基本信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_basic_info, pdf_keys)
    # 合并基本信息
    merge_info('basic_info')
    # 提取员工信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_employee_info, pdf_keys)
    # 合并员工信息
    merge_info('employee_info')
    # 提取资产负债表信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_cbs_info, pdf_keys)
    # 合并资产负债表信息
    merge_info('cbs_info')
    # 提取现金流量表信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_cscf_info, pdf_keys)
    # 合并现金流量表信息
    merge_info('cscf_info')
    # 提取利润表信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_cis_info, pdf_keys)
    # 合并利润表信息
    merge_info('cis_info')
    # 提取研发信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_dev_info, pdf_keys)
    # 合并研发信息
    merge_info('dev_info')
