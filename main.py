# 导入操作系统相关模块
import os

# 设置使用的GPU ID
GPU_ID = 0
# 设置环境变量，指定使用的GPU
os.environ['CUDA_VISIBLE_DEVICES'] = str(GPU_ID)

# 导入PyTorch库
import torch
# 导入日期时间模块
from datetime import datetime
# 导入日志模块
from loguru import logger
# 导入配置文件
from config import cfg
# 导入数据下载函数
from file import download_data
# 导入公司表格相关函数
from company_table import count_table_keys, build_table
# 导入ChatGLM微调相关类
from chatglm_ptuning import ChatGLM_Ptuning, PtuningType
# 导入PDF处理相关函数
from preprocess import extract_pdf_text, extract_pdf_tables
# 导入数据检查相关函数
from check import init_check_dir, check_text, check_tables
# 导入关键词生成函数
from generate_answer_with_classify import do_gen_keywords
# 导入分类、SQL生成、答案生成和结果生成函数
from generate_answer_with_classify import do_classification, do_sql_generation, generate_answer, make_answer


# 检查路径和依赖是否齐全的函数
def check_paths():
    # 导入PDF处理相关库
    import ghostscript
    import camelot

    # 检查数据路径是否存在
    if not os.path.exists(cfg.DATA_PATH):
        raise Exception('DATA_PATH not exists: {}'.format(cfg.DATA_PATH))
    
    # 检查XPDF路径是否存在
    if not os.path.exists(cfg.XPDF_PATH):
        raise Exception('XPDF_PATH not exists: {}'.format(cfg.XPDF_PATH))
    else:
        # 切换到XPDF目录
        os.chdir(cfg.XPDF_PATH)
        # 设置pdftotext可执行权限
        os.system(f"chmod 755 {cfg.XPDF_PATH}/pdftotext")
        # 测试XPDF是否能正常工作
        os.system(f'{cfg.XPDF_PATH}/pdftotext -table -enc UTF-8 {cfg.DATA_PATH}/check/test.pdf {cfg.DATA_PATH}/check/test.txt')
        # 读取测试结果
        with open(f'{cfg.DATA_PATH}/check/test.txt', 'r', encoding='utf-8') as f:
            print(f.readlines()[:10])
        print('Test xpdf success!')
        
    # 检查CUDA是否可用
    print('Torch cuda available ', torch.cuda.is_available())

    # 检查分类模型 checkpoint 路径是否存在
    if not os.path.exists(cfg.CLASSIFY_CHECKPOINT_PATH):
        raise Exception('CLASSIFY_CHECKPOINT_PATH not exists: {}'.format(cfg.CLASSIFY_CHECKPOINT_PATH))
    # 检查SQL生成模型 checkpoint 路径是否存在
    if not os.path.exists(cfg.NL2SQL_CHECKPOINT_PATH):
        raise Exception('NL2SQL_CHECKPOINT_PATH not exists: {}'.format(cfg.NL2SQL_CHECKPOINT_PATH))
    # 检查关键词提取模型 checkpoint 路径是否存在
    if not os.path.exists(cfg.KEYWORDS_CHECKPOINT_PATH):
        raise Exception('KEYWORDS_CHECKPOINT_PATH not exists: {}'.format(cfg.KEYWORDS_CHECKPOINT_PATH))

    # 注释掉的代码：检查各种表格文件是否存在
    """
    for name in ['basic_info', 'employee_info', 'cbs_info', 'cscf_info', 'cis_info', 'dev_info']:
        table_path = os.path.join(cfg.DATA_PATH, '{}.json'.format(name))
        if not os.path.exists(table_path):
            raise Exception('table {} not exists: {}'.format(name, table_path))

    if not os.path.exists(os.path.join(cfg.DATA_PATH, 'CompanyTable.csv')):
        raise Exception('CompanyTable.csv not exists: {}'.format(os.path.join(cfg.DATA_PATH, 'CompanyTable.csv')))
    """
    
    print('Check paths success!')


if __name__ == '__main__':

    # 配置日志信息
    DATE = datetime.now().strftime('%Y%m%d')
    log_path = os.path.join(cfg.DATA_PATH, '{}.main.log'.format(DATE))
    # 如果日志文件已存在，删除它
    if os.path.exists(log_path):
        os.remove(log_path)
    # 添加日志处理器，设置日志级别为DEBUG
    logger.add(log_path, level='DEBUG')

    # 检查目录数据是否齐全
    check_paths()

    # 1. 下载数据到data目录, 生成pdf_info.json
    download_data()

    # 2. 解析pdf, 提取相关数据
    extract_pdf_text()
    extract_pdf_tables()

    # 3. 检查一下数据, 缺失之类的
    init_check_dir()
    check_text(copy_error_pdf=True)
    check_tables(copy_error_pdf=True)

    # 4. 根据表中的字段生成总表
    count_table_keys()
    build_table()

    # 5. 对问题进行分类
    model = ChatGLM_Ptuning(PtuningType.Classify)
    do_classification(model)
    model.unload_model()

    # 6. 给问题生成keywords
    model = ChatGLM_Ptuning(PtuningType.Keywords)
    do_gen_keywords(model)
    model.unload_model()

    # 7. 对于统计类问题生成SQL
    model = ChatGLM_Ptuning(PtuningType.NL2SQL)
    do_sql_generation(model)
    model.unload_model()

    # 8. 生成回答
    model = ChatGLM_Ptuning(PtuningType.Nothing)
    generate_answer(model)

    # 9. 生成预测结果
    make_answer()
