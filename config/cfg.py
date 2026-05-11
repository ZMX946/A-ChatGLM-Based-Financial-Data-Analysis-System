import os

# PDF文档文本存储目录
PDF_TEXT_DIR = 'pdf_docs'
# 处理失败的PDF文档存储目录
ERROR_PDF_DIR = 'error_pdfs'
# 分类任务的P-tuning前缀序列长度
CLASSIFY_PTUNING_PRE_SEQ_LEN = 512
# 关键词提取任务的P-tuning前缀序列长度
KEYWORDS_PTUNING_PRE_SEQ_LEN = 256
# NL2SQL任务的P-tuning前缀序列长度
NL2SQL_PTUNING_PRE_SEQ_LEN = 128
# NL2SQL任务的最大长度
NL2SQL_PTUNING_MAX_LENGTH = 2200
# 项目基础目录
BASE_DIR = '/ai/fin/Code/Code'
# 数据存储路径
# DATA_PATH = BASE_DIR + "data/"
DATA_PATH = os.path.join(BASE_DIR, 'data/')
# 并行处理的进程数
NUM_PROCESSES = 64
# 分类模型的检查点路径
# CLASSIFY_CHECKPOINT_PATH = BASE_DIR + "ptuning/CLASSIFY_PTUNING/output/Fin-Train-chatglm2-6b-pt-512-2e-2/checkpoint-400"
CLASSIFY_CHECKPOINT_PATH = os.path.join(BASE_DIR, 'ptuning/CLASSIFY_PTUNING/output/Fin-Train-chatglm2-6b-pt-512-2e-2/checkpoint-400')
# NL2SQL模型的检查点路径
# NL2SQL_CHECKPOINT_PATH = BASE_DIR + "ptuning/NL2SQL_PTUNING/output/Fin-Train-chatglm2-6b-pt-128-2e-2/checkpoint-600"
NL2SQL_CHECKPOINT_PATH = os.path.join(BASE_DIR, 'ptuning/NL2SQL_PTUNING/output/Fin-Train-chatglm2-6b-pt-128-2e-2/checkpoint-600')
# 关键词提取模型的检查点路径
# KEYWORDS_CHECKPOINT_PATH = BASE_DIR + "ptuning/KEYWORDS_PTUNING/output/Fin-Train-chatglm2-6b-pt-256-2e-2/checkpoint-250"
KEYWORDS_CHECKPOINT_PATH = os.path.join(BASE_DIR, 'ptuning/KEYWORDS_PTUNING/output/Fin-Train-chatglm2-6b-pt-256-2e-2/checkpoint-250')
# XPDF工具的路径
# XPDF_PATH = BASE_DIR + 'xpdf/bin64'
XPDF_PATH = os.path.join(BASE_DIR, 'xpdf/bin64')
# 预训练语言模型的目录
LLM_MODEL_DIR = DATA_PATH + 'pretrained_models/chatglm2-6b'
