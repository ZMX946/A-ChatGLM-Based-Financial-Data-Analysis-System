# 导入camelot库（PDF表格提取）
import camelot
# 导入pdfplumber库（PDF处理）
import pdfplumber
# 导入loguru库（日志处理）
import loguru
# 导入langchain库（语言链）
import langchain
# 导入transformers库（transformers模型）
import transformers
# 导入torch库（PyTorch）
import torch

# 打印各库的版本信息
print('camelot=={}'.format(camelot.__version__))
print('pdfplumber=={}'.format(pdfplumber.__version__))
print('loguru=={}'.format(loguru.__version__))
print('langchain=={}'.format(langchain.__version__))
print('transformers=={}'.format(transformers.__version__))
print('torch=={}'.format(torch.__version__))
