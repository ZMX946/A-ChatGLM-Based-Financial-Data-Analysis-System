# 导入操作系统模块
import os
# 导入JSON处理模块
import json
# 导入文件操作模块
import shutil
# 导入临时目录模块
import tempfile
# 导入PDF处理库
import pdfplumber
# 导入表格提取库
import camelot
# 导入正则表达式模块
import re
# 导入numpy库
import numpy as np
# 导入日志模块
from loguru import logger
# 导入多进程池
from multiprocessing import Pool

# 导入配置文件
from config import cfg


# PDF提取器类
class PdfExtractor(object):

    # 初始化方法
    def __init__(self, path) -> None:
        # 保存PDF路径
        self.path = path

    # 提取纯文本内容并保存
    def extract_pure_content_and_save(self, save_path, use_xpdf=True):
        try:
            # 打开PDF文件
            pdf = pdfplumber.open(self.path)
        except Exception as e:
            print(e)
            return

        # 如果不使用xpdf
        if not use_xpdf:
            # 打开保存文件
            with open(save_path, 'w', encoding='utf-8') as f:
                # 遍历每一页
                for page in pdf.pages:
                    # 提取文本
                    text = page.extract_text()
                    # 构建页面数据
                    line = {
                        'page': page.page_number,
                        'text': text
                    }
                    # 写入文件
                    f.write(json.dumps(line, ensure_ascii=True) + '\n')
        else:
            # 使用xpdf提取文本
            os.chdir(cfg.XPDF_PATH)
            # 构建命令
            cmd = './pdftotext -table -enc UTF-8 "{}" "{}"'.format(
                    self.path, save_path)
            # 执行命令
            os.system(cmd)
            # 读取提取的文本
            with open(save_path, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                # 按页面分割
                pages = '\n'.join(lines).split('\x0c')
                
            # 检查页面数量是否匹配
            if len(pdf.pages) != len(pages) - 1:
                logger.error('{} {} does not match for {}'.format(len(pdf.pages), len(pages), self.path))
            # 重新写入格式化的页面数据
            with open(save_path, 'w', encoding='utf-8') as f:
                for idx, page in enumerate(pages):
                    # 分割行并过滤空行
                    lines = page.split('\n')
                    lines = [line for line in lines if len(line.strip()) > 0]
                    # 构建页面数据
                    page_block = {
                        'page': idx+1,
                        'text': '\n'.join(lines)
                    }
                    # 写入文件
                    f.write(json.dumps(page_block, ensure_ascii=False) + '\n')
        # 关闭PDF文件
        pdf.close()

    # 提取指定页面的表格
    def extract_table_of_pages(self, page_ids: list):
        '''
            此方法较慢
        '''
        if True:
            # 创建临时目录
            with tempfile.TemporaryDirectory() as temp_dir:
                # 处理PDF路径
                if not self.path.endswith('.pdf'):
                    temp_path = os.path.join(temp_dir, '{}.pdf'.format(os.path.basename(self.path)))
                    shutil.copy(self.path, temp_path)
                else:
                    temp_path = self.path
                try:
                    # 使用camelot提取表格
                    tables = camelot.read_pdf(temp_path,
                        strip_text='\n',
                        pages=','.join(map(str, page_ids)),
                        line_tol=6,
                        line_scale=60)
                except IndexError:
                    tables = []
                
                # 检查表格是否混乱
                num_chaos = 0
                for table in tables:
                    for _, row in table.df.iterrows():
                        for v in row.values:
                            # 计算点的数量，判断表格是否混乱
                            point_num = list(v).count('.')
                            num_chaos = max(point_num, num_chaos)
                # print(num_chaos, '--')

                # 如果没有提取到表格或表格混乱，使用stream模式重新提取
                if len(tables) == 0 or num_chaos > 5:
                    tables = camelot.read_pdf(temp_path,
                        pages=','.join(map(str, page_ids)),
                        flavor='stream', edge_tol=100)
                # 调试代码，显示表格
                if False:
                    for table in tables:
                        print(table.page)
                        import matplotlib.pyplot as plt
                        camelot.plot(table, kind='grid').show()
                        plt.show()
                        for _, row in table.df.iterrows():
                            print(row.values)
        else:
            # 另一种提取方式
            tables = camelot.read_pdf(self.path,
                    strip_text='\n',
                    pages=','.join(map(str, page_ids)),
                    line_scale=60, copy_text=['v', 'h'])
            print(tables)
            for table in tables:
                print(table.df.to_string())
                print(table._bbox)
            # import matplotlib.pyplot as plt
            # camelot.plot(tables[0], kind='text')
            # plt.show()
        # 返回提取的表格
        return tables

    # 使用pdfplumber提取指定页面的表格
    def extract_table_of_pages_pdfplumber(self, page_ids: list):
        # 打开PDF文件
        pdf = pdfplumber.open(self.path)
        
        # 初始化表格列表
        tables = []
        # 遍历每一页
        for i, page in enumerate(pdf.pages):
            # 如果页面不在指定列表中，跳过
            if page.page_number not in page_ids:
                continue

            # 过滤可见行
            page = page.filter(self.keep_visible_lines)
            
            # 转换曲线为边缘
            edges = self.curves_to_edges(page.curves + page.edges)
            # 根据是否有边缘设置表格提取参数
            if len(edges) > 0:
                table_settings = {
                    "vertical_strategy": "explicit",
                    "horizontal_strategy": "explicit",
                    "explicit_vertical_lines": self.curves_to_edges(page.curves + page.edges),
                    "explicit_horizontal_lines": self.curves_to_edges(page.curves + page.edges),
                    "intersection_y_tolerance": 3,
                    'snap_tolerance': 3,
                }
            else:
                table_settings = {
                    "vertical_strategy": "lines",
                    "horizontal_strategy": "lines",
                    'snap_tolerance': 3,
                }
            
            # 获取页面上表格的边界框
            plumber_tables = page.find_tables(table_settings=table_settings)
            # 提取表格文本并添加到列表
            tables.extend([self.get_text(t) for t in plumber_tables])

        # 打印表格内容
        for table in tables:
            print(table)

        # 返回表格列表
        return tables
        

    # 静态方法：保留可见行
    @staticmethod
    def keep_visible_lines(obj):
        """
        如果对象是``rect``类型，只有当线条可见时才保留它。

        可见线条是指``non_stroking_color``不为空的线条。
        """
        # 处理矩形对象
        if obj['object_type'] == 'rect':
            # 如果非描边颜色为空，不保留
            if obj['non_stroking_color'] is None:
                return False
            # 如果宽度和高度都小于1，不保留
            if obj['width'] < 1 and obj['height'] < 1:
                return False
        # 处理字符对象
        if obj['object_type'] == 'char':
            # 只有描边颜色和非描边颜色都不为空时才保留
            return obj['stroking_color'] is not None and obj['non_stroking_color'] is not None
        # 其他对象默认保留
        return True
    
    # 静态方法：将曲线转换为边缘
    @staticmethod
    def curves_to_edges(cs):
        """See https://github.com/jsvine/pdfplumber/issues/127"""
        edges = []
        # 遍历每个曲线
        for c in cs:
            # 将矩形转换为边缘并添加到列表
            edges += pdfplumber.utils.rect_to_edges(c)
        # 返回边缘列表
        return edges
    
    # 静态方法：检查对象是否不在任何表格边界框内
    @staticmethod
    def not_within_bboxes(obj, bboxes):
        """检查对象是否在任何表格的边界框内。"""
        # 内部函数：检查对象是否在边界框内
        def obj_in_bbox(_bbox):
            """See https://github.com/jsvine/pdfplumber/blob/stable/pdfplumber/table.py#L404"""
            # 计算对象的垂直中点
            v_mid = (obj["top"] + obj["bottom"]) / 2
            # 计算对象的水平中点
            h_mid = (obj["x0"] + obj["x1"]) / 2
            # 解析边界框
            x0, top, x1, bottom = _bbox
            # 检查中点是否在边界框内
            return (h_mid >= x0) and (h_mid < x1) and (v_mid >= top) and (v_mid < bottom)
        # 返回对象是否不在任何边界框内
        return not any(obj_in_bbox(__bbox) for __bbox in bboxes)
    
    # 静态方法：获取对象的顶部位置
    @staticmethod
    def get_top(obj):
        # 如果是表格对象，返回边界框的顶部
        if isinstance(obj, pdfplumber.table.Table):
            return obj.bbox[1]
        # 如果是字典对象，返回顶部属性
        if isinstance(obj, dict):
            return obj['top']
    
    # 静态方法：获取对象的文本
    @staticmethod
    def get_text(obj):
        # 如果是表格对象
        if isinstance(obj, pdfplumber.table.Table):
            # 提取表格文本
            table_text = obj.extract()
            # 处理空值
            table_text = [[t if t is not None else 'NULL' for t in row] for row in table_text]
            # 去除换行和空格
            table_text = [[t.replace('\n', '').replace(' ', '') for t in row] for row in table_text]
            # 处理空字符串
            table_text = [[t if t!='' else 'NULL' for t in row] for row in table_text]
            # 初始化文本
            text = '\n'
            # 如果表格为空，返回空文本
            if len(table_text) == 0:
                return text
            # 获取列数
            num_cols = len(table_text[0])
            # 创建分隔符
            seps = ['---' for _ in range(num_cols)]
            # 在表头后添加分隔符
            if len(table_text) > 1:
                table_text.insert(1, seps)
            # 构建表格文本
            for row in table_text:
                text += '| {} |\n'.format(' | '.join(row))
            text += '\n'
            return text
        # 如果是字典对象
        if isinstance(obj, dict):
            # 提取文本并去除空格和换行
            text = obj['text'].replace(' ', '').replace('\n', '')
            # 如果文本为空，返回空字符串
            if len(text) == 0:
                return ''
            else:
                return text + '\n'
