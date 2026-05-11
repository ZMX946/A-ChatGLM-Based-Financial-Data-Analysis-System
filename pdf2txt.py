# 导入文件路径匹配模块
import glob
# 导入PDF处理库
import pdfplumber
# 导入正则表达式模块
import re
# 导入默认字典模块
from collections import defaultdict
# 导入JSON处理模块
import json

# PDF处理器类
class PDFProcessor:
    # 初始化函数
    def __init__(self, filepath):
        self.filepath = filepath  # PDF文件路径
        self.pdf = pdfplumber.open(filepath)  # 打开PDF文件
        self.all_text = defaultdict(dict)  # 存储所有提取的文本和表格
        self.allrow = 0  # 行计数器
        self.last_num = 0  # 上一页的最后一行索引

    # 检查页面中的行，提取文本
    def check_lines(self, page, top, buttom):
        # 提取页面中的所有单词
        lines = page.extract_words()[::]
        text = ''  # 存储提取的文本
        last_top = 0  # 上一行的top坐标
        last_check = 0  # 上一行的检查值
        # 遍历所有单词
        for l in range(len(lines)):
            each_line = lines[l]
            # 正则表达式，用于检查行尾
            check_re = '(?:。|；|单位：元|单位：万元|币种：人民币|\d|报告(?:全文)?(?:（修订版）|（修订稿）|（更正后）)?)$'
            # 根据top和buttom参数提取文本
            if top == '' and buttom == '':
                # 没有上下边界限制
                if abs(last_top - each_line['top']) <= 2:
                    text = text + each_line['text']
                elif last_check > 0 and (page.height * 0.9 - each_line['top']) > 0 and not re.search(check_re, text):
                    text = text + each_line['text']
                else:
                    text = text + '\n' + each_line['text']
            elif top == '':
                # 只有下边界限制
                if each_line['top'] > buttom:
                    if abs(last_top - each_line['top']) <= 2:
                        text = text + each_line['text']
                    elif last_check > 0 and (page.height * 0.85 - each_line['top']) > 0 and not re.search(check_re,
                                                                                                          text):
                        text = text + each_line['text']
                    else:
                        text = text + '\n' + each_line['text']
            else:
                # 有上下边界限制
                if each_line['top'] < top and each_line['top'] > buttom:
                    if abs(last_top - each_line['top']) <= 2:
                        text = text + each_line['text']
                    elif last_check > 0 and (page.height * 0.85 - each_line['top']) > 0 and not re.search(check_re,
                                                                                                          text):
                        text = text + each_line['text']
                    else:
                        text = text + '\n' + each_line['text']
            # 更新last_top和last_check
            last_top = each_line['top']
            last_check = each_line['x1'] - page.width * 0.85

        return text

    # 删除表格中的空列
    def drop_empty_cols(self, data):
        # 转置数据
        transposed_data = list(map(list, zip(*data)))
        # 过滤掉所有列为空的列
        filtered_data = [col for col in transposed_data if not all(cell is '' for cell in col)]
        # 再次转置回原格式
        result = list(map(list, zip(*filtered_data)))
        return result

    # 静态方法：保留可见的线条和字符
    @staticmethod
    def keep_visible_lines(obj):
        """
        如果对象是rect类型，只有当线条可见时才保留。
        可见线条是指non_stroking_color不为空的线条。
        """
        if obj['object_type'] == 'rect':
            if obj['non_stroking_color'] is None:
                return False
            if obj['width'] < 1 and obj['height'] < 1:
                return False
        if obj['object_type'] == 'char':
            return obj['stroking_color'] is not None and obj['non_stroking_color'] is not None
        return True

    # 提取页面中的文本和表格
    def extract_text_and_tables(self, page):
        buttom = 0  # 下边界
        # 过滤页面，只保留可见的元素
        page = page.filter(self.keep_visible_lines)
        # 查找页面中的表格
        tables = page.find_tables()
        if len(tables) >= 1:
            count = len(tables)
            # 遍历所有表格
            for table in tables:
                if table.bbox[3] < buttom:
                    pass
                else:
                    count -= 1
                    top = table.bbox[1]  # 表格的上边界
                    # 提取表格上方的文本
                    text = self.check_lines(page, top, buttom)
                    text_list = text.split('\n')
                    # 存储提取的文本
                    for _t in range(len(text_list)):
                        self.all_text[self.allrow] = {'page': page.page_number, 'allrow': self.allrow,
                                                      'type': 'text', 'inside': text_list[_t]}
                        self.allrow += 1

                    buttom = table.bbox[3]  # 更新下边界
                    # 提取表格数据
                    new_table = table.extract()
                    r_count = 0
                    # 处理表格行，合并空行数据
                    for r in range(len(new_table)):
                        row = new_table[r]
                        if row[0] is None:
                            r_count += 1
                            for c in range(len(row)):
                                if row[c] is not None and row[c] not in ['', ' ']:
                                    if new_table[r - r_count][c] is None:
                                        new_table[r - r_count][c] = row[c]
                                    else:
                                        new_table[r - r_count][c] += row[c]
                                    new_table[r][c] = None
                        else:
                            r_count = 0

                    # 处理表格数据，删除空行
                    end_table = []
                    for row in new_table:
                        if row[0] != None:
                            cell_list = []
                            cell_check = False
                            for cell in row:
                                if cell != None:
                                    cell = cell.replace('\n', '')
                                else:
                                    cell = ''
                                if cell != '':
                                    cell_check = True
                                cell_list.append(cell)
                            if cell_check == True:
                                end_table.append(cell_list)
                    # 删除空列
                    end_table = self.drop_empty_cols(end_table)

                    # 存储表格数据
                    for row in end_table:
                        self.all_text[self.allrow] = {'page': page.page_number, 'allrow': self.allrow,
                                                      'type': 'excel', 'inside': str(row)}
                        self.allrow += 1

                    # 提取表格下方的文本
                    if count == 0:
                        text = self.check_lines(page, '', buttom)
                        text_list = text.split('\n')
                        for _t in range(len(text_list)):
                            self.all_text[self.allrow] = {'page': page.page_number, 'allrow': self.allrow,
                                                          'type': 'text', 'inside': text_list[_t]}
                            self.allrow += 1

        else:
            # 页面中没有表格，提取所有文本
            text = self.check_lines(page, '', '')
            text_list = text.split('\n')
            for _t in range(len(text_list)):
                self.all_text[self.allrow] = {'page': page.page_number, 'allrow': self.allrow,
                                              'type': 'text', 'inside': text_list[_t]}
                self.allrow += 1

        # 识别页眉和页脚
        first_re = '[^计](?:报告(?:全文)?(?:（修订版）|（修订稿）|（更正后）)?)$'
        end_re = '^(?:\d|\\|\/|第|共|页|-|_| ){1,}'
        if self.last_num == 0:
            try:
                first_text = str(self.all_text[1]['inside'])
                end_text = str(self.all_text[len(self.all_text) - 1]['inside'])
                if re.search(first_re, first_text) and not '[' in end_text:
                    self.all_text[1]['type'] = '页眉'
                    if re.search(end_re, end_text) and not '[' in end_text:
                        self.all_text[len(self.all_text) - 1]['type'] = '页脚'
            except:
                print(page.page_number)
        else:
            try:
                first_text = str(self.all_text[self.last_num + 2]['inside'])
                end_text = str(self.all_text[len(self.all_text) - 1]['inside'])
                if re.search(first_re, first_text) and '[' not in end_text:
                    self.all_text[self.last_num + 2]['type'] = '页眉'
                if re.search(end_re, end_text) and '[' not in end_text:
                    self.all_text[len(self.all_text) - 1]['type'] = '页脚'
            except:
                print(page.page_number)

        # 更新last_num
        self.last_num = len(self.all_text) - 1


    # 处理整个PDF文件
    def process_pdf(self):
        # 遍历所有页面
        for i in range(len(self.pdf.pages)):
            self.extract_text_and_tables(self.pdf.pages[i])

    # 保存提取的文本
    def save_all_text(self, path):
        # 写入文件
        with open(path, 'w', encoding='utf-8') as file:
            for key in self.all_text.keys():
                file.write(json.dumps(self.all_text[key], ensure_ascii=False) + '\n')


# 处理文件夹中的所有PDF文件
def process_all_pdfs_in_folder(folder_path):
    # 获取文件夹中的所有文件
    file_paths = glob.glob(f'{folder_path}/*')
    # 排序文件路径
    file_paths = sorted(file_paths, reverse=True)

    # 遍历所有文件
    for file_path in file_paths:
        print(file_path)
        try:
            # 创建PDF处理器
            processor = PDFProcessor(file_path)
            # 处理PDF文件
            processor.process_pdf()
            # 保存提取的文本
            save_path = 'alltxt/' + file_path.split('/')[-1].replace('.pdf', '.txt')
            processor.save_all_text(save_path)
        except:
            print('check')


if __name__ == '__main__':
    # 测试代码
    pdf_path = r'C:\Users\CHENZHAOCAI\Downloads\test.pdf'
    out_path = r'C:\Users\CHENZHAOCAI\Downloads\test_pdf2text.txt'
    processor = PDFProcessor(pdf_path)
    processor.process_pdf()
    processor.save_all_text(out_path)
