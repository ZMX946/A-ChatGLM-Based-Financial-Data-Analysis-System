import re
from loguru import logger


# 保留字符串中的中文字符
def keep_chinese(str):
    return ''.join([c for c in str if '\u4e00' <= c <= '\u9fa5'])


# 清理行名，移除数字、标点等
def clean_row_name(name):
    return re.sub('[一二三四五六七八九十\d（）、 \n\.]', '', name)


# 从字符串中提取年份
def find_years(s):
    years = re.findall('\d{4}', s)
    return years


# 从字符串中提取数字并转换为浮点数
def find_numbers(s):
    numbers = re.findall('[-\d,\.]+', s)
    float_numbers = []
    for number in numbers:
        try:
            float_numbers.append(float(number))
        except:
            pass
            # logger.info('Invalid number {} in {}'.format(number, s))
    return float_numbers


# 检查是否为有效数字
def is_valid_number(s):
    # 0~99
    two_digits = re.findall('\d\d{0,1}', s)
    if len(two_digits) == 1 and two_digits[0] == s:
        return False
    # 7-1, 1-2
    digit_broken_digit = re.findall('\d+-\d+', s)
    if len(digit_broken_digit) == 1 and digit_broken_digit[0] == s:
        return False
    return True


# 在数字之间添加分隔符
def sep_numbers(line):
    # 记录需要添加分隔符的位置
    pos_to_add_sep = []
    # 查找匹配模式
    for match in re.finditer('\.\d\d +[+\-\d]{1}', line):
        pos_to_add_sep.append(match.start())
    new_line = line
    # 从后向前添加分隔符，避免位置偏移
    for pos in sorted(pos_to_add_sep, reverse=True):
        new_line = new_line[:pos+3] + '|' + new_line[pos+3:]
    # if new_line != line:
    #     print(line, new_line)
    return new_line


# 判断是否为页眉页脚
def is_header_footer(line):
    line = line.replace(' ', '')
    # 检查是否包含年度报告
    if re.findall('\d{4}年?年度报告', line):
        return True
    # 检查是否为纯数字或页码格式
    res = ['[\d]+', '[\d第页/]+']
    for pattern in res:
        matched_str = re.findall(pattern, line)
        if len(matched_str) == 1 and matched_str[0] == line:
            return True
    
    return False


# 重写答案中的数字格式
def rewrite_answer(answer):
    # 查找金额数字
    numbers = re.findall('-?\d+.\d+元', answer)
    new_answer = answer
    for number in numbers:
        # 移除单位
        number = number.replace('元', '')
        try:
            f_num = float(number)
            # 如果数字不是两位小数，添加不同精度的格式
            if str(float(number)) != '{:.2f}'.format(float(number)):
                new_answer = new_answer.replace(number, '{:.0f}元{:.1f}元{:.2f}'.format(f_num, f_num, f_num))
        except:
            # print('invalid number {}'.format(number))
            pass
    return new_answer


# 重写计算结果
def rewrite_compute_result(answer):
    new_answer = answer
    # 查找计算公式
    equations = re.findall('[\d%元,\.\(\)（）+\-×/=≈]+', new_answer.replace(' ', ''))
    print(equations)
    recomputes = []
    # 处理每个公式
    for equation in equations:
        # 分割等号或约等号
        for t in re.split('[=≈]+', equation):
            # 替换运算符
            t = t.replace('×', '*')
            t = t.replace('（', '(')
            t = t.replace('）', ')')
            t = t.replace(',', '')
            try:
                # 移除单位进行计算
                t_to_eval = re.sub('[%元]+', '', t)
                result = eval(t_to_eval)
                # 如果计算结果与原始表达式不同
                if str(result) != t_to_eval:
                    # 根据单位添加计算结果
                    if t.endswith('%'):
                        recomputes.append('其中{}={:.2f}%'.format(t, result))
                    elif t.endswith('元'):
                        recomputes.append('其中{}={:.2f}元'.format(t, result))
                    else:
                        recomputes.append('其中{}={:.2f}%({:.2f})'.format(t, result*100, result))
            except:
                continue
    # 添加计算结果
    if len(recomputes) != 0:
        new_answer += '\n<green>{}</>\n'.format('\n'.join(recomputes))

    return new_answer


# 处理行数据，规范格式
def process_line(s):
    # 处理数字格式，如 1,000,00 0.00
    def f(t):
        return '{}'.format(t.group().replace(' ', ''))
    # 移除首尾空格
    s = s.strip(' ')
    # 查找连续空格
    space_groups = list(re.finditer(' +', s))
    # 处理连续空格
    for gidx in range(len(space_groups)-1):
        current_span = space_groups[gidx].span()
        next_span = space_groups[gidx+1].span()
        current_num = current_span[1] - current_span[0]
        next_num = next_span[1] - next_span[0]
        # 如果下一组空格长度大于等于当前组，用*标记当前组
        if next_num >= current_num:
            s = s[:current_span[0]] + '*'*current_num + s[current_span[1]:]
    # 移除标记
    s = s.replace('*', '')
    
    # 规范空格格式
    s = re.sub(' {3,}', '   ', s)
    # 处理数字后的空格
    s = re.sub('[\d,\.+-] {1,2}', f, s)
    # 处理数字之间的空格，替换为分隔符
    s = re.sub('[\d\+\-%] {1,3}[\d\+\-%]', lambda t: re.sub(' {1,3}', '|', t.group()), s)
    # 处理非数字后的空格
    s = re.sub('[^\d ] {1,2}', f, s)
    return s


if __name__ == '__main__':
    # 测试sep_numbers函数
    print(sep_numbers('预付款项|674,558,351.89435,646,053.30\n'))
    # 测试人民币单位提取
    print(re.findall('人民币.{0,3}元', '人民币百万元'))
