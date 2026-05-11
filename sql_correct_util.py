# 导入公司表格模块
import company_table
# 导入正则表达式模块
import re
# 导入提示词工具模块
import prompt_util
# 导入日志模块
from loguru import logger


# 执行SQL查询函数
def exc_sql(ori_question, sql, sql_cursor):
    # 初始化答案和执行日志
    answer = None
    exec_log = ''
    try:
        # 执行SQL查询并获取结果
        result = sql_cursor.execute(sql).fetchall()
        # 初始化答案为原始问题
        answer = ori_question
        # 初始化行列表
        rows = []
        # 遍历前50行结果
        for row in result[:50]:
            # 初始化值列表
            vals = []
            # 遍历每行的每个值
            for val in row:
                try:
                    # 尝试将值转换为浮点数
                    num = float(val)
                    # 格式化数值
                    vals.append('{:.2f}元{:.0f}个{:.0f}家'.format(num, num, num))
                except:
                    # 非数值类型直接添加
                    vals.append(val)
            # 将行值连接为字符串并添加到行列表
            rows.append(','.join(map(str, vals)))
        # 将所有行连接到答案中
        answer += ';'.join(rows)
    except Exception as e:
        # 记录执行错误
        logger.error('执行SQL[{}]错误! {}'.format(sql.replace('<>', ''), e))
        exec_log = str(e)
    return answer, exec_log


# 从SQL中提取字段和数字函数
def get_field_number(sql):
    # 分割SQL为单词
    sql_words = sql.split(' ')
    # 初始化字段和数字列表
    fields = []
    numbers = []
    # 前一个单词
    pre_word = ''
    # 遍历每个单词
    for word in sql_words:
        # 跳过空单词和括号
        if word == '' or word in ['(', ')']:
            continue
        # 去除开头的括号
        if word.startswith('('):
            word = word[1:]
        # 只检查条件字段
        if pre_word in ['and', 'or', 'by', 'where'] and re.match(r'^[\u4E00-\u9FA5]+$', word):
            fields.append(word)
        # 检查数字
        elif pre_word in ['<', '>'] and re.match(r'^[0-9]+$', word) and len(word) > 2:
            numbers.append(word)
        # 更新前一个单词
        pre_word = word
    return fields, numbers

# 从问题中提取数字函数
def get_number_from_question(question):
    # 单位字典
    unit_dic = {'十万': 100000, '百万': 1000000, '千万': 10000000, '十亿': 1000000000, '百亿': 10000000000,
                '千亿': 100000000000, '百': 100, '千': 1000, '万': 10000, '亿': 100000000}
    # 数字字典
    num_dic = {"一": 1, "二": 2, "两": 2, "俩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

    # 提取问题中的数字和单位
    numbers = re.findall('([一二三四五六七八九十两1234567890]+个?(十万|百万|千万|十亿|百亿|千亿|百|千|万|亿|))', question)
    # 初始化数字列表
    number_list = []
    # 遍历提取的数字
    for number in numbers:
        # 提取数字部分，去除"个"字
        digit_num = number[0].replace('个', '')
        # 如果有单位，从数字部分去除单位
        if len(number[1]) > 0:
            digit_num = digit_num.replace(number[1], '')
        # 处理数字末尾带有单位的情况
        if len(digit_num) > 0 and digit_num[-1] in ['十', '百', '千', '万']:
            print(digit_num)
            unit = digit_num[-1] + number[1]
            digit_num = digit_num[:-1]
        else:
            unit = number[1]
        # 太小的纯数字和年份不作检查
        if unit == '' and (len(digit_num) < 3 or (len(digit_num) == 4 and digit_num[:2] == '20')):
            continue
        # 纯数字，不带单位
        elif unit == '' and re.match('^[0-9]+$', digit_num):
            number_list.append(digit_num)
        # 十亿、百亿类直接是单位
        elif digit_num == '' and len(unit) == 2 and unit in unit_dic.keys():
            number_list.append(str(unit_dic.get(unit)))
        # 带单位
        elif unit in unit_dic.keys():
            # 去除数字中的单位
            digit_num = digit_num.replace(unit, '')
            # 处理中文数字
            if digit_num in num_dic.keys():
                digit_num = num_dic.get(digit_num)
                number_list.append(str(digit_num*unit_dic.get(unit)))
            # 处理阿拉伯数字
            elif re.match('^[0-9]+$', digit_num):
                number_list.append(str(int(digit_num) * unit_dic.get(unit)))
    return number_list


# 获取最相似的词语函数
def get_most_like_word(word, word_lsit, model):
    # 初始化最相似的词语
    mst_like_word = ''
    try:
        # 使用模型查询同义词
        answer = model(prompt_util.prompt_most_like_word.format(word_lsit, word))
        logger.info('同义词查询：{}'.format(answer.replace('<>', '')))
    except Exception as e:
        # 记录查询失败
        logger.warning('模型查询同义词字段失败：{}'.format(str(e).replace('<>', '')))
    # 提取查询结果
    if '查询词语：' in answer:
        most_like_word = answer[answer.find('查询词语：')+5:]
        # 检查词语是否在词语列表中
        if most_like_word in word_lsit:
            mst_like_word = most_like_word
    return mst_like_word


# 纠正SQL字段函数
def correct_sql_field(sql, question, model):
    # 初始化新SQL
    new_sql = sql
    # 加载公司表格的列名
    key_words = list(company_table.load_company_table().columns)

    # 提取SQL中的字段和数字
    fields, sql_numbers = get_field_number(sql)
    # 遍历每个字段
    for field in fields:
        # 如果字段不在列名中
        if field not in key_words:
            # 查找最相似的词语
            most_like_word = get_most_like_word(field, key_words, model)
            # 如果找到相似词语
            if len(most_like_word) > 0:
                logger.info('文本字段纠正前sql：{}'.format(new_sql))
                # 替换字段
                new_sql = new_sql.replace(field, most_like_word)
                logger.info('文本字段纠正后sql：{}'.format(new_sql))
    return new_sql


# 纠正SQL数字函数
def correct_sql_number(sql, question):
    # 初始化新SQL
    new_sql = sql
    # 提取SQL中的字段和数字
    fields, sql_numbers = get_field_number(sql)
    # 提取问题中的数字
    q_numbers = get_number_from_question(question)
    # 遍历SQL中的每个数字
    for sql_number in sql_numbers:
        # 如果数字长度大于2，不在问题数字中，且问题只有一个数字
        if len(sql_number) > 2 and sql_number not in q_numbers and len(q_numbers) == 1:
            logger.info('文本数字纠正前sql：{}'.format(new_sql))
            # 替换数字
            new_sql = new_sql.replace(sql_number, q_numbers[0])
            logger.info('文本数字纠正后sql：{}'.format(new_sql))
    return new_sql


if __name__ == '__main__':
    # 测试SQL
    sql = "select count(1), afdas from company_table where 年份 = '2020' and 公司注册地址 is not null and 归属于母公司所有者权益合计 < 50000000"
    # 测试问题
    question = '归属于母公司所有者权益合计大于500万'
    # 纠正SQL数字
    new_sql = correct_sql_number(sql, question)
    print(new_sql)
