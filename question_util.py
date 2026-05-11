# 导入正则表达式模块
import re
# 导入日志模块
from loguru import logger

# 导入提示词工具模块
import prompt_util


# 从问题中提取年份函数
def get_years_of_question(question):
    # 使用正则表达式提取年份
    years = re.findall('\d{4}', question)

    # 如果只提取到一个年份
    if len(years) == 1:
        # 处理上一年的情况
        if re.search('(([上前去]的?[1一]|[上去])年|[1一]年(前|之前))', question) and '上上年' not in question:
            last_year = int(years[0]) - 1
            years.append(str(last_year))
        # 处理前年或上上年的情况
        if re.search('((前|上上)年|[2两]年(前|之前))', question):
            last_last_year = int(years[0]) - 2
            years.append(str(last_last_year))
        # 处理前两年的情况
        if re.search('[上前去]的?[两2]年', question):
            last_year = int(years[0]) - 1
            last_last_year = int(years[0]) - 2
            years.append(str(last_year))
            years.append(str(last_last_year))

        # 处理下一年的情况
        if re.search('([后下]的?[1一]年|[1一]年(后|之后|过后))', question):
            next_year = int(years[0]) + 1
            years.append(str(next_year))
        # 处理后年的情况
        if re.search('[2两]年(后|之后|过后)', question):
            next_next_year = int(years[0]) + 2
            years.append(str(next_next_year))
        # 处理后两年的情况
        if re.search('(后|接下来|下)的?[两2]年', question):
            next_year = int(years[0]) + 1
            next_next_year = years[0] + 2
            years.append(str(next_year))
            years.append(str(next_next_year))

    # 如果提取到两个年份
    if len(years) == 2:
        # 处理年份范围的情况
        if re.search('\d{4}年?[到\-至]\d{4}年?', question):
            year0 = int(years[0])
            year1 = int(years[1])
            # 添加年份范围内的所有年份
            for year in range(min(year0, year1) + 1, max(year0, year1)):
                years.append(str(year))

    return years


# 从问题中匹配公司名称函数
def get_match_company_names(question, pdf_info):
    # 去除问题中的括号
    question = re.sub('[\(\)（）]', '', question)

    # 初始化匹配的公司列表
    matched_companys = []
    # 遍历PDF信息
    for k, v in pdf_info.items():
        company = v['company']  # 公司全称
        abbr = v['abbr']        # 公司简称
        # 如果公司全称在问题中
        if company in question:
            matched_companys.append(company)
        # 如果公司简称在问题中
        if abbr in question:
            matched_companys.append(abbr)
    return matched_companys


# 从问题中匹配PDF名称函数
def get_match_pdf_names(question, pdf_info):
    # 内部函数：获取两个字符串的重叠部分
    def get_matching_substrs(a, b):
        return ''.join(set(a).intersection(b))
    
    # 提取问题中的年份
    years = get_years_of_question(question)
    # 初始化匹配的PDF键列表
    match_keys = []
    # 遍历PDF信息
    for k, v in pdf_info.items():
        company = v['company']  # 公司全称
        abbr = v['abbr']        # 公司简称
        year = v['year'].replace('年', '').replace(' ', '')  # 年份
        # 如果公司全称和年份都在问题中
        if company in question and year in years:
            match_keys.append(k)
        # 如果公司简称和年份都在问题中
        if abbr in question and year in years:
            match_keys.append(k)
    # 去重
    match_keys = list(set(match_keys))
    # 计算重叠长度（去除年份后的匹配程度）
    overlap_len = [len(get_matching_substrs(x, re.sub('\d?', '', question))) for x in match_keys]
    # 按重叠长度排序
    match_keys = sorted(zip(match_keys, overlap_len), key=lambda x: x[1], reverse=True)
    # 如果匹配到多个结果
    if len(match_keys) > 1:
        # 检查是否所有结果的重合率都相同
        if len(set([t[1] for t in match_keys])) == 1:
            pass
        else:
            # 只保留重合率最高的结果
            logger.warning('匹配到多个结果{}'.format(match_keys))
            match_keys = match_keys[:1]
    # 提取PDF键
    match_keys = [k[0] for k in match_keys]
    return match_keys


# 获取问题中公司的名称、简称和代码函数
def get_company_name_and_abbr_code_of_question(pdf_keys, pdf_info):
    # 初始化公司信息列表
    company_names = []
    # 遍历PDF键
    for pdf_key in pdf_keys:
        # 添加公司全称、简称和代码
        company_names.append((pdf_info[pdf_key]['company'], pdf_info[pdf_key]['abbr'], pdf_info[pdf_key]['code']))
    return company_names


# 从回答中解析关键词函数
def parse_keyword_from_answer(anoy_question, answer):
    # 初始化关键词集合
    key_words = set()
    # 按换行分割回答
    key_word_list = answer.split('\n')
    # 遍历每一行
    for key_word in key_word_list:
        # 去除空格
        key_word = key_word.replace(' ', '')
        # 跳过不需要的关键词
        if (key_word.endswith('公司') and not key_word.endswith('股公司')) or re.search(
                r'(年报|财务报告|是否|最高|最低|相同|一样|相等|在的?时候|财务数据|详细数据|单位为|年$)', key_word):
            continue
        # 处理以"关键词"开头的行
        if key_word.startswith('关键词'):
            # 去除"关键词X:"前缀
            key_word = re.sub("关键词[1-9][:|：]", "", key_word)
            # 跳过不需要的关键词
            if key_word in ['金额', '单位','数据']:
                continue
            # 如果关键词在匿名问题中且长度大于1
            if  key_word in anoy_question and len(key_word) > 1:
                key_words.add(key_word)
    return list(key_words)


# 将问题中的公司名称和年份匿名化函数
def anoy_question_xx(question, real_company, years):
    # 复制问题
    question_new = question
    # 将公司名称替换为"XX公司"
    question_new = question_new.replace(real_company, 'XX公司')
    # 将年份替换为"XXXX"
    for year in years:
        question_new = question_new.replace(year, 'XXXX')

    return question_new


# 解析问题关键词函数
def parse_question_keywords(model, question, real_company, years):
    # 预处理问题：去除括号，统一问题格式
    question = re.sub('[\(\)（）]', '', question).replace('为？','是什么？').replace('是？','是什么？').replace('为多少','是多少')
    # 匿名化问题
    anoy_question = anoy_question_xx(question, real_company, years)
    # 进一步处理匿名问题，去除无关内容
    anoy_question = re.sub(r'(XX公司|XXXX年|XXXX|保留两位小数|对比|相比|报告期内|哪家|上市公司|第[1234567890一二三四五六七八九十]+[高低]|最[高低](的|的前|的后)?[1234567890一二三四五六七八九十]+家)', '', anoy_question)
    # 去除开头的"的"
    if anoy_question[0] == '的':
        anoy_question = anoy_question[1:]
    # 使用模型生成关键词
    answer = model(prompt_util.prompt_get_key_word.format(anoy_question))

    # 从回答中解析关键词
    key_words = parse_keyword_from_answer(anoy_question, answer)
    # 如果无法提取关键词，删除"的"再试一次
    if len(key_words) == 0:
        anoy_question = anoy_question.replace('的', '')
        answer = model(prompt_util.prompt_get_key_word.format(anoy_question))
        key_words = parse_keyword_from_answer(anoy_question, answer)
    # 如果仍然无法提取关键词，使用匿名问题作为关键词
    if len(key_words) == 0:
        logger.warning('无法提取关键词')
        key_words = [anoy_question]

    return anoy_question, key_words
