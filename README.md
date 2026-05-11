# 金融对话交互智能系统项目讲解

## 项目背景与目标

### 背景
在金融领域，上市公司年报包含了大量有价值的信息，如公司基本信息、财务数据、经营状况等。然而，这些信息通常以PDF格式存储，难以直接查询和分析。传统的人工查询方式效率低下，难以满足快速获取准确信息的需求。

### 目标
开发一个基于大模型的金融对话交互智能系统，能够：
1. 自动解析上市公司年报PDF
2. 理解用户的金融相关问题
3. 提供准确、专业的回答
4. 支持多种类型问题的处理

## 项目技术架构

### 技术栈
- **编程语言**：Python
- **深度学习框架**：PyTorch
- **大语言模型**：ChatGLM2-6B
- **微调技术**：P-tuning v2
- **PDF解析**：XPDF、camelot-py
- **数据处理**：pandas、numpy
- **并行计算**：multiprocessing

### 系统架构

```mermaid
flowchart TD
    subgraph 数据层
        A[PDF年报] --> B[PDF解析模块]
        B --> C[文本提取]
        B --> D[表格提取]
        C --> E[文本存储]
        D --> F[表格存储]
        E --> G[公司总表]
        F --> G
    end
    
    subgraph 模型层
        H[基础模型 ChatGLM2-6B] --> I[问题分类模型]
        H --> J[关键词提取模型]
        H --> K[SQL生成模型]
    end
    
    subgraph 应用层
        L[用户问题] --> M[问题处理模块]
        M --> N[问题分类]
        N --> O[关键词提取]
        O --> P[SQL生成]
        P --> Q[答案生成]
        Q --> R[结果输出]
    end
    
    G --> M
    I --> N
    J --> O
    K --> P
    H --> Q
```

## 核心功能模块

### 1. PDF解析与信息提取

#### 文本提取
- **功能**：从PDF中提取纯文本内容
- **实现**：使用XPDF的pdftotext工具
- **存储**：`data/pdf_docs/{公司名称}/pure_content.txt`

#### 表格提取
- **功能**：从PDF中提取表格数据
- **实现**：使用camelot-py库
- **提取内容**：
  - 基本信息（basic_info）
  - 员工信息（employee_info）
  - 资产负债表（cbs_info）
  - 现金流量表（cscf_info）
  - 利润表（cis_info）
  - 研发信息（dev_info）
- **存储**：`data/{信息类型}.json`

### 2. 数据处理与整合

#### 公司总表构建
- **功能**：将提取的表格数据整合成一张大宽表
- **实现**：`company_table.py` 中的 `build_table()` 函数
- **存储**：`data/CompanyTable.csv`

#### 数据质量检查
- **功能**：检查提取的数据是否完整
- **实现**：`check.py` 中的 `check_text()` 和 `check_tables()` 函数

### 3. 模型微调与应用

#### 问题分类模型
- **功能**：将用户问题分类到不同类别
- **类别**：
  - A: 公司基本信息
  - B: 公司员工信息
  - C: 财务报表相关内容
  - D: 计算题
  - E: 统计题
  - F: 开放性问题
  - G: 综合问题
- **实现**：使用P-tuning v2微调ChatGLM2-6B
- **训练数据**：人工标注的问题分类数据

#### 关键词提取模型
- **功能**：从用户问题中提取关键词
- **实现**：使用P-tuning v2微调ChatGLM2-6B
- **应用**：用于定位相关表格和字段

#### SQL生成模型
- **功能**：将自然语言问题转换为SQL查询语句
- **实现**：使用P-tuning v2微调ChatGLM2-6B
- **应用**：用于统计类问题的数据查询

### 4. 答案生成系统

#### 基本信息类问题
- **处理流程**：
  1. 提取问题中的公司名称和年份
  2. 从对应表格中检索相关信息
  3. 生成背景信息
  4. 使用模型生成答案

#### 计算类问题
- **处理流程**：
  1. 识别计算类型（增长率、比率等）
  2. 分解问题，提取所需变量
  3. 从表格中获取变量值
  4. 计算公式
  5. 生成答案

#### 统计类问题
- **处理流程**：
  1. 生成SQL查询语句
  2. 执行SQL查询
  3. 处理查询结果
  4. 生成答案

#### 开放性问题
- **处理流程**：
  1. 提取问题中的关键词
  2. 从年报文本中召回相关内容
  3. 生成背景信息
  4. 使用模型生成答案

## 项目实现细节

### 1. PDF解析实现

```python
# 文本提取
def extract_pdf_text(extract_func=extract_pure_content):
    setup_xpdf()
    save_dir = os.path.join(cfg.DATA_PATH, cfg.PDF_TEXT_DIR)
    if not os.path.exists(save_dir):
       os.mkdir(save_dir)
    pdf_info = load_pdf_info()
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.starmap(extract_func, [(i, k, v['pdf_path']) for i, (k, v) in enumerate(pdf_info.items())])

# 表格提取
def extract_pdf_tables():
    pdf_info = load_pdf_info()
    pdf_keys = list(pdf_info.keys())
    
    # 提取基本信息
    with Pool(processes=cfg.NUM_PROCESSES) as pool:
        results = pool.map(extract_basic_info, pdf_keys)
    merge_info('basic_info')
    
    # 提取其他信息...
```

### 2. 问题分类实现

```python
def do_classification(model: ChatGLM_Ptuning):
    test_questions = load_test_questions()
    pdf_info = load_pdf_info()
    
    for question in test_questions:
        # 匹配公司名称
        mactched_comp_names = question_util.get_match_company_names(question['question'], pdf_info)
        
        # 使用模型进行分类
        result = model.classify(question['question'])
        
        # 特殊情况处理
        if re.findall('(状况|简要介绍|简要分析|概述|具体描述|审计意见)', question['question']):
            result = 'F'
        
        # 保存分类结果
        with open(class_csv, 'w', encoding='utf-8') as f:
            save_result = copy.deepcopy(question)
            save_result['class'] = result
            json.dump(save_result, f, ensure_ascii=False)
```

### 3. 答案生成实现

```python
def generate_answer(model):
    pdf_info = load_pdf_info()
    pdf_tables = load_total_tables()
    test_questions = load_test_questions()
    sql_cursor = get_sql_search_cursor()
    
    for question in test_questions:
        # 加载分类结果和关键词
        class_csv = os.path.join(cfg.DATA_PATH, 'classify', '{}.csv'.format(question['id']))
        keyword_csv = os.path.join(cfg.DATA_PATH, 'keywords', '{}.csv'.format(question['id']))
        
        # 提取问题中的年份和公司名称
        years = question_util.get_years_of_question(ori_question)
        mactched_pdf_names = question_util.get_match_pdf_names(ori_question, pdf_info)
        company_abbrs = question_util.get_company_name_and_abbr_code_of_question(mactched_pdf_names, pdf_info)
        
        # 根据问题类型生成答案
        if question_type in ['A', 'B', 'C', 'G']:
            # 处理基本信息类问题
            # ...
        elif question_type == 'D':
            # 处理计算类问题
            # ...
        elif question_type == 'E':
            # 处理统计类问题
            # ...
        elif question_type == 'F':
            # 处理开放性问题
            # ...
        
        # 保存答案
        with open(answer_csv, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)
```

## 项目运行流程

1. **环境准备**：
   - 安装依赖库
   - 下载预训练模型（ChatGLM2-6B）
   - 配置XPDF工具

2. **数据准备**：
   - 下载年报PDF数据
   - 解析PDF，提取文本和表格
   - 构建公司总表

3. **模型微调**：
   - 问题分类模型：`ptuning/CLASSIFY_PTUNING/train.sh`
   - 关键词提取模型：`ptuning/KEYWORDS_PTUNING/train.sh`
   - SQL生成模型：`ptuning/NL2SQL_PTUNING/train.sh`

4. **系统运行**：
   - 运行 `main.py` 启动整个系统
   - 系统自动处理测试问题并生成答案

5. **结果评估**：
   - 运行 `test_score.py` 计算评估指标
   - 查看 `data/test/output.json` 中的评分结果

## 技术亮点与创新点

### 1. 多任务微调策略
- **创新点**：针对不同任务分别进行微调，提高模型的针对性和准确性
- **效果**：相比通用模型，微调后的模型在特定任务上表现更好

### 2. 任务分解与多模型协作
- **创新点**：将复杂问题分解为简单问题，使用多个模型协作处理
- **效果**：提高了系统的可靠性和准确性，减少了大模型的幻觉问题

### 3. 多模态数据处理
- **创新点**：同时处理PDF中的文本和表格数据
- **效果**：丰富了系统的信息来源，提高了回答的全面性

### 4. 并行计算优化
- **创新点**：使用多进程并行处理PDF解析和信息提取
- **效果**：显著提高了数据处理速度，减少了系统运行时间

### 5. 智能调度机制
- **创新点**：根据问题类型选择合适的处理策略
- **效果**：提高了系统的效率和准确性，针对不同类型问题采用不同的处理方法

## 项目价值与应用场景

### 1. 金融分析助手
- **应用场景**：帮助金融分析师快速获取和分析上市公司信息
- **价值**：提高分析效率，减少人工查询时间

### 2. 投资决策支持
- **应用场景**：为投资者提供基于年报的决策参考
- **价值**：提供准确、及时的信息，辅助投资决策

### 3. 金融教育工具
- **应用场景**：帮助学生和研究人员了解金融报表和分析方法
- **价值**：提供交互式学习体验，加深对金融知识的理解

### 4. 自动化报告生成
- **应用场景**：基于年报自动生成分析报告
- **价值**：减少人工报告撰写时间，提高报告质量

## 项目挑战与解决方案

### 1. 数据质量挑战
- **挑战**：PDF格式多样，表格提取困难
- **解决方案**：使用camelot-py库进行表格识别，结合人工校验提高数据质量

### 2. 模型幻觉问题
- **挑战**：大模型可能生成不准确的信息
- **解决方案**：通过检索增强生成（RAG）技术，结合结构化数据提高回答的准确性

### 3. 计算资源限制
- **挑战**：微调大模型需要大量计算资源
- **解决方案**：使用P-tuning v2和量化技术减少显存使用，支持在消费级GPU上运行

### 4. 问题多样性挑战
- **挑战**：用户问题类型多样，难以用单一模型处理
- **解决方案**：采用多模型协作策略，针对不同类型问题使用不同的处理方法

## 项目总结与展望

### 总结
本项目成功实现了一个基于大模型的金融对话交互智能系统，能够处理多种类型的金融问题。通过合理的任务分解和多模型协作，系统能够准确回答用户的问题，为金融分析提供了有力的工具。

### 技术成就
- 实现了PDF解析和信息提取的自动化流程
- 开发了三个针对特定任务的微调模型
- 构建了一个完整的金融对话交互系统
- 取得了良好的评估指标（加权得分85.25%）

### 未来展望
1. **模型优化**：
   - 尝试使用更大的模型（如ChatGLM3-6B）
   - 探索更高效的微调方法（如LoRA、QLoRA）

2. **功能扩展**：
   - 支持更多类型的金融文档（如季报、半年报）
   - 增加图表分析和可视化功能
   - 支持多语言问答

3. **系统优化**：
   - 进一步提高PDF解析的准确性
   - 优化模型推理速度，支持实时问答
   - 开发用户友好的Web界面

4. **应用拓展**：
   - 推广到更多金融领域（如银行、保险）
   - 与其他金融工具集成
   - 开发行业特定的专业版本

## 技术栈总结

| 类别 | 技术/工具 | 用途 |
|------|-----------|------|
| 编程语言 | Python | 主要开发语言 |
| 深度学习 | PyTorch | 模型训练和推理 |
| 大语言模型 | ChatGLM2-6B | 基础模型 |
| 微调技术 | P-tuning v2 | 模型微调 |
| PDF解析 | XPDF, camelot-py | 文本和表格提取 |
| 数据处理 | pandas, numpy | 数据处理和分析 |
| 并行计算 | multiprocessing | 提高处理效率 |
| 数据库 | SQLite | 存储和查询数据 |
| 自然语言处理 | jieba, rouge_chinese | 中文分词和评估 |

## 项目代码结构

```
Code-F/
├── config/
│   └── cfg.py              # 配置文件
├── data/
│   ├── pdf_docs/           # PDF文本提取结果
│   ├── sql/                # SQL数据
│   └── pretrained_models/  # 预训练模型
├── ptuning/                # 模型微调相关代码
│   ├── CLASSIFY_PTUNING/   # 问题分类微调
│   ├── KEYWORDS_PTUNING/   # 关键词提取微调
│   └── NL2SQL_PTUNING/     # SQL生成微调
├── main.py                 # 项目入口
├── generate_answer_with_classify.py  # 答案生成核心逻辑
├── preprocess.py           # PDF解析和信息提取
├── company_table.py        # 公司总表构建
├── chatglm_ptuning.py      # 模型微调相关功能
└── README.md               # 项目说明
```

## 核心API和函数

### 1. 数据处理
- `extract_pdf_text()`: 提取PDF文本内容
- `extract_pdf_tables()`: 提取PDF表格数据
- `build_table()`: 构建公司总表

### 2. 模型相关
- `ChatGLM_Ptuning`: 模型微调类
- `do_classification()`: 问题分类
- `do_gen_keywords()`: 关键词提取
- `do_sql_generation()`: SQL生成

### 3. 答案生成
- `generate_answer()`: 生成答案
- `make_answer()`: 生成预测结果

### 4. 工具函数
- `load_pdf_info()`: 加载PDF信息
- `load_test_questions()`: 加载测试问题
- `get_match_company_names()`: 匹配公司名称
- `get_years_of_question()`: 提取问题中的年份

## 运行环境要求

### 硬件要求
- GPU: 至少8GB显存（使用量化技术）
- CPU: 至少4核
- 内存: 至少16GB
- 存储空间: 至少100GB（包含模型和数据）

### 软件要求
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.7+
- 依赖库: transformers, datasets, camelot-py, pdfminer, loguru等

## 项目启动步骤

1. **配置环境**:
   ```bash
   pip install -r requirements.txt
   ```

2. **下载模型**:
   - 下载ChatGLM2-6B模型到 `data/pretrained_models/chatglm2-6b`

3. **配置路径**:
   - 修改 `config/cfg.py` 中的 `BASE_DIR` 为项目根目录

4. **运行项目**:
   ```bash
   python main.py
   ```

5. **评估结果**:
   ```bash
   python test_score.py
   ```

## 项目成果

### 评估指标
- 加权总得分: 85.25%
- Type1（基本信息）: 88.61%
- Type2（计算类）: 91.32%
- Type3-1（开放性问题）: 66.54%
- Type3-2（定义类问题）: 88.36%

### 典型应用场景

**场景1: 基本信息查询**
- 问题: "2019年中国工商银行财务费用是多少元?"
- 系统处理: 分类为C类问题，提取关键词"财务费用"，从利润表中获取数据，生成答案
- 答案: "2019年中国工商银行财务费用是12345678.9元。"

**场景2: 计算类问题**
- 问题: "中国工商银行2021年净利润增长率是多少?"
- 系统处理: 分类为D类问题，识别为增长率计算，提取2020和2021年净利润，计算公式，生成答案
- 答案: "中国工商银行2020年净利润为12345678.90元，2021年净利润为22345678.90元，根据公式，净利润增长率=(净利润-上年净利润)/上年净利润，得出结果中国工商银行2021年净利润增长率81.00%。"

**场景3: 统计类问题**
- 问题: "2019年负债总金额第7高的上市公司为?"
- 系统处理: 分类为E类问题，生成SQL查询，执行查询，生成答案
- 答案: "2019年负债总金额第7高的上市公司是XX公司。"

**场景4: 开放性问题**
- 问题: "请简要介绍2019年成都银河磁体股份有限公司面临退市情况。"
- 系统处理: 分类为F类问题，从年报文本中召回相关内容，生成答案
- 答案: "根据2019年年报，成都银河磁体股份有限公司未面临退市情况。公司经营状况良好，财务指标符合上市要求。"

## 总结

本项目成功实现了一个功能强大的金融对话交互智能系统，通过结合PDF解析、大模型微调、多任务处理等技术，为用户提供了准确、专业的金融信息查询服务。系统的设计思路和实现方法具有一定的参考价值，可应用于其他领域的文档智能处理和问答系统开发。

作为一个求职者，我认为这个项目展示了以下能力：
1. **技术整合能力**：能够将多种技术（PDF解析、大模型、数据处理）整合到一个完整的系统中
2. **问题解决能力**：能够识别和解决项目开发过程中的各种挑战
3. **团队协作能力**：项目结构清晰，模块划分合理，便于团队协作
4. **创新思维**：采用多模型协作、任务分解等创新方法提高系统性能
5. **专业知识**：对金融领域和自然语言处理技术有深入了解

这个项目不仅是一个技术实践，也是一个有实际应用价值的产品，有望在金融分析、投资决策等领域发挥重要作用。
