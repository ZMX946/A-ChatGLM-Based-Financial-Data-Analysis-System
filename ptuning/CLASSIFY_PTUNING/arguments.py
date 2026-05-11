# -*- coding: utf-8 -*-
"""
参数配置文件

该文件定义了模型训练和数据处理所需的参数类，使用 dataclass 进行结构化管理。
主要包含两个类：
1. ModelArguments：模型相关参数，如模型路径、配置、分词器等
2. DataTrainingArguments：数据相关参数，如数据集名称、文件路径、序列长度等
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    """
    模型相关参数类
    
    用于指定预训练模型、配置、分词器等信息，是模型微调的基础配置。
    """

    # 预训练模型路径或标识符
    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    
    # P-tuning v2 检查点路径
    ptuning_checkpoint: str = field(
        default=None, metadata={"help": "Path to p-tuning v2 checkpoints"}
    )
    
    # 配置文件名称或路径（如果与模型名称不同）
    config_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained config name or path if not the same as model_name"}
    )
    
    # 分词器名称或路径（如果与模型名称不同）
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "Pretrained tokenizer name or path if not the same as model_name"}
    )
    
    # 缓存目录，用于存储从 huggingface 下载的预训练模型
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Where to store the pretrained models downloaded from huggingface.co"},
    )
    
    # 是否使用快速分词器（由 tokenizers 库支持）
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Whether to use one of the fast tokenizer (backed by the tokenizers library) or not."},
    )
    
    # 模型版本（可以是分支名、标签名或提交 ID）
    model_revision: str = field(
        default="main",
        metadata={"help": "The specific model version to use (can be a branch name, tag name or commit id)."},
    )
    
    # 是否使用认证令牌（用于访问私有模型）
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": (
                "Will use the token generated when running `huggingface-cli login` (necessary to use this script "
                "with private models)."
            )
        },
    )
    
    # 是否自动调整位置嵌入（当 max_source_length 超过模型的位置嵌入时）
    resize_position_embeddings: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "Whether to automatically resize the position embeddings if `max_source_length` exceeds "
                "the model's position embeddings."
            )
        },
    )
    
    # 量化位数（用于模型量化）
    quantization_bit: Optional[int] = field(
        default=None
    )
    
    # 前缀序列长度（P-tuning v2 参数）
    pre_seq_len: Optional[int] = field(
        default=None
    )
    
    # 是否使用前缀投影（P-tuning v2 参数）
    prefix_projection: bool = field(
        default=False
    )


@dataclass
class DataTrainingArguments:
    """
    数据训练相关参数类
    
    用于指定训练和评估数据的配置，包括数据集名称、文件路径、序列长度等。
    """

    # 语言标识符（用于摘要任务）
    lang: Optional[str] = field(default=None, metadata={"help": "Language id for summarization."})

    # 数据集名称（通过 datasets 库使用）
    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "The name of the dataset to use (via the datasets library)."}
    )
    
    # 数据集配置名称
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "The configuration name of the dataset to use (via the datasets library)."}
    )
    
    # 提示列名（包含完整文本，用于摘要）
    prompt_column: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the column in the datasets containing the full texts (for summarization)."},
    )
    
    # 响应列名（包含摘要，用于摘要）
    response_column: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the column in the datasets containing the summaries (for summarization)."},
    )
    
    # 历史列名（包含聊天历史）
    history_column: Optional[str] = field(
        default=None,
        metadata={"help": "The name of the column in the datasets containing the history of chat."},
    )
    
    # 训练数据文件路径（jsonlines 或 csv 文件）
    train_file: Optional[str] = field(
        default=None, metadata={"help": "The input training data file (a jsonlines or csv file)."}
    )
    
    # 验证数据文件路径（用于评估指标）
    validation_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "An optional input evaluation data file to evaluate the metrics (rouge) on (a jsonlines or csv file)."
            )
        },
    )
    
    # 测试数据文件路径（用于评估指标）
    test_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "An optional input test data file to evaluate the metrics (rouge) on (a jsonlines or csv file)."
        },
    )
    
    # 是否覆盖缓存的训练和评估集
    overwrite_cache: bool = field(
        default=False, metadata={"help": "Overwrite the cached training and evaluation sets"}
    )
    
    # 预处理使用的进程数
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "The number of processes to use for the preprocessing."},
    )
    
    # 标记化后输入序列的最大长度
    max_source_length: Optional[int] = field(
        default=1024,
        metadata={
            "help": (
                "The maximum total input sequence length after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    
    # 标记化后目标文本的最大长度
    max_target_length: Optional[int] = field(
        default=128,
        metadata={
            "help": (
                "The maximum total sequence length for target text after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded."
            )
        },
    )
    
    # 验证目标文本的最大长度
    val_max_target_length: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "The maximum total sequence length for validation target text after tokenization. Sequences longer "
                "than this will be truncated, sequences shorter will be padded. Will default to `max_target_length`."
                "This argument is also used to override the ``max_length`` param of ``model.generate``, which is used "
                "during ``evaluate`` and ``predict``."
            )
        },
    )
    
    # 是否将所有样本填充到模型的最大句子长度
    pad_to_max_length: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to pad all samples to model maximum sentence length. "
                "If False, will pad the samples dynamically when batching to the maximum length in the batch. More "
                "efficient on GPU but very bad for TPU."
            )
        },
    )
    
    # 训练样本的最大数量（用于调试或快速训练）
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of training examples to this "
                "value if set."
            )
        },
    )
    
    # 评估样本的最大数量（用于调试或快速训练）
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of evaluation examples to this "
                "value if set."
            )
        },
    )
    
    # 预测样本的最大数量（用于调试或快速训练）
    max_predict_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "For debugging purposes or quicker training, truncate the number of prediction examples to this "
                "value if set."
            )
        },
    )
    
    # 评估时使用的 beam 数量
    num_beams: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "Number of beams to use for evaluation. This argument will be passed to ``model.generate``, "
                "which is used during ``evaluate`` and ``predict``."
            )
        },
    )
    
    # 在损失计算中是否忽略与填充标签对应的标记
    ignore_pad_token_for_loss: bool = field(
        default=True,
        metadata={"help": "Whether to ignore the tokens corresponding to padded labels in the loss computation or not."},
    )
    
    # 在每个源文本前添加的前缀（对 T5 模型有用）
    source_prefix: Optional[str] = field(
        default="", metadata={"help": "A prefix to add before every source text (useful for T5 models)."}
    )

    # 强制作为解码器开始标记后的第一个生成标记
    forced_bos_token: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "The token to force as the first generated token after the decoder_start_token_id."
                "Useful for multilingual models like mBART where the first generated token"
                "needs to be the target language token (Usually it is the target language token)"
            )
        },
    )

    def __post_init__(self):
        """
        初始化后处理方法
        
        验证参数的有效性：
        1. 确保至少提供了数据集名称或训练/验证/测试文件
        2. 验证文件扩展名是否为 csv 或 json
        3. 如果未设置 val_max_target_length，则使用 max_target_length 的值
        """
        if self.dataset_name is None and self.train_file is None and self.validation_file is None and self.test_file is None:
            raise ValueError("Need either a dataset name or a training/validation/test file.")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json"], "`train_file` should be a csv or a json file."
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1]
                assert extension in ["csv", "json"], "`validation_file` should be a csv or a json file."
        if self.val_max_target_length is None:
            self.val_max_target_length = self.max_target_length

