from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelArguments:
    """
    模型参数类，定义了用于微调的模型、配置和分词器相关参数。
    """

    model_name_or_path: str = field(
        metadata={"help": "预训练模型的路径或huggingface.co/models中的模型标识符"}
    )
    ptuning_checkpoint: str = field(
        default=None, metadata={"help": "P-tuning v2检查点的路径"}
    )
    config_name: Optional[str] = field(
        default=None, metadata={"help": "预训练配置的名称或路径，如果与model_name不同"}
    )
    tokenizer_name: Optional[str] = field(
        default=None, metadata={"help": "预训练分词器的名称或路径，如果与model_name不同"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "存储从huggingface.co下载的预训练模型的位置"},
    )
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "是否使用快速分词器（由tokenizers库支持）"},
    )
    model_revision: str = field(
        default="main",
        metadata={"help": "要使用的特定模型版本（可以是分支名称、标签名称或提交ID）"},
    )
    use_auth_token: bool = field(
        default=False,
        metadata={
            "help": (
                "将使用运行`huggingface-cli login`时生成的令牌（使用此脚本处理私有模型时必需）"
            )
        },
    )
    resize_position_embeddings: Optional[bool] = field(
        default=None,
        metadata={
            "help": (
                "如果`max_source_length`超过模型的位置嵌入，是否自动调整位置嵌入的大小"
            )
        },
    )
    quantization_bit: Optional[int] = field(
        default=None, metadata={"help": "量化位数"}
    )
    pre_seq_len: Optional[int] = field(
        default=None, metadata={"help": "前缀序列长度"}
    )
    prefix_projection: bool = field(
        default=False, metadata={"help": "是否使用前缀投影"}
    )


@dataclass
class DataTrainingArguments:
    """
    数据训练参数类，定义了用于模型训练和评估的输入数据相关参数。
    """

    lang: Optional[str] = field(default=None, metadata={"help": "摘要的语言ID"})

    dataset_name: Optional[str] = field(
        default=None, metadata={"help": "要使用的数据集名称（通过datasets库）"}
    )
    dataset_config_name: Optional[str] = field(
        default=None, metadata={"help": "要使用的数据集配置名称（通过datasets库）"}
    )
    prompt_column: Optional[str] = field(
        default=None,
        metadata={"help": "数据集中包含完整文本的列名（用于摘要）"},
    )
    response_column: Optional[str] = field(
        default=None,
        metadata={"help": "数据集中包含摘要的列名（用于摘要）"},
    )
    history_column: Optional[str] = field(
        default=None,
        metadata={"help": "数据集中包含聊天历史的列名"},
    )
    train_file: Optional[str] = field(
        default=None, metadata={"help": "输入训练数据文件（jsonlines或csv文件）"}
    )
    validation_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "可选的输入评估数据文件，用于评估指标（rouge）（jsonlines或csv文件）"
            )
        },
    )
    test_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "可选的输入测试数据文件，用于评估指标（rouge）（jsonlines或csv文件）"
        },
    )
    overwrite_cache: bool = field(
        default=False, metadata={"help": "覆盖缓存的训练和评估集"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "用于预处理的进程数"},
    )
    max_source_length: Optional[int] = field(
        default=1024,
        metadata={
            "help": (
                "分词后输入序列的最大总长度。超过此长度的序列将被截断，较短的序列将被填充"
            )
        },
    )
    max_target_length: Optional[int] = field(
        default=128,
        metadata={
            "help": (
                "分词后目标文本的最大总长度。超过此长度的序列将被截断，较短的序列将被填充"
            )
        },
    )
    val_max_target_length: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "分词后验证目标文本的最大总长度。超过此长度的序列将被截断，较短的序列将被填充。默认为`max_target_length`。"
                "此参数还用于覆盖`model.generate`的``max_length``参数，该参数在``evaluate``和``predict``期间使用"
            )
        },
    )
    pad_to_max_length: bool = field(
        default=False,
        metadata={
            "help": (
                "是否将所有样本填充到模型的最大句子长度。"
                "如果为False，将在批处理时动态填充到批处理中的最大长度。在GPU上更高效，但对TPU非常不利"
            )
        },
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "用于调试目的或更快的训练，如果设置，将训练示例数量截断到此值"
            )
        },
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "用于调试目的或更快的训练，如果设置，将评估示例数量截断到此值"
            )
        },
    )
    max_predict_samples: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "用于调试目的或更快的训练，如果设置，将预测示例数量截断到此值"
            )
        },
    )
    num_beams: Optional[int] = field(
        default=None,
        metadata={
            "help": (
                "用于评估的beam数量。此参数将传递给``model.generate``，"
                "该参数在``evaluate``和``predict``期间使用"
            )
        },
    )
    ignore_pad_token_for_loss: bool = field(
        default=True,
        metadata={
            "help": "是否在损失计算中忽略与填充标签对应的标记"
        },
    )
    source_prefix: Optional[str] = field(
        default="", metadata={"help": "在每个源文本前添加的前缀（对T5模型有用）"}
    )

    forced_bos_token: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "在decoder_start_token_id之后强制作为第一个生成标记的标记。"
                "对多语言模型如mBART有用，其中第一个生成的标记"
                "需要是目标语言标记（通常是目标语言标记）"
            )
        },
    )



    def __post_init__(self):
        """
        初始化后检查参数有效性
        """
        if self.dataset_name is None and self.train_file is None and self.validation_file is None and self.test_file is None:
            raise ValueError("需要数据集名称或训练/验证/测试文件")
        else:
            if self.train_file is not None:
                extension = self.train_file.split(".")[-1]
                assert extension in ["csv", "json"], "`train_file`应该是csv或json文件"
            if self.validation_file is not None:
                extension = self.validation_file.split(".")[-1]
                assert extension in ["csv", "json"], "`validation_file`应该是csv或json文件"
        if self.val_max_target_length is None:
            self.val_max_target_length = self.max_target_length

