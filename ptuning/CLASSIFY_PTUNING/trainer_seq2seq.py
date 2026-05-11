# Copyright 2020 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
序列到序列训练器

该文件定义了 Seq2SeqTrainer 类，继承自 PrefixTrainer，用于序列到序列任务的训练、评估和预测。
主要功能包括：
1. 评估模型性能并返回指标
2. 运行预测并返回预测结果和指标
3. 执行评估步骤，处理生成的 tokens
4. 将张量填充到最大长度
"""

# 导入必要的类型提示
from typing import Any, Dict, List, Optional, Tuple, Union

# 导入 PyTorch 相关库
import torch
from torch import nn
from torch.utils.data import Dataset

# 导入 deepspeed 相关功能
#from transformers.deepspeed import is_deepspeed_zero3_enabled
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
# 导入 PrefixTrainer 基类
from trainer import PrefixTrainer
# 导入预测输出类型
from transformers.trainer_utils import PredictionOutput
# 导入日志功能
from transformers.utils import logging


# 初始化日志记录器
logger = logging.get_logger(__name__)


class Seq2SeqTrainer(PrefixTrainer):
    """
    序列到序列训练器类
    
    继承自 PrefixTrainer，专门用于处理序列到序列任务，如机器翻译、文本摘要等。
    提供了评估、预测和自定义预测步骤的功能。
    """
    
    def evaluate(
        self,
        eval_dataset: Optional[Dataset] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
        **gen_kwargs
    ) -> Dict[str, float]:
        """
        运行评估并返回指标

        调用脚本负责提供计算指标的方法，因为指标是任务相关的
        （通过 `compute_metrics` 参数传递给初始化方法）。

        您也可以子类化并覆盖此方法以注入自定义行为。

        参数:
            eval_dataset (`Dataset`, *可选*):
                如果您希望覆盖 `self.eval_dataset`，请传递一个数据集。如果它是一个 [`~datasets.Dataset`]，
                则会自动删除不被 `model.forward()` 方法接受的列。它必须实现 `__len__` 方法。
            ignore_keys (`List[str]`, *可选*):
                模型输出（如果是字典）中应在收集预测时忽略的键列表。
            metric_key_prefix (`str`, *可选*, 默认值为 `"eval"`):
                用作指标键前缀的可选前缀。例如，如果前缀是 `"eval"`（默认值），则指标 "bleu" 将被命名为 "eval_bleu"
            max_length (`int`, *可选*):
                使用 generate 方法进行预测时要使用的最大目标长度。
            num_beams (`int`, *可选*):
                使用 generate 方法进行预测时将使用的 beam search  beam 数。1 表示不使用 beam search。
            gen_kwargs:
                额外的 `generate` 特定参数。

        返回:
            包含评估损失和从预测计算的潜在指标的字典。该字典还包含来自训练状态的轮次号。
        """

        # 复制生成参数，避免修改原始参数
        gen_kwargs = gen_kwargs.copy()
        # 如果未指定最大长度，则使用 args 中的 generation_max_length
        if gen_kwargs.get("max_length") is None and gen_kwargs.get("max_new_tokens") is None:
            gen_kwargs["max_length"] = self.args.generation_max_length
        # 如果未指定 beam 数，则使用 args 中的 generation_num_beams
        gen_kwargs["num_beams"] = (
            gen_kwargs["num_beams"] if gen_kwargs.get("num_beams") is not None else self.args.generation_num_beams
        )
        # 保存生成参数，供后续使用
        self._gen_kwargs = gen_kwargs

        # 调用父类的 evaluate 方法执行评估
        return super().evaluate(eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)

    def predict(
        self,
        test_dataset: Dataset,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "test",
        **gen_kwargs
    ) -> PredictionOutput:
        """
        运行预测并返回预测结果和潜在指标

        根据数据集和用例，测试数据集可能包含标签。在这种情况下，此方法也会返回指标，如 `evaluate()` 中所示。

        参数:
            test_dataset (`Dataset`):
                要运行预测的数据集。如果它是一个 [`~datasets.Dataset`]，则会自动删除不被 `model.forward()` 方法接受的列。必须实现 `__len__` 方法
            ignore_keys (`List[str]`, *可选*):
                模型输出（如果是字典）中应在收集预测时忽略的键列表。
            metric_key_prefix (`str`, *可选*, 默认值为 `"eval"`):
                用作指标键前缀的可选前缀。例如，如果前缀是 `"eval"`（默认值），则指标 "bleu" 将被命名为 "eval_bleu"
            max_length (`int`, *可选*):
                使用 generate 方法进行预测时要使用的最大目标长度。
            num_beams (`int`, *可选*):
                使用 generate 方法进行预测时将使用的 beam search  beam 数。1 表示不使用 beam search。
            gen_kwargs:
                额外的 `generate` 特定参数。

        <提示>

        如果您的预测或标签具有不同的序列长度（例如，因为您在 token 分类任务中使用动态填充），
        则预测将被填充（在右侧）以允许连接到一个数组中。填充索引为 -100。

        </提示>

        返回: *NamedTuple* 一个具有以下键的命名元组：

            - predictions (`np.ndarray`): 对 `test_dataset` 的预测。
            - label_ids (`np.ndarray`, *可选*): 标签（如果数据集包含一些）。
            - metrics (`Dict[str, float]`, *可选*): 潜在的指标字典（如果数据集包含标签）。
        """

        # 复制生成参数，避免修改原始参数
        gen_kwargs = gen_kwargs.copy()
        # 如果未指定最大长度，则使用 args 中的 generation_max_length
        if gen_kwargs.get("max_length") is None and gen_kwargs.get("max_new_tokens") is None:
            gen_kwargs["max_length"] = self.args.generation_max_length
        # 如果未指定 beam 数，则使用 args 中的 generation_num_beams
        gen_kwargs["num_beams"] = (
            gen_kwargs["num_beams"] if gen_kwargs.get("num_beams") is not None else self.args.generation_num_beams
        )
        # 保存生成参数，供后续使用
        self._gen_kwargs = gen_kwargs

        # 调用父类的 predict 方法执行预测
        return super().predict(test_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix)

    def prediction_step(
        self,
        model: nn.Module,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        使用 `inputs` 在 `model` 上执行评估步骤

        子类化并覆盖以注入自定义行为。

        参数:
            model (`nn.Module`):
                要评估的模型。
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                模型的输入和目标。

                字典将在被送入模型之前被解包。大多数模型期望目标在 `labels` 参数下。
                请查看模型的文档以了解所有接受的参数。
            prediction_loss_only (`bool`):
                是否仅返回损失。

        返回:
            Tuple[Optional[float], Optional[torch.Tensor], Optional[torch.Tensor]]: 一个包含损失、logits 和标签的元组（每个都是可选的）。
        """

        # 如果不使用生成进行预测或只需要损失，则调用父类的 prediction_step 方法
        if not self.args.predict_with_generate or prediction_loss_only:
            return super().prediction_step(
                model, inputs, prediction_loss_only=prediction_loss_only, ignore_keys=ignore_keys
            )

        # 检查输入中是否包含标签
        has_labels = "labels" in inputs
        # 准备输入（处理设备等）
        inputs = self._prepare_inputs(inputs)

        # XXX: 为 fairscale 也适配 synced_gpus
        # 复制生成参数，避免修改原始参数
        gen_kwargs = self._gen_kwargs.copy()
        # 如果未指定最大长度，则使用模型配置中的 max_length
        if gen_kwargs.get("max_length") is None and gen_kwargs.get("max_new_tokens") is None:
            gen_kwargs["max_length"] = self.model.config.max_length
        # 如果未指定 beam 数，则使用模型配置中的 num_beams
        gen_kwargs["num_beams"] = (
            gen_kwargs["num_beams"] if gen_kwargs.get("num_beams") is not None else self.model.config.num_beams
        )
        # 设置默认的 synced_gpus 值（如果启用了 deepspeed zero3，则为 True）
        default_synced_gpus = True if is_deepspeed_zero3_enabled() else False
        gen_kwargs["synced_gpus"] = (
            gen_kwargs["synced_gpus"] if gen_kwargs.get("synced_gpus") is not None else default_synced_gpus
        )

        # 将输入中的注意力掩码、位置 IDs 和全局注意力掩码添加到生成参数中
        if "attention_mask" in inputs:
            gen_kwargs["attention_mask"] = inputs.get("attention_mask", None)
        if "position_ids" in inputs:
            gen_kwargs["position_ids"] = inputs.get("position_ids", None)
        if "global_attention_mask" in inputs:
            gen_kwargs["global_attention_mask"] = inputs.get("global_attention_mask", None)

        # 准备生成输入
        # 一些 encoder-decoder 模型可能有不同的编码器，因此有不同的模型输入名称
        if hasattr(self.model, "encoder") and self.model.encoder.main_input_name != self.model.main_input_name:
            generation_inputs = inputs[self.model.encoder.main_input_name]
        else:
            generation_inputs = inputs[self.model.main_input_name]

        # 将 input_ids 添加到生成参数中
        gen_kwargs["input_ids"] = generation_inputs
        # 生成 tokens
        generated_tokens = self.model.generate(**gen_kwargs)
        # 移除输入部分，只保留生成的部分
        generated_tokens = generated_tokens[:, generation_inputs.size()[-1]:]

        # 如果批处理长度小于最大长度，则输出应被填充
        if gen_kwargs.get("max_length") is not None and generated_tokens.shape[-1] < gen_kwargs["max_length"]:
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_kwargs["max_length"])
        elif gen_kwargs.get("max_new_tokens") is not None and generated_tokens.shape[-1] < (
            gen_kwargs["max_new_tokens"] + 1
        ):
            generated_tokens = self._pad_tensors_to_max_len(generated_tokens, gen_kwargs["max_new_tokens"] + 1)

        # 初始化损失为 None
        loss = None

        # 如果只需要损失，则返回 (loss, None, None)
        if self.args.prediction_loss_only:
            return (loss, None, None)

        # 如果有标签，则处理标签
        if has_labels:
            labels = inputs["labels"]
            # 如果标签长度小于最大长度，则填充标签
            if gen_kwargs.get("max_length") is not None and labels.shape[-1] < gen_kwargs["max_length"]:
                labels = self._pad_tensors_to_max_len(labels, gen_kwargs["max_length"])
            elif gen_kwargs.get("max_new_tokens") is not None and labels.shape[-1] < (
                gen_kwargs["max_new_tokens"] + 1
            ):
                labels = self._pad_tensors_to_max_len(labels, (gen_kwargs["max_new_tokens"] + 1))
        else:
            labels = None

        # 返回 (loss, generated_tokens, labels)
        return (loss, generated_tokens, labels)

    def _pad_tensors_to_max_len(self, tensor, max_length):
        """
        将张量填充到最大长度

        参数:
            tensor: 要填充的张量
            max_length: 最大长度

        返回:
            填充后的张量
        """
        # 获取填充 token ID
        if self.tokenizer is not None and hasattr(self.tokenizer, "pad_token_id"):
            # 如果 PAD token 未定义，至少 EOS token 必须定义
            pad_token_id = (
                self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
            )
        else:
            if self.model.config.pad_token_id is not None:
                pad_token_id = self.model.config.pad_token_id
            else:
                raise ValueError("Pad_token_id must be set in the configuration of the model, in order to pad tensors")

        # 创建填充张量
        padded_tensor = pad_token_id * torch.ones(
            (tensor.shape[0], max_length), dtype=tensor.dtype, device=tensor.device
        )
        # 将原始张量复制到填充张量的前面部分
        padded_tensor[:, : tensor.shape[-1]] = tensor
        return padded_tensor
