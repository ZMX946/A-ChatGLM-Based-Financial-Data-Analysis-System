# coding=utf-8
# Copyright 2020-present the HuggingFace Inc. team.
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
前缀训练器类

该文件定义了 PrefixTrainer 类，继承自 transformers.Trainer，用于支持 P-tuning 微调方法。
主要功能是重写了 _save 方法，添加了 save_changed 参数来控制是否只保存变化的参数（即只保存 PrefixEncoder 的参数）。
"""
import os
from typing import Optional
from transformers import Trainer

import torch
from transformers.modeling_utils import PreTrainedModel, unwrap_model
from transformers.utils import logging

logger = logging.get_logger(__name__)

# 模型权重文件名
WEIGHTS_NAME = "pytorch_model.bin"
# 训练参数文件名
TRAINING_ARGS_NAME = "training_args.bin"


class PrefixTrainer(Trainer):
    """
    前缀训练器类
    
    继承自 transformers.Trainer，专门用于 P-tuning 微调方法。
    主要特点是可以选择只保存变化的参数（即 PrefixEncoder 的参数），
    而不是保存整个模型，从而减小模型文件大小。
    """
    
    def __init__(self, *args, save_changed=False, **kwargs):
        """
        初始化方法
        
        参数:
            *args: 传递给父类 Trainer 的位置参数
            save_changed (bool, 默认为 False): 是否只保存变化的参数
            **kwargs: 传递给父类 Trainer 的关键字参数
        """
        # 保存 save_changed 参数
        self.save_changed = save_changed
        # 调用父类的初始化方法
        super().__init__(*args, **kwargs)

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        """
        保存模型和训练参数
        
        重写父类的 _save 方法，添加了只保存变化参数的功能。
        
        参数:
            output_dir (Optional[str], 默认为 None): 保存目录，如果为 None 则使用 self.args.output_dir
            state_dict: 模型状态字典，如果为 None 则使用 self.model.state_dict()
        """
        # 如果执行此函数，我们是进程零，因此不需要检查
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        # 创建输出目录（如果不存在）
        os.makedirs(output_dir, exist_ok=True)
        # 记录保存日志
        logger.info(f"Saving model checkpoint to {output_dir}")
        
        # 使用 `save_pretrained()` 保存训练好的模型和配置
        # 然后可以使用 `from_pretrained()` 重新加载
        if not isinstance(self.model, PreTrainedModel):
            # 如果模型不是 PreTrainedModel 类型
            if isinstance(unwrap_model(self.model), PreTrainedModel):
                # 如果 unwrap 后的模型是 PreTrainedModel 类型
                if state_dict is None:
                    # 如果没有提供 state_dict，则获取模型的 state_dict
                    state_dict = self.model.state_dict()
                # 保存 unwrap 后的模型
                unwrap_model(self.model).save_pretrained(output_dir, state_dict=state_dict)
            else:
                # 如果模型不是 PreTrainedModel 类型，只保存其 state_dict
                logger.info("Trainer.model is not a `PreTrainedModel`, only saving its state dict.")
                if state_dict is None:
                    # 如果没有提供 state_dict，则获取模型的 state_dict
                    state_dict = self.model.state_dict()
                # 保存 state_dict 到文件
                torch.save(state_dict, os.path.join(output_dir, WEIGHTS_NAME))
        else:
            # 如果模型是 PreTrainedModel 类型
            if self.save_changed:
                # 如果只保存变化的参数
                print("Saving PrefixEncoder")
                # 获取模型的 state_dict
                state_dict = self.model.state_dict()
                # 过滤出需要保存的参数（只保存 requires_grad=True 的参数）
                filtered_state_dict = {}
                for k, v in self.model.named_parameters():
                    if v.requires_grad:
                        filtered_state_dict[k] = state_dict[k]
                # 保存过滤后的 state_dict
                self.model.save_pretrained(output_dir, state_dict=filtered_state_dict)
            else:
                # 如果保存整个模型
                print("Saving the whole model")
                # 保存模型
                self.model.save_pretrained(output_dir, state_dict=state_dict)
        
        # 如果有分词器，也保存分词器
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)

        # 良好的实践：将训练参数与训练好的模型一起保存
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))
