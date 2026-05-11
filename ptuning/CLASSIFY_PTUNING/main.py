#!/usr/bin/env python
# coding=utf-8
# Copyright 2021 The HuggingFace Team. All rights reserved.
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
序列到序列模型微调脚本

该脚本用于对 HuggingFace 库中的序列到序列模型进行微调，特别是针对 ChatGLM 模型的 P-tuning 微调。
主要功能包括：
1. 加载数据集和预训练模型
2. 对模型进行 P-tuning v2 微调
3. 评估模型性能
4. 生成预测结果

该脚本还包含了一些补丁代码，用于解决不同版本 transformers 库之间的兼容性问题。
"""
# 您也可以根据自己的序列到序列任务改编此脚本。相关提示已作为注释留下。

# 导入必要的库
import logging  # 日志处理
import os  # 操作系统相关功能
import sys  # 系统相关功能
import json  # JSON 数据处理

import numpy as np  # 数值计算库
from datasets import load_dataset  # 加载数据集
import jieba  # 中文分词库
from rouge_chinese import Rouge  # 中文 Rouge 评估指标
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction  # BLEU 评估指标
import torch  # PyTorch 深度学习库

import transformers  # HuggingFace Transformers 库
from transformers import (
    AutoConfig,  # 自动加载模型配置
    AutoModel,  # 自动加载模型
    AutoTokenizer,  # 自动加载分词器
    DataCollatorForSeq2Seq,  # 序列到序列数据整理器
    HfArgumentParser,  # 参数解析器
    Seq2SeqTrainingArguments,  # 序列到序列训练参数
    set_seed,  # 设置随机种子
)
from trainer_seq2seq import Seq2SeqTrainer  # 自定义的序列到序列训练器

from arguments import ModelArguments, DataTrainingArguments  # 自定义参数类
import torch  # 再次导入 PyTorch（可能是为了确保导入）
import transformers  # 再次导入 transformers（可能是为了确保导入）
from transformers.generation import GenerationMixin  # 生成相关的混入类
from typing import Optional, Tuple, Union, Any  # 类型提示

# 尝试导入新的 Cache 基类，如果版本不支持则设为 None
try:
    from transformers.cache_utils import Cache
except ImportError:
    Cache = None

# --- 核心补丁代码开始 ---

# 1. 记录原始的方法
orig_extract_past_from_model_output = GenerationMixin._extract_past_from_model_output

def patched_extract_past_from_model_output(self, outputs: Any, standardize_cache_format: bool = False, **kwargs):
    """
    补丁函数：
    1. 兼容新版 transformers 删除了 standardize_cache_format 参数的问题
    2. 强制将新版的 Cache 对象转换回 ChatGLM 认识的 legacy tuple 格式
    """
    # 移除可能导致 TypeError 的参数
    kwargs.pop("standardize_cache_format", None)
    
    # 获取原始输出中的 past_key_values
    past_key_values = getattr(outputs, "past_key_values", None)
    
    # 如果是新版的 Cache 对象 (DynamicCache)，强制转回老的 tuple 格式
    if Cache is not None and isinstance(past_key_values, Cache):
        past_key_values = past_key_values.to_legacy_cache()
    
    return past_key_values

# 2. 替换 transformers 库中的全局方法
GenerationMixin._extract_past_from_model_output = patched_extract_past_from_model_output

# 3. 针对 ChatGLM 模型的额外补丁：确保它不会在生成时因为版本检测而走错逻辑
def patched_prepare_inputs_for_generation(
    self, input_ids, past_key_values=None, attention_mask=None, expose_past=True, **kwargs
):
    # 确保在 P-tuning 场景下，past_key_values 能够被正确处理
    if past_key_values is not None:
        if Cache is not None and isinstance(past_key_values, Cache):
            past_key_values = past_key_values.to_legacy_cache()
    
    return {
        "input_ids": input_ids,
        "past_key_values": past_key_values,
        "attention_mask": attention_mask,
    }

# 注意：下面的替换需要等 model 加载后执行，或者直接在 main() 里加载模型后操作
# --- 核心补丁代码结束 ---


# 初始化日志记录器
logger = logging.getLogger(__name__)

def main():
    """
    主函数，执行模型微调、评估和预测
    """
    # 解析命令行参数
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, Seq2SeqTrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # 如果只传递一个参数且是 json 文件路径，则从文件中解析参数
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        # 否则从命令行解析参数
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # 设置日志
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",  # 日志格式
        datefmt="%m/%d/%Y %H:%M:%S",  # 日期格式
        handlers=[logging.StreamHandler(sys.stdout)],  # 输出到标准输出
    )

    if training_args.should_log:
        # 默认的 training_args.log_level 是被动的，所以我们在这里将日志级别设置为 info
        transformers.utils.logging.set_verbosity_info()

    # 获取日志级别
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    # datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    # 记录进程信息
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )
    logger.info(f"Training/evaluation parameters {training_args}")

    # 在初始化模型前设置随机种子，确保结果可复现
    set_seed(training_args.seed)

    # 加载数据集
    data_files = {}  # 存储数据文件路径
    if data_args.train_file is not None:
        data_files["train"] = data_args.train_file
        extension = data_args.train_file.split(".")[-1]  # 获取文件扩展名
    if data_args.validation_file is not None:
        data_files["validation"] = data_args.validation_file
        extension = data_args.validation_file.split(".")[-1]
    if data_args.test_file is not None:
        data_files["test"] = data_args.test_file
        extension = data_args.test_file.split(".")[-1]

    # 加载数据集
    raw_datasets = load_dataset(
        extension,  # 文件扩展名
        data_files=data_files,  # 数据文件路径
        cache_dir=model_args.cache_dir,  # 缓存目录
        token=True if model_args.use_auth_token else None,  # 是否使用认证令牌
    )

    # 加载预训练模型和分词器
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    config.pre_seq_len = model_args.pre_seq_len  # 设置前缀序列长度
    config.prefix_projection = model_args.prefix_projection  # 设置是否使用前缀投影

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)

    # --- Monkey Patch Start ---
    # 修复 TypeError: ChatGLMTokenizer._pad() got an unexpected keyword argument 'padding_side'
    # 这是因为较新的 'datasets' 或 'transformers' 库会将 'padding_side' 传递给 _pad，
    # 但自定义的 ChatGLMTokenizer 代码（从远程代码加载）不接受它。
    if hasattr(tokenizer, "_pad"):
        # 我们修补类方法以确保所有实例都被修复
        cls = tokenizer.__class__
        # 避免重复修补
        if not getattr(cls, "_is_patched_for_padding_side", False):
            original_pad = cls._pad
            
            def _pad_patched(self, *args, **kwargs):
                # 移除 padding_side 参数
                kwargs.pop("padding_side", None)
                return original_pad(self, *args, **kwargs)
            
            cls._pad = _pad_patched
            cls._is_patched_for_padding_side = True
    # --- Monkey Patch End ---

    # 加载模型
    if model_args.ptuning_checkpoint is not None:
        # 评估模式：加载前缀编码器的额外状态字典
        model = AutoModel.from_pretrained(model_args.model_name_or_path, config=config, trust_remote_code=True)
        prefix_state_dict = torch.load(os.path.join(model_args.ptuning_checkpoint, "pytorch_model.bin"))
        new_prefix_state_dict = {}
        for k, v in prefix_state_dict.items():
            if k.startswith("transformer.prefix_encoder."):
                new_prefix_state_dict[k[len("transformer.prefix_encoder."):]] = v
        model.transformer.prefix_encoder.load_state_dict(new_prefix_state_dict)
    else:
        # 正常加载模型
        model = AutoModel.from_pretrained(model_args.model_name_or_path, config=config, trust_remote_code=True)

    # 模型量化
    if model_args.quantization_bit is not None:
        print(f"Quantized to {model_args.quantization_bit} bit")
        model = model.quantize(model_args.quantization_bit)
    
    # P-tuning v2 配置
    if model_args.pre_seq_len is not None:
        # P-tuning v2：使用半精度浮点数，只训练前缀编码器
        model = model.half()
        model.transformer.prefix_encoder.float()  # 前缀编码器使用单精度浮点数
    else:
        # 全量微调：使用单精度浮点数
        model = model.float()

    # 获取源文本前缀
    prefix = data_args.source_prefix if data_args.source_prefix is not None else ""

    # 预处理数据集
    # 我们需要对输入和目标进行分词
    if training_args.do_train:
        column_names = raw_datasets["train"].column_names
    elif training_args.do_eval:
        column_names = raw_datasets["validation"].column_names
    elif training_args.do_predict:
        column_names = raw_datasets["test"].column_names
    else:
        logger.info("There is nothing to do. Please pass `do_train`, `do_eval` and/or `do_predict`.")
        return

    # 获取输入/目标的列名
    prompt_column = data_args.prompt_column  # 提示列名
    response_column = data_args.response_column  # 响应列名
    history_column = data_args.history_column  # 历史记录列名
    
    # 临时设置训练的最大目标长度
    max_target_length = data_args.max_target_length

    def preprocess_function_eval(examples):
        """
        评估数据集预处理函数
        
        参数:
            examples: 数据集示例
            
        返回:
            预处理后的模型输入
        """
        inputs, targets = [], []
        for i in range(len(examples[prompt_column])):
            if examples[prompt_column][i] and examples[response_column][i]:
                query = examples[prompt_column][i]
                history = examples[history_column][i] if history_column is not None else None
                prompt = tokenizer.build_prompt(query, history)  # 构建提示
                inputs.append(prompt)
                targets.append(examples[response_column][i])

        inputs = [prefix + inp for inp in inputs]  # 添加前缀
        model_inputs = tokenizer(inputs, max_length=data_args.max_source_length, truncation=True, padding=True)  # 分词
        labels = tokenizer(text_target=targets, max_length=max_target_length, truncation=True)  # 对目标进行分词

        if data_args.ignore_pad_token_for_loss:
            # 将填充标记替换为 -100，这样在计算损失时会被忽略
            labels["input_ids"] = [
                [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
            ]
        model_inputs["labels"] = labels["input_ids"]  # 将标签添加到模型输入中

        return model_inputs

    def preprocess_function_train(examples):
        """
        训练数据集预处理函数
        
        参数:
            examples: 数据集示例
            
        返回:
            预处理后的模型输入
        """
        max_seq_length = data_args.max_source_length + data_args.max_target_length + 1  # 计算最大序列长度

        model_inputs = {
            "input_ids": [],  # 输入 ID
            "labels": [],  # 标签
        }
        for i in range(len(examples[prompt_column])):
            if examples[prompt_column][i] and examples[response_column][i]:
                query, answer = examples[prompt_column][i], examples[response_column][i]

                history = examples[history_column][i] if history_column is not None else None
                prompt = tokenizer.build_prompt(query, history)  # 构建提示

                prompt = prefix + prompt  # 添加前缀
                # 对提示进行分词
                a_ids = tokenizer.encode(text=prompt, add_special_tokens=True, truncation=True,
                                         max_length=data_args.max_source_length)
                # 对回答进行分词
                b_ids = tokenizer.encode(text=answer, add_special_tokens=False, truncation=True,
                                         max_length=data_args.max_target_length)

                context_length = len(a_ids)  # 上下文长度
                input_ids = a_ids + b_ids + [tokenizer.eos_token_id]  # 输入 ID：提示 + 回答 + 结束标记
                labels = [tokenizer.pad_token_id] * context_length + b_ids + [tokenizer.eos_token_id]  # 标签：填充 + 回答 + 结束标记
                
                pad_len = max_seq_length - len(input_ids)  # 计算需要填充的长度
                input_ids = input_ids + [tokenizer.pad_token_id] * pad_len  # 填充输入 ID
                labels = labels + [tokenizer.pad_token_id] * pad_len  # 填充标签
                if data_args.ignore_pad_token_for_loss:
                    # 将填充标记替换为 -100，这样在计算损失时会被忽略
                    labels = [(l if l != tokenizer.pad_token_id else -100) for l in labels]

                model_inputs["input_ids"].append(input_ids)
                model_inputs["labels"].append(labels)

        return model_inputs
    
    def print_dataset_example(example):
        """
        打印数据集示例
        
        参数:
            example: 数据集示例
        """
        print("input_ids", example["input_ids"])
        print("inputs", tokenizer.decode(example["input_ids"]))
        print("label_ids", example["labels"])
        print("labels", tokenizer.decode(example["labels"]))

    # 处理训练数据集
    if training_args.do_train:
        if "train" not in raw_datasets:
            raise ValueError("--do_train requires a train dataset")
        train_dataset = raw_datasets["train"]
        if data_args.max_train_samples is not None:
            # 限制训练样本数量
            max_train_samples = min(len(train_dataset), data_args.max_train_samples)
            train_dataset = train_dataset.select(range(max_train_samples))
        # 预处理训练数据集
        with training_args.main_process_first(desc="train dataset map pre-processing"):
            train_dataset = train_dataset.map(
                preprocess_function_train,  # 预处理函数
                batched=True,  # 批量处理
                num_proc=data_args.preprocessing_num_workers,  # 并行处理数量
                remove_columns=column_names,  # 移除原始列
                load_from_cache_file=not data_args.overwrite_cache,  # 是否从缓存加载
                desc="Running tokenizer on train dataset",  # 描述
            )
        # 打印训练数据集示例
        print_dataset_example(train_dataset[0])

    # 处理验证数据集
    if training_args.do_eval:
        max_target_length = data_args.val_max_target_length  # 设置验证的最大目标长度
        if "validation" not in raw_datasets:
            raise ValueError("--do_eval requires a validation dataset")
        eval_dataset = raw_datasets["validation"]
        if data_args.max_eval_samples is not None:
            # 限制验证样本数量
            max_eval_samples = min(len(eval_dataset), data_args.max_eval_samples)
            eval_dataset = eval_dataset.select(range(max_eval_samples))
        # 预处理验证数据集
        with training_args.main_process_first(desc="validation dataset map pre-processing"):
            eval_dataset = eval_dataset.map(
                preprocess_function_eval,  # 预处理函数
                batched=True,  # 批量处理
                num_proc=data_args.preprocessing_num_workers,  # 并行处理数量
                remove_columns=column_names,  # 移除原始列
                load_from_cache_file=not data_args.overwrite_cache,  # 是否从缓存加载
                desc="Running tokenizer on validation dataset",  # 描述
            )
        # 打印验证数据集示例
        print_dataset_example(eval_dataset[0])

    # 处理预测数据集
    if training_args.do_predict:
        max_target_length = data_args.val_max_target_length  # 设置预测的最大目标长度
        if "test" not in raw_datasets:
            raise ValueError("--do_predict requires a test dataset")
        predict_dataset = raw_datasets["test"]
        if data_args.max_predict_samples is not None:
            # 限制预测样本数量
            max_predict_samples = min(len(predict_dataset), data_args.max_predict_samples)
            predict_dataset = predict_dataset.select(range(max_predict_samples))
        # 预处理预测数据集
        with training_args.main_process_first(desc="prediction dataset map pre-processing"):
            predict_dataset = predict_dataset.map(
                preprocess_function_eval,  # 预处理函数
                batched=True,  # 批量处理
                num_proc=data_args.preprocessing_num_workers,  # 并行处理数量
                remove_columns=column_names,  # 移除原始列
                load_from_cache_file=not data_args.overwrite_cache,  # 是否从缓存加载
                desc="Running tokenizer on prediction dataset",  # 描述
            )
        # 打印预测数据集示例
        print_dataset_example(predict_dataset[0])

    # 数据整理器：用于将数据整理成模型需要的格式
    label_pad_token_id = -100 if data_args.ignore_pad_token_for_loss else tokenizer.pad_token_id
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,  # 分词器
        model=model,  # 模型
        label_pad_token_id=label_pad_token_id,  # 标签填充标记 ID
        pad_to_multiple_of=None,  # 填充到指定倍数
        padding=False  # 不自动填充
    )

    # 评估指标计算函数
    def compute_metrics(eval_preds):
        """
        计算评估指标
        
        参数:
            eval_preds: 模型预测结果
            
        返回:
            评估指标字典
        """
        preds, labels = eval_preds  # 分离预测结果和标签
        if isinstance(preds, tuple):
            preds = preds[0]  # 处理可能的元组格式
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)  # 解码预测结果
        if data_args.ignore_pad_token_for_loss:
            # 将标签中的 -100 替换为 pad_token_id，因为我们无法解码 -100
            labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)  # 解码标签

        score_dict = {
            "rouge-1": [],  # Rouge-1 指标
            "rouge-2": [],  # Rouge-2 指标
            "rouge-l": [],  # Rouge-L 指标
            "bleu-4": []  # BLEU-4 指标
        }
        for pred, label in zip(decoded_preds, decoded_labels):
            hypothesis = list(jieba.cut(pred))  # 对预测结果进行分词
            reference = list(jieba.cut(label))  # 对标签进行分词
            rouge = Rouge()  # 初始化 Rouge 评估器
            scores = rouge.get_scores(' '.join(hypothesis) , ' '.join(reference))  # 计算 Rouge 分数
            result = scores[0]
            
            for k, v in result.items():
                score_dict[k].append(round(v["f"] * 100, 4))  # 记录 F1 分数
            # 计算 BLEU-4 分数
            bleu_score = sentence_bleu([list(label)], list(pred), smoothing_function=SmoothingFunction().method3)
            score_dict["bleu-4"].append(round(bleu_score * 100, 4))

        # 计算平均分数
        for k, v in score_dict.items():
            score_dict[k] = float(np.mean(v))
        return score_dict

    # 覆盖 Seq2SeqTrainer 的解码参数
    training_args.generation_max_length = (
        training_args.generation_max_length
        if training_args.generation_max_length is not None
        else data_args.val_max_target_length
    )
    training_args.generation_num_beams = (
        data_args.num_beams if data_args.num_beams is not None else training_args.generation_num_beams
    )
    
    # 初始化训练器
    trainer = Seq2SeqTrainer(
        model=model,  # 模型
        args=training_args,  # 训练参数
        train_dataset=train_dataset if training_args.do_train else None,  # 训练数据集
        eval_dataset=eval_dataset if training_args.do_eval else None,  # 验证数据集
        tokenizer=tokenizer,  # 分词器
        data_collator=data_collator,  # 数据整理器
        compute_metrics=compute_metrics if training_args.predict_with_generate else None,  # 评估指标计算函数
        save_changed=model_args.pre_seq_len is not None  # 如果使用 P-tuning，则只保存变化的参数
    )

    # 训练
    if training_args.do_train:
        checkpoint = None
        if training_args.resume_from_checkpoint is not None:
            checkpoint = training_args.resume_from_checkpoint  # 从检查点恢复训练
        # elif last_checkpoint is not None:
        #     checkpoint = last_checkpoint
        
        # 启用梯度检查点，减少内存使用
        model.gradient_checkpointing_enable()
        # 启用输入梯度要求
        model.enable_input_require_grads()
        # 开始训练
        train_result = trainer.train(resume_from_checkpoint=checkpoint)
        # trainer.save_model()  # 保存模型和分词器，便于上传

        # 记录训练指标
        metrics = train_result.metrics
        max_train_samples = (
            data_args.max_train_samples if data_args.max_train_samples is not None else len(train_dataset)
        )
        metrics["train_samples"] = min(max_train_samples, len(train_dataset))

        trainer.log_metrics("train", metrics)  # 记录训练指标
        trainer.save_metrics("train", metrics)  # 保存训练指标
        trainer.save_state()  # 保存训练状态

    # 评估
    results = {}
    max_seq_length = data_args.max_source_length + data_args.max_target_length + 1
    if training_args.do_eval:
        logger.info("*** Evaluate ***")
        # 评估模型
        metrics = trainer.evaluate(metric_key_prefix="eval", do_sample=True, top_p=0.7, max_length=max_seq_length, temperature=0.95)
        max_eval_samples = data_args.max_eval_samples if data_args.max_eval_samples is not None else len(eval_dataset)
        metrics["eval_samples"] = min(max_eval_samples, len(eval_dataset))

        trainer.log_metrics("eval", metrics)  # 记录评估指标
        trainer.save_metrics("eval", metrics)  # 保存评估指标

    # 预测
    if training_args.do_predict:
        logger.info("*** Predict ***")
        # 生成预测结果
        predict_results = trainer.predict(predict_dataset, metric_key_prefix="predict", max_length=max_seq_length, do_sample=True, top_p=0.7, temperature=0.95)
        metrics = predict_results.metrics
        max_predict_samples = (
            data_args.max_predict_samples if data_args.max_predict_samples is not None else len(predict_dataset)
        )
        metrics["predict_samples"] = min(max_predict_samples, len(predict_dataset))

        trainer.log_metrics("predict", metrics)  # 记录预测指标
        trainer.save_metrics("predict", metrics)  # 保存预测指标

        # 如果是主进程，保存预测结果
        if trainer.is_world_process_zero():
            if training_args.predict_with_generate:
                # 解码预测结果
                predictions = tokenizer.batch_decode(
                    predict_results.predictions, skip_special_tokens=True, clean_up_tokenization_spaces=True
                )
                predictions = [pred.strip() for pred in predictions]
                # 解码标签
                labels = tokenizer.batch_decode(
                    predict_results.label_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
                )
                labels = [label.strip() for label in labels]
                # 保存预测结果
                output_prediction_file = os.path.join(training_args.output_dir, "generated_predictions.txt")
                with open(output_prediction_file, "w", encoding="utf-8") as writer:
                    for p, l in zip(predictions, labels):
                        res = json.dumps({"labels": l, "predict": p}, ensure_ascii=False)
                        writer.write(f"{res}\n")
    return results


def _mp_fn(index):
    """
    用于 xla_spawn (TPUs) 的函数
    
    参数:
        index: 进程索引
    """
    main()


if __name__ == "__main__":
    main()
