import os
from typing import Callable, Dict, Optional, Union

import torch

# 定义一个基础模型类，继承自PyTorch的nn.Module
class BaseModel(torch.nn.Module):
    """
    为分词器模型提供通用功能
    """

    def __init__(self):
        super().__init__()

    # 保存模型预训练权重的方法
    def save_pretrained_weight(
        self,
        save_directory: Union[str, os.PathLike],  # 保存目录，可以是字符串或os.PathLike对象
        save_function: Callable = None,  # 可选的保存函数，默认为None
        state_dict: Optional[Dict[str, torch.Tensor]] = None,  # 可选的状态字典，默认为None
    ):
        """将模型及其配置文件保存到目录。

        参数：
            save_directory: 要保存的目录，如果不存在则会被创建。
            save_function: 用于保存状态字典的函数，对于分布式训练（如TPU）可能需要替换`torch.save`。
            state_dict: 要保存的状态字典，如果为None，则保存模型的状态字典。
        """
        if os.path.isfile(save_directory):
            print(f"提供的路径 ({save_directory}) 应该是一个目录，而不是文件")
            return

        if save_function is None:
            save_function = torch.save

        os.makedirs(save_directory, exist_ok=True)

        model_to_save = self

        if state_dict is None:
            state_dict = model_to_save.state_dict()
        weights_name = "pytorch_model.bin"

        save_function(state_dict, os.path.join(save_directory, weights_name))

        print(f"模型权重已保存在 {os.path.join(save_directory, weights_name)}")

    # 加载预训练模型权重的方法
    def load_pretrained_weight(
        self,
        pretrained_model_path: Union[str, os.PathLike],  # 预训练模型路径，可以是包含模型权重的目录或文件
        strict_loading: bool = True,  # 是否严格加载，默认为True
        torch_dtype: Optional[torch.dtype] = None,  # 可选的PyTorch数据类型，默认为None
    ):
        r"""从预训练模型配置实例化一个预训练的PyTorch模型。

        默认情况下，模型会被设置为评估模式（使用`model.eval()`，Dropout模块会被停用）。要训练模型，应先将其设置回训练模式（使用`model.train()`）。

        参数：
            pretrained_model_path: 包含模型权重的目录或文件的路径。

        异常：
            ValueError: 如果pretrained_model_path不存在。
        """
        # 如果pretrained_model_path是一个文件，则将其设置为模型文件。
        if os.path.isfile(pretrained_model_path):
            model_file = pretrained_model_path
        # 如果pretrained_model_path是一个目录，则将其设置为该目录下"pytorch_model.bin"文件的路径。
        elif os.path.isdir(pretrained_model_path):
            pretrained_model_path = os.path.join(
                pretrained_model_path, "pytorch_model.bin"
            )
            if os.path.isfile(pretrained_model_path):
                model_file = pretrained_model_path
            else:
                raise ValueError(f"{pretrained_model_path} 不存在")
        else:
            raise ValueError(f"{pretrained_model_path} 不存在")

        # 从检查点加载模型状态。
        checkpoint = torch.load(model_file, map_location="cpu")
        # 将状态字典加载到self中。
        msg = self.load_state_dict(checkpoint, strict=strict_loading)
        # 打印加载权重的信息。
        print(f"从 {model_file} 加载权重，消息：{msg}")
        # 如果指定了torch_dtype并且是一个有效的torch.dtype，则将self转换为此数据类型。
        if torch_dtype is not None and not isinstance(torch_dtype, torch.dtype):
            raise ValueError(
                f"{torch_dtype} 需要是 `torch.dtype` 类型，例如 `torch.float16`，但是是 {type(torch_dtype)}。"
            )
        elif torch_dtype is not None:
            self.to(torch_dtype)

        # 默认情况下将模型设置为评估模式以停用Dropout模块。
        self.eval()

    # 获取模型参数数量的方法
    def num_parameters(
        self, only_trainable: bool = False, exclude_embeddings: bool = False
    ) -> int:
        """获取模块中的参数数量。

        参数：
            only_trainable: 是否仅包括可训练参数，默认为False。
            exclude_embeddings: 是否排除与嵌入相关的参数，默认为False。

        返回：
            一个整数，表示参数的数量。
        """

        if exclude_embeddings:
            embedding_param_names = [
                f"{name}.weight"
                for name, module_type in self.named_modules()
                if isinstance(module_type, torch.nn.Embedding)
            ]
            non_embedding_parameters = [
                parameter
                for name, parameter in self.named_parameters()
                if name not in embedding_param_names
            ]
            return sum(
                p.numel()
                for p in non_embedding_parameters
                if p.requires_grad or not only_trainable
            )
        else:
            return sum(
                p.numel()
                for p in self.parameters()
                if p.requires_grad or not only_trainable
            )