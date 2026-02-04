# ==============================================================================
# Attribution
# ------------------------------------------------------------------------------
# Released by Spirit AI Team.
# ==============================================================================

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FeatureType(str, Enum):
    STATE = "STATE"
    VISUAL = "VISUAL"
    ENV = "ENV"
    ACTION = "ACTION"


class NormalizationMode(str, Enum):
    MIN_MAX = "MIN_MAX"
    IDENTITY = "IDENTITY"


@dataclass
class PolicyFeature:
    type: FeatureType
    shape: Tuple


'''
    create_stats_buffers 函数的主要功能是 为需要归一化的特征创建并初始化统计缓冲区
    （Statistics Buffers） 。这些缓冲区通常用于存储特征的最小值（min）和最大值（max），
    以便在模型推理或训练时对输入数据进行归一化处理（特别是 Min-Max 归一化）。
'''
def create_stats_buffers(
    features: dict[str, PolicyFeature],
    norm_map: dict[str, NormalizationMode], # 归一化策略映射（特征类型 -> 归一化模式）
    stats: dict[str, dict[str, Tensor]] | None = None,
) -> dict[str, dict[str, nn.ParameterDict]]:
    stats_buffers = {}
    for key, ft in features.items():
        norm_mode = norm_map.get(ft.type, NormalizationMode.IDENTITY)
        if norm_mode is NormalizationMode.IDENTITY:
            continue
        assert isinstance(norm_mode, NormalizationMode)
        # 目前代码仅支持 MIN_MAX ，遇到其他模式会报错。
        if norm_mode is not NormalizationMode.MIN_MAX:
            raise ValueError(f"Unsupported normalization mode: {norm_mode}")
        '''
            目的 ：图像归一化通常是基于通道（Channel）进行的。将形状设为 (C, 1, 1) 
            可以利用 PyTorch 的广播机制（Broadcasting），让同一个通道的 min/max 
            值自动应用到该通道的所有像素（H, W）上，节省内存并简化计算。
        '''
        shape = tuple(ft.shape)
        if ft.type is FeatureType.VISUAL:
            assert len(shape) == 3, f"number of dimensions of {key} != 3 ({shape=}"
            c, h, w = shape
            assert c < h and c < w, f"{key} is not channel first ({shape=})"
            shape = (c, 1, 1)
        min_v = torch.ones(shape, dtype=torch.float32) * torch.inf
        max_v = torch.ones(shape, dtype=torch.float32) * torch.inf
        buffer = nn.ParameterDict(
            {"min": nn.Parameter(min_v, requires_grad=False), "max": nn.Parameter(max_v, requires_grad=False)}
        )
        if stats is not None:
            if key not in stats:
                raise ValueError(f"Missing stats for feature `{key}` (expected `min`/`max`).")
            if "min" not in stats[key] or "max" not in stats[key]:
                raise ValueError(f"Stats for `{key}` must contain `min` and `max` for MIN_MAX normalization.")
            min_src, max_src = stats[key]["min"], stats[key]["max"]
            if isinstance(min_src, np.ndarray) and isinstance(max_src, np.ndarray):
                buffer["min"].data = torch.from_numpy(min_src).to(dtype=torch.float32)
                buffer["max"].data = torch.from_numpy(max_src).to(dtype=torch.float32)
            elif isinstance(min_src, torch.Tensor) and isinstance(max_src, torch.Tensor):
                buffer["min"].data = min_src.clone().to(dtype=torch.float32)
                buffer["max"].data = max_src.clone().to(dtype=torch.float32)
            else:
                raise ValueError(f"Unexpected stats type for `{key}`: min={type(min_src)}, max={type(max_src)}")
        stats_buffers[key] = buffer
    return stats_buffers


def no_stats_error_str(name: str) -> str:
    return f"`{name}` is infinity. You should either initialize with `stats` as an argument, or use a pretrained model."


def build_norm_state(
    features: dict[str, PolicyFeature],
    norm_map: dict[str, NormalizationMode],
    stats: dict[str, dict[str, Tensor]] | None = None,
) -> tuple[dict[FeatureType, NormalizationMode], dict[str, nn.ParameterDict]]:
    norm_mode_map: dict[FeatureType, NormalizationMode] = {}
    # 解析归一化配置
    for k, v in (norm_map or {}).items():
        ft = k if isinstance(k, FeatureType) else FeatureType(k)
        mode = v if isinstance(v, NormalizationMode) else NormalizationMode(v)
        if mode not in (NormalizationMode.IDENTITY, NormalizationMode.MIN_MAX):
            raise ValueError(f"Unsupported normalization mode: {mode}")
        norm_mode_map[ft] = mode
    '''
        - 创建统计缓冲区
        - stats_buffers : 一个字典，键是特征名，值是包含 min 和 max 参数（不可训练）的 
          ParameterDict ，用于在该特征进行 Min-Max 归一化时使用。
    '''
    stats_buffers = create_stats_buffers(features, norm_mode_map, stats)
    return norm_mode_map, stats_buffers


def pad_vector(vector: torch.Tensor, new_dim: int) -> torch.Tensor:
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    current_dim = shape[-1]
    shape[-1] = new_dim
    new_vector = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    new_vector[..., :current_dim] = vector
    return new_vector


def pad_and_cat(tensor_list: List[torch.Tensor]) -> torch.Tensor:
    max_length = max(tensor.shape[2] for tensor in tensor_list)
    padded_tensors = []
    for tensor in tensor_list:
        pad_length = max_length - tensor.shape[2]
        padded_tensor = F.pad(tensor, (0, pad_length), "constant", 1)
        padded_tensors.append(padded_tensor)
    stacked_tensor = torch.cat(padded_tensors, dim=1)
    return stacked_tensor

'''
    从 Beta 分布中批量采样
    Beta 分布生成的数值在 [0, 1] 区间内。在深度学习中，这种采样常用于 Mixup 数据增强 
    （生成混合比例 λ ）或某些概率模型中。
'''
def sample_beta(alpha: float, beta: float, bsize: int, device) -> torch.Tensor:
    m = torch.distributions.beta.Beta(torch.tensor([alpha]), torch.tensor([beta]))
    return m.sample((bsize,)).to(device).reshape((bsize,))


def sample_noise(shape, device) -> torch.Tensor:
    return torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)


def sample_time(bsize: int, device) -> torch.Tensor:
    time_beta = sample_beta(1.5, 1.0, bsize, device)
    time = time_beta * 0.999 + 0.001
    return time.to(dtype=torch.float32, device=device)


def preprocess_qwen_visual(
    sources,
    tokenizer,
    grid_thw_image: Optional[List] = None,
) -> Dict:
    '''
        grid_thw_image:一个整数列表，存储了每张图片对应的 Token 数量
        （通常对应图片的 patch 数量或 grid 大小）。该列表是扁平化的，
        按顺序对应所有对话中出现的所有图片。
    '''
    grid_thw_image = grid_thw_image or []
    roles = {"human": "user", "gpt": "assistant"}
    system_message = "You are a helpful assistant."
    visual_replicate_index_image = 0
    input_ids = []
    for source in sources:
        # 尝试检查对话的第一句话，如果不是 "human" (user) 发起的，则跳过该句
        try:
            if roles[source[0]["from"]] != roles["human"]:
                source = source[1:]
        except Exception:
            pass
        input_id = []
        input_id += tokenizer.apply_chat_template([{"role": "system", "content": system_message}])
        for conv in source:
            try:
                role = conv["role"]
                content = conv["content"]
            except Exception:
                role = conv["from"]
                content = conv["value"]
            role = roles.get(role, role)
            if role == "user":
                if "<image>" in content:
                    parts = content.split("<image>")
                    new_parts = []
                    for i in range(len(parts) - 1):
                        new_parts.append(parts[i])
                        '''
                            <|image_pad|> : 这是一个特殊的占位符 Token。
                            在模型内部计算时，这些 Token 的 Embedding 会
                            被替换为真实的图像特征向量（Visual Embeddings）。
                        '''
                        if visual_replicate_index_image < len(grid_thw_image):
                            replacement = (
                                "<|vision_start|>"
                                + "<|image_pad|>" * grid_thw_image[visual_replicate_index_image]
                                + "<|vision_end|>"
                            )
                            new_parts.append(replacement)
                            visual_replicate_index_image += 1
                    new_parts.append(parts[-1])
                    content = "".join(new_parts)
            conv = [{"role": role, "content": content}]
            encode_id = tokenizer.apply_chat_template(conv)
            input_id += encode_id
        input_ids.append(input_id)
    input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_ids = input_ids[:, : tokenizer.model_max_length]
    return dict(input_ids=input_ids)

'''
    该函数是实现 Multimodal Rotary Positional Embedding (M-RoPE) 的核心组件。
    它打破了传统 LLM 将所有 Token 视为一维序列的限制，赋予了视觉 Token 真实的二维
    （图像）或三维（视频）空间结构信息，从而让模型能更好地理解视觉内容的几何和时间关系。
'''
def get_rope_index_3(
    spatial_merge_size: Optional[int] = 2,
    input_ids: Optional[torch.LongTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
        video_grid_thw[:, 0] = 1
    image_token_id = 151655
    video_token_id = 151656
    vision_start_token_id = 151652
    mrope_position_deltas = []
    if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
        # total_input_ids (Batch Level) 
        # 形状:(Batch_Size, Sequence_Length)
        total_input_ids = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(total_input_ids)
        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        image_index, video_index = 0, 0
        attention_mask = attention_mask.to(total_input_ids.device)
        for i, input_ids in enumerate(total_input_ids):
            # 去除 Padding 后的有效 Token 序列
            input_ids = input_ids[attention_mask[i] == 1]
            vision_start_indices = torch.argwhere(input_ids == vision_start_token_id).squeeze(1)
            # vision_tokens 是一个包含所有视觉片段类型的向量。
            vision_tokens = input_ids[vision_start_indices + 1]
            ''' 
                <|vision_start|> + <|pad_token|> * N + <|vision_end|>
                - 如果是 图片 ，中间全是 <|image_pad|> (ID: 151655)。
                - 如果是 视频 ，中间全是 <|video_pad|> (ID: 151656)。
            '''
            image_nums = (vision_tokens == image_token_id).sum()
            video_nums = (vision_tokens == video_token_id).sum()
            '''
                将tensor转换成list以在CPU完成指定token的定位，
                避免在 GPU Tensor 上频繁做这种基于值的细粒度控制流查找，避免大量的 CPU-GPU 同步开销
            '''
            input_tokens = input_ids.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images, remain_videos = image_nums, video_nums
            for _ in range(image_nums + video_nums):
                if image_token_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(image_token_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if video_token_id in input_tokens and remain_videos > 0:
                    ed_video = input_tokens.index(video_token_id, st)
                else:
                    ed_video = len(input_tokens) + 1
                if ed_image < ed_video:
                    t, h, w = (
                        image_grid_thw[image_index][0],
                        image_grid_thw[image_index][1],
                        image_grid_thw[image_index][2],
                    )
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t, h, w = (
                        video_grid_thw[video_index][0],
                        video_grid_thw[video_index][1],
                        video_grid_thw[video_index][2],
                    )
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video
                llm_grid_t, llm_grid_h, llm_grid_w = (
                    t.item(),
                    h.item() // spatial_merge_size,
                    w.item() // spatial_merge_size,
                )
                text_len = ed - st
                # 取上一个片段（无论是文本还是图像）中最大的位置索引值，然后 +1
                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                '''
                    - View : 变为 (1, text_len) 的二维张量。
                    - Expand : 在第 0 维复制 3 次，变为 (3, text_len) 。
                    - 物理意义 : 对于纯文本，它在 Time, Height, Width 三个维度的位置
                      是退化的，即 T = H = W 。所以这三个维度的索引值必须完全相同。

                    加上全局偏移 : + st_idx
                    - 将相对位置（从 0 开始）平移到全局位置（从 st_idx 开始）。
                '''
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
                '''
                    假设我们有一个视觉块，其尺寸为：
                    - T (时间/帧数) : llm_grid_t (例如 2)
                    - H (高度) : llm_grid_h (例如 2)
                    - W (宽度) : llm_grid_w (例如 2)
                    - 总 Token 数 : 2 × 2 × 2 = 8
                '''
                '''
                    1. 生成 T (时间) 索引 ( t_index )
                    - 目标 : 让每个时间步内的所有空间像素 (H*W) 共享同一个时间坐标。
                    - 过程 :
                        1. arange : 生成 [0, 1] 。
                        2. view(-1, 1) : 变为列向量 [[0], [1]] 。
                        3. expand : 沿水平方向复制H × W (4) 次 -> [[0,0,0,0], [1,1,1,1]] 。
                        4. flatten : 展平 -> [0, 0, 0, 0, 1, 1, 1, 1] 。
                    含义 : 前 4 个 Token 属于第 0 帧，后 4 个 Token 属于第 1 帧。
                '''
                t_index = torch.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
                '''
                    2. 生成 H (高度) 索引 ( h_index )
                    - 目标 : 在每一帧内，同一行的像素共享相同的高度坐标，并随时间重复。
                    - 过程 :
                    1. arange : 生成 [0, 1] 。
                    2. view : 变为 (1, H, 1) -> [[[0], [1]]] 。
                    3. expand :
                    - T 维复制 -> 每一帧都有同样的高度结构。
                    - W 维复制 -> 同一行有 W 个像素。
                    4. flatten : 展平 -> [0, 0, 1, 1, 0, 0, 1, 1] (随 W 重复，随 T 重复)。
                '''
                h_index = torch.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                '''
                    3. 生成 W (宽度) 索引 ( w_index )
                    - 目标 : 最快速变化的维度，对应每一行的像素列坐标。
                    - 过程 :
                    1. arange : 生成 [0, 1] 。
                    2. view : 变为 (1, 1, W) -> [[[0, 1]]] 。
                    3. expand : 填满 T 和 H 维度。
                    4. flatten : 展平 -> [0, 1, 0, 1, 0, 1, 0, 1] 。
                '''
                w_index = torch.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
                llm_pos_ids_list.append(torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
                '''
                    - 更新后的 st 将指向这段视觉内容 之后 的第一个 Token
                     （通常是后续的文本或者下一个视觉块的开始）
                    - 这行代码相当于说： “我已经处理完从 ed 开始的这张图片/这段视频了，
                      它占用了 T*H*W 个 Token，现在把指针移到这张图后面，准备处理接下
                      来的内容。”
                '''
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w
            # 处理剩余的尾部文本
            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)
            # 结果 : 得到一个完整的 (3, Total_Seq_Len) 矩阵，包含了该样本所有 Token 的 3D 位置信息。
            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            # 只填充 attention_mask 为 1 的有效区域，跳过 Padding 部分
            position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
            '''
                - delta = llm_positions.max() + 1 - len(total_input_ids[i])
                - 含义 : 这是 RoPE 位置索引的 最大值 与 实际 Token 数量 之间的差值。
                为什么需要这个？
                - 在标准 LLM 中，位置索引最大值通常等于 SeqLen - 1 ，差值为 0。
                - 但在多模态 RoPE 中，为了给 2D/3D 视觉特征分配位置，我们使用了“虚拟”的坐标空间。例如一张 2 × 2 的图，虽然只占 4 个 Token，
                  但为了保持空间连续性，我们可能赋予它跨度更大的位置 ID（通过 st_idx 累加）。或者在某些实现中，为了给未来扩展留空间，ID 可能会跳跃。
                - 这个 delta 告诉模型： “我的位置 ID 跑得比实际 Token 数量快了多少” ，这对于处理位置编码的外推（Extrapolation）或长度归一化非常重要。
            '''
            mrope_position_deltas.append(llm_positions.max() + 1 - len(total_input_ids[i]))
        mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
        return position_ids, mrope_position_deltas
    else:
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
            mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
        else:
            position_ids = (
                torch.arange(input_ids.shape[1], device=input_ids.device)
                .view(1, 1, -1)
                .expand(3, input_ids.shape[0], -1)
            )
            mrope_position_deltas = torch.zeros(
                [input_ids.shape[0], 1],
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
        return position_ids, mrope_position_deltas
