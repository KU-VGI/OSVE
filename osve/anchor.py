# CLIP 표준 mean/std (이미 Tensor로 만들어 브로드캐스트)

from typing import Optional, Dict
import torch
import torch.nn.functional as F
# `clip` (pip install git+https://github.com/openai/CLIP.git) is imported lazily
# inside the CLIP-based pickers so the pixel/DINO strategies work without it.

def _clip_norm_stats(device):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)
    return mean, std

def _frames_to_clip_inputs(frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    """
    frames: (N, 3, H, W), 현재 [-1, 1] 범위라고 가정.
    CLIP 입력 규격(224,224) + 전용 정규화로 변환.
    """
    assert frames.ndim == 4 and frames.shape[1] == 3, "Expected (N,3,H,W)"
    # [-1,1] -> [0,1]
    imgs = (frames * 0.5 + 0.5).clamp(0, 1)
    # 224x224로 변환(양선형 보간)
    imgs = F.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
    # CLIP 전용 정규화
    mean, std = _clip_norm_stats(device)
    imgs = (imgs - mean) / std
    return imgs

@torch.no_grad()
def pick_best_frame_with_clip(
    frames: torch.Tensor,  # (N,3,H,W), [-1,1]
    prompt: str,
    device: torch.device,
    clip_model_name: str = "ViT-B/32"
) -> Dict[str, object]:
    """
    CLIP로 각 프레임-텍스트 유사도 계산 후 최고 프레임 선택.
    Returns: {"best_index": int, "best_score": float, "scores": Tensor(N)}
    """
    import clip
    model, _ = clip.load(clip_model_name, device=device, jit=False)
    model.eval()

    clip_imgs = _frames_to_clip_inputs(frames.to(device), device)  # (N,3,224,224)

    # 임베딩 계산 + L2 정규화
    img_feats = model.encode_image(clip_imgs)
    img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)

    text_tokens = clip.tokenize([prompt]).to(device)
    txt_feats = model.encode_text(text_tokens)
    txt_feats = txt_feats / txt_feats.norm(dim=-1, keepdim=True)  # (1,D)

    # 코사인 유사도 = 내적 (N, D) @ (D, 1) -> (N, 1)
    scores = (img_feats @ txt_feats.T).squeeze(1)  # (N,)
    best_score, best_idx = scores.max(dim=0)

    return {
        "best_index": int(best_idx.item()),
        "best_score": float(best_score.item()),
        "scores": scores  # 원하면 상위 k 도출 가능
    }

import torch
import torch.nn.functional as F
from typing import Dict, Optional
from transformers import AutoImageProcessor, AutoModel
import torchvision.transforms.functional as VF

@torch.no_grad()
def pick_representative_frame_with_dino_medoid(
    frames: torch.Tensor,                 # (N,3,H,W), value in [-1,1]
    device: torch.device,
    model_id: str = "facebook/dinov2-base",
    batch_size: int = 16,
) -> Dict[str, object]:
    """
    DINOv2 CLS 임베딩을 사용해 코사인 거리 합이 최소인 프레임(메도이드)을 선택.
    Returns:
        {
          "medoid_index": int,
          "sum_distances": torch.Tensor(N),  # 각 프레임의 총거리
          "embeddings": torch.Tensor(N,D)    # (옵션) 원하면 후처리용
        }
    """
    assert frames.ndim == 4 and frames.shape[1] == 3, "Expected (N,3,H,W)"
    N = frames.shape[0]
    if N == 0:
        raise ValueError("frames is empty")

    # 1) [-1,1] -> [0,1] 로 복원해 CPU로 이동(프로세서가 PIL/텐서 모두 처리 가능하지만 PIL이 호환성 안전)
    imgs_01 = (frames * 0.5 + 0.5).clamp(0, 1).cpu()

    # 텐서를 PIL 이미지 리스트로 변환 (속도가 중요하면 텐서 그대로 processor에 넣어도 동작)
    pil_list = [VF.to_pil_image(img) for img in imgs_01]

    # 2) DINOv2 로더 (HF Transformers)
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    # 3) 배치로 CLS 임베딩 추출
    feats = []
    for i in range(0, N, batch_size):
        batch_imgs = pil_list[i:i+batch_size]
        inputs = processor(images=batch_imgs, return_tensors="pt").to(device)
        outputs = model(**inputs)
        # HF DINOv2: outputs.last_hidden_state shape = (B, 1+num_patches, D)
        cls = outputs.last_hidden_state[:, 0, :]          # (B, D)
        cls = F.normalize(cls, p=2, dim=-1)               # L2 정규화
        feats.append(cls)
    feats = torch.cat(feats, dim=0)                       # (N, D)

    # 4) 코사인 거리 행렬 계산: dist = 1 - (feats @ feats^T)
    #    N이 작으니(O(N^2)) 그대로 계산해도 OK (기본 max_frames=40)
    sims = feats @ feats.T                                # (N, N)
    dists = 1.0 - sims
    sum_dists = dists.sum(dim=1)                          # (N,)

    medoid_idx = int(torch.argmin(sum_dists).item())

    return {
        "medoid_index": medoid_idx,
        "sum_distances": sum_dists,
        "embeddings": feats,
    }


import torch
import torch.nn.functional as F
from typing import Dict, Optional

def _prep_pixels(
    frames: torch.Tensor,           # (N,3,H,W), values in [-1,1]
    device: torch.device,
    downsample_to: Optional[int] = 224,  # 속도/메모리 절약용
    use_fp16_on_cuda: bool = True
) -> torch.Tensor:
    """
    [-1,1] -> [0,1] 복원, (옵션) 정사각형 리사이즈 후 (N, D)로 펴기.
    반환: float32/float16 텐서 (device 상)
    """
    assert frames.ndim == 4 and frames.shape[1] == 3, "Expected (N,3,H,W)"
    imgs = (frames * 0.5 + 0.5).clamp(0, 1)

    if downsample_to is not None:
        imgs = F.interpolate(imgs, size=(downsample_to, downsample_to),
                             mode="bilinear", align_corners=False)

    X = imgs.reshape(imgs.shape[0], -1).to(device)
    if X.is_cuda and use_fp16_on_cuda:
        X = X.half()  # 큰 H,W일 때 메모리 절약
    else:
        X = X.float()
    return X

@torch.no_grad()
def pick_representative_frame_pixel_centroid(
    frames: torch.Tensor,                 # (N,3,H,W) in [-1,1]
    device: torch.device,
    downsample_to: Optional[int] = 224
) -> Dict[str, object]:
    """
    픽셀 공간에서 각 프레임 벡터의 평균(centroid)에 가장 가까운 프레임 선택.
    거리: L2 (제곱거리/평균 차이)
    Returns:
        {
          "centroid_index": int,
          "distances": Tensor(N),     # 각 프레임과 centroid의 제곱거리
          "centroid": Tensor(D),      # (옵션) 픽셀 평균 벡터
        }
    """
    X = _prep_pixels(frames, device, downsample_to=downsample_to)  # (N, D)
    centroid = X.mean(dim=0, keepdim=True)                        # (1, D)
    # 제곱거리: ||x - c||^2
    dists = torch.sum((X - centroid)**2, dim=1)                   # (N,)
    idx = int(torch.argmin(dists).item())
    return {
        "centroid_index": idx,
        "distances": dists,
        "centroid": centroid.squeeze(0)
    }

@torch.no_grad()
def pick_representative_frame_pixel_medoid(
    frames: torch.Tensor,                 # (N,3,H,W) in [-1,1]
    device: torch.device,
    downsample_to: Optional[int] = 224
) -> Dict[str, object]:
    """
    픽셀 공간에서 모든 프레임 쌍 L2거리 합이 최소가 되는 프레임(메도이드) 선택.
    Returns:
        {
          "medoid_index": int,
          "sum_distances": Tensor(N),   # 각 프레임의 전체 거리 합
        }
    """
    X = _prep_pixels(frames, device, downsample_to=downsample_to)  # (N, D)
    # pairwise L2 거리행렬: (N,N). N이 작을 때(예: <=200) 안전
    # NOTE: torch.cdist has no half kernel on CUDA ("cdist_cuda not implemented
    # for 'Half'"), and _prep_pixels casts to half on GPU -- so upcast here.
    D = torch.cdist(X.float(), X.float(), p=2)                    # (N, N)
    sum_d = D.sum(dim=1)                                          # (N,)
    idx = int(torch.argmin(sum_d).item())
    return {
        "medoid_index": idx,
        "sum_distances": sum_d
    }

import torch
from typing import Dict, Optional

@torch.no_grad()
def pick_frame_clip_dino_additive(
    frames: torch.Tensor,                 # (N,3,H,W), [-1,1]
    prompt: str,
    device: torch.device,
    clip_model_name: str = "ViT-B/32",
    dino_model_id: str = "facebook/dinov2-base",
    w_clip: float = 0.5,
    w_dino: float = 0.5,
    top_k: Optional[int] = None
) -> Dict[str, object]:
    """
    CLIP(텍스트 일치) 점수 + DINO(대표성) 점수를 정규화 후 가중합.
    대표성은 sum_distances가 작을수록 좋으므로 부호를 뒤집어 사용(-sum_distances).
    Returns:
      {
        "index": int,                         # 최종 1위 인덱스
        "score": float,                       # 결합 점수
        "clip_scores": Tensor(N),
        "dino_centrality": Tensor(N),         # -sum_distances (클수록 대표적)
        "combined": Tensor(N),                # 결합 점수(정규화+가중합)
        "topk_indices": Optional[List[int]],  # top_k 지정 시
        "topk_scores": Optional[Tensor],      # top_k 지정 시
      }
    """
    assert frames.ndim == 4 and frames.shape[1] == 3, "Expected (N,3,H,W)"
    N = frames.shape[0]
    if N == 0:
        raise ValueError("frames is empty")

    # 1) 기존 함수 재사용
    clip_res = pick_best_frame_with_clip(frames, prompt, device, clip_model_name=clip_model_name)
    dino_res = pick_representative_frame_with_dino_medoid(frames, device, model_id=dino_model_id)

    clip_scores = clip_res["scores"].detach()              # (N,)
    dino_centrality = (-dino_res["sum_distances"]).detach()# (N,)  # 클수록 대표적

    # 2) min–max 정규화
    def minmax(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        mn, mx = x.min(), x.max()
        denom = (mx - mn).clamp_min(eps)
        return (x - mn) / denom

    clip_n = minmax(clip_scores)
    dino_n = minmax(dino_centrality)

    # 3) 가중합
    combined = w_clip * clip_n + w_dino * dino_n           # (N,)
    best_idx = int(torch.argmax(combined).item())

    out = {
        "index": best_idx,
        "score": float(combined[best_idx].item()),
        "clip_scores": clip_scores,
        "dino_centrality": dino_centrality,
        "combined": combined,
        "topk_indices": None,
        "topk_scores": None,
    }

    if top_k is not None and top_k > 1:
        top_k = min(top_k, N)
        vals, idxs = torch.topk(combined, k=top_k, largest=True, sorted=True)
        out["topk_indices"] = idxs.tolist()
        out["topk_scores"]  = vals

    return out