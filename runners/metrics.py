import torch
import torch.nn.functional as F


def _select_device(prediction, target, device):
    if device is not None:
        return torch.device(device)
    if torch.is_tensor(prediction):
        return prediction.device
    if torch.is_tensor(target):
        return target.device
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _as_prediction_batch(prediction, device):
    tensor = torch.as_tensor(prediction, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    if tensor.ndim == 3:
        return tensor.unsqueeze(0)
    if tensor.ndim == 4:
        return tensor
    raise ValueError(f"Expected prediction with HWC or NHWC shape, got {tuple(tensor.shape)}")


def _as_target_batch(target, batch_size, device):
    tensor = torch.as_tensor(target, dtype=torch.float32, device=device).clamp(0.0, 1.0)
    if tensor.ndim == 3:
        return tensor.unsqueeze(0).expand(batch_size, -1, -1, -1)
    if tensor.ndim == 4:
        if tensor.shape[0] == batch_size:
            return tensor
        if tensor.shape[0] == 1:
            return tensor.expand(batch_size, -1, -1, -1)
    raise ValueError(f"Expected target with HWC, 1HWC, or NHWC shape, got {tuple(tensor.shape)}")


def _compute_psnr_batch(prediction, target):
    mse = torch.mean((prediction - target) ** 2, dim=(1, 2)).clamp_min(1e-12)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return torch.mean(psnr, dim=1)


def _compute_sam_batch(prediction, target):
    numerator = torch.sum(prediction * target, dim=3)
    prediction_norm = torch.sqrt(torch.sum(prediction**2, dim=3))
    target_norm = torch.sqrt(torch.sum(target**2, dim=3))
    cosine = numerator / (prediction_norm * target_norm + 1e-8)
    angle = torch.arccos(cosine.clamp(-1.0, 1.0))
    return torch.mean(angle, dim=(1, 2))


def _compute_ssim_batch(prediction, target):
    win_size = 7
    height = prediction.shape[1]
    width = prediction.shape[2]
    if height < win_size or width < win_size:
        raise ValueError(f"SSIM requires at least {win_size}x{win_size}, got {height}x{width}")

    batch_size = prediction.shape[0]
    channels = prediction.shape[3]
    prediction_nchw = prediction.permute(0, 3, 1, 2).reshape(batch_size * channels, 1, height, width)
    target_nchw = target.permute(0, 3, 1, 2).reshape(batch_size * channels, 1, height, width)

    c1 = 0.01**2
    c2 = 0.03**2
    covariance_norm = float(win_size * win_size) / float(win_size * win_size - 1)
    chunk_size = 64
    ssim_values = []
    for start in range(0, prediction_nchw.shape[0], chunk_size):
        end = min(start + chunk_size, prediction_nchw.shape[0])
        prediction_chunk = prediction_nchw[start:end]
        target_chunk = target_nchw[start:end]
        mean_prediction = F.avg_pool2d(prediction_chunk, win_size, stride=1)
        mean_target = F.avg_pool2d(target_chunk, win_size, stride=1)
        mean_prediction_sq = mean_prediction * mean_prediction
        mean_target_sq = mean_target * mean_target
        mean_prediction_target = mean_prediction * mean_target
        variance_prediction = covariance_norm * (
            F.avg_pool2d(prediction_chunk * prediction_chunk, win_size, stride=1) - mean_prediction_sq
        )
        variance_target = covariance_norm * (
            F.avg_pool2d(target_chunk * target_chunk, win_size, stride=1) - mean_target_sq
        )
        covariance = covariance_norm * (
            F.avg_pool2d(prediction_chunk * target_chunk, win_size, stride=1) - mean_prediction_target
        )
        numerator = (2.0 * mean_prediction_target + c1) * (2.0 * covariance + c2)
        denominator = (mean_prediction_sq + mean_target_sq + c1) * (variance_prediction + variance_target + c2)
        ssim = numerator / denominator.clamp_min(1e-12)
        ssim_values.append(ssim.reshape(end - start, -1).mean(dim=1))
    return torch.cat(ssim_values, dim=0).reshape(batch_size, channels).mean(dim=1)


def compute_metrics_batch(prediction, target, device=None):
    selected_device = _select_device(prediction, target, device)
    prediction_batch = _as_prediction_batch(prediction, selected_device)
    target_batch = _as_target_batch(target, prediction_batch.shape[0], selected_device)
    psnr = _compute_psnr_batch(prediction_batch, target_batch)
    ssim = _compute_ssim_batch(prediction_batch, target_batch)
    sam = _compute_sam_batch(prediction_batch, target_batch)

    values = torch.stack((psnr, ssim, sam), dim=1).detach().cpu().tolist()
    results = []
    for row in values:
        results.append(
            {
                "psnr": float(row[0]),
                "ssim": float(row[1]),
                "sam": float(row[2]),
            }
        )
    return results
