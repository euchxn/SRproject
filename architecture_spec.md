# HAT-YODA Residual Diffusion SR — 구현 명세서

---

## 1. 전체 파이프라인 개요

```
[Training Phase]

  원본 LR ──→ HAT(x4, frozen) ──→ I_hat 저장 (1회성 전처리)
  
  DataLoader: HR, I_hat 동일 좌표 random crop (192x192)
  
  residual = HR_patch - I_hat_patch
  r_t = √(ᾱ_t) · residual + √(1-ᾱ_t) · ε
  UNet(r_t, t, I_hat_patch) → ε_θ
  Loss = ||ε - ε_θ||²

[Inference Phase]

  LR ──→ HAT(x4) ──→ I_hat
  r_T ~ N(0, I)  (192x192x3)
  for t = T → 1:
      ε_θ = UNet(r_t, t, I_hat)
      r_{t-1} = DDPM_step(r_t, ε_θ, t)
      M_t = confidence_map(r_{t-1}, t)
      r_{t-1} = (1 - M_t) · r_{t-1}        # YODA masking
  SR = I_hat + r_0
```

---

## 2. Stage 1: HAT (Pretrained, Frozen)

### 역할
- LR → HR 구조적 복원 (PSNR/SSIM 극대화)
- 학습하지 않음, inference only
- 출력을 디스크에 캐싱하여 Stage 2 학습 시 HAT를 메모리에 올리지 않음

### 사용 체크포인트
```
모델:       HAT-S (Small) — VRAM 절약
파라미터:   약 9.6M
스케일:     x4
체크포인트: HAT-S_SRx4.pth (공식 GitHub에서 다운로드)
GitHub:     https://github.com/XPixelGroup/HAT
```

### HAT-S 구조 요약
```
입력:  LR (B, 3, 48, 48)
출력:  SR (B, 3, 192, 192)

구성:
  - Shallow Feature Extraction: Conv2d(3, 144, 3, 1, 1)
  - 6 x Residual Hybrid Attention Group (RHAG)
      각 RHAG 내부:
        - 6 x Hybrid Attention Block (HAB)
            - Layer Norm
            - Window-based Multi-head Self-Attention (window_size=16)
            - Channel Attention Block (reduction=16)
            - MLP (hidden_ratio=2)
        - 1 x Overlapping Cross-Attention Block (OCAB)
            - overlap_size=2 인 cross-window attention
  - Deep Feature Extraction: Conv2d(144, 144, 3, 1, 1)
  - Upsampler: PixelShuffle(x4)
  - 최종 출력: Conv2d(144, 3, 3, 1, 1)

embed_dim:    144
depths:       [6, 6, 6, 6, 6, 6]
num_heads:    [6, 6, 6, 6, 6, 6]
window_size:  16
mlp_ratio:    2
```

### HAT 캐싱 전처리 스크립트 로직
```python
# pseudo code
hat_model = load_hat_pretrained("HAT-S_SRx4.pth")
hat_model.eval().cuda()
hat_model.requires_grad_(False)

for img_path in all_LR_images:
    lr_img = load_image(img_path)                      # (H, W, 3)
    
    # sliding window inference (메모리 절약)
    sr_img = sliding_window_inference(
        model=hat_model,
        image=lr_img,
        tile_size=128,          # LR 기준 타일 크기
        tile_overlap=16,        # 경계 아티팩트 방지
        scale=4
    )
    # sr_img: (H*4, W*4, 3)
    
    save_image(sr_img, output_path)   # .npy 또는 .png
```

### Sliding Window Inference 상세
```python
def sliding_window_inference(model, image, tile_size=128, tile_overlap=16, scale=4):
    """
    큰 이미지를 타일 단위로 잘라서 HAT forward → 결과를 이어붙임
    overlap 영역은 linear blending으로 seam 제거
    """
    B, C, H, W = image.shape
    stride = tile_size - tile_overlap
    output = torch.zeros(B, C, H*scale, W*scale)
    weight = torch.zeros(B, 1, H*scale, W*scale)
    
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            # 타일 추출 (경계 처리 포함)
            y_end = min(y + tile_size, H)
            x_end = min(x + tile_size, W)
            y_start = y_end - tile_size
            x_start = x_end - tile_size
            
            tile = image[:, :, y_start:y_end, x_start:x_end]
            
            with torch.no_grad():
                sr_tile = model(tile)     # (B, 3, tile_size*4, tile_size*4)
            
            # output에 누적 (blending weight 적용)
            oy, ox = y_start * scale, x_start * scale
            oh, ow = sr_tile.shape[2], sr_tile.shape[3]
            output[:, :, oy:oy+oh, ox:ox+ow] += sr_tile
            weight[:, :, oy:oy+oh, ox:ox+ow] += 1
    
    return output / weight
```

---

## 3. Stage 2: Residual Diffusion UNet

### 역할
- residual = HR - I_hat (HAT이 놓친 고주파 디테일)의 분포를 학습
- I_hat을 condition으로 받아 conditional generation 수행

### 입출력 스펙
```
입력 채널: 6ch
  - noisy residual r_t:     3ch (RGB)
  - condition I_hat:        3ch (RGB)
  - 채널 방향으로 concat: (B, 6, 192, 192)

출력 채널: 3ch
  - predicted noise ε_θ:    3ch (RGB)
  - 크기: (B, 3, 192, 192)

Timestep: sinusoidal embedding → MLP → 각 ResBlock에 주입
```

### UNet 아키텍처 상세

```
=======================================================
 Residual Diffusion UNet (경량화 버전, ~25M params)
=======================================================

Timestep Embedding:
  sinusoidal_embedding(t, dim=256)
  → Linear(256, 512) → SiLU → Linear(512, 512)
  → t_emb: (B, 512)

-------------------------------------------------------
 Encoder (Downsampling Path)
-------------------------------------------------------

Level 0: 192x192
  in_conv: Conv2d(6, 64, 3, 1, 1)
  ResBlock(64,  64,  t_emb=512)
  ResBlock(64,  64,  t_emb=512)
  Downsample: Conv2d(64, 64, 3, 2, 1)     → 96x96

Level 1: 96x96
  ResBlock(64,  128, t_emb=512)
  ResBlock(128, 128, t_emb=512)
  Downsample: Conv2d(128, 128, 3, 2, 1)   → 48x48

Level 2: 48x48
  ResBlock(128, 256, t_emb=512)
  ResBlock(256, 256, t_emb=512)
  Downsample: Conv2d(256, 256, 3, 2, 1)   → 24x24

Level 3: 24x24
  ResBlock(256, 256, t_emb=512)
  ResBlock(256, 256, t_emb=512)
  Downsample: Conv2d(256, 256, 3, 2, 1)   → 12x12

-------------------------------------------------------
 Bottleneck: 12x12
-------------------------------------------------------

  ResBlock(256, 512, t_emb=512)
  SelfAttention(512, num_heads=8)           # 12x12라 연산량 적음
  ResBlock(512, 256, t_emb=512)

-------------------------------------------------------
 Decoder (Upsampling Path) — skip connection 포함
-------------------------------------------------------

Level 3: 12x12 → 24x24
  Upsample: nearest interpolation + Conv2d(256, 256, 3, 1, 1)
  concat skip (256+256=512)
  ResBlock(512, 256, t_emb=512)
  ResBlock(256, 256, t_emb=512)

Level 2: 24x24 → 48x48
  Upsample + Conv2d(256, 256, 3, 1, 1)
  concat skip (256+256=512)
  ResBlock(512, 256, t_emb=512)
  ResBlock(256, 128, t_emb=512)

Level 1: 48x48 → 96x96
  Upsample + Conv2d(128, 128, 3, 1, 1)
  concat skip (128+128=256)
  ResBlock(256, 128, t_emb=512)
  ResBlock(128, 64,  t_emb=512)

Level 0: 96x96 → 192x192
  Upsample + Conv2d(64, 64, 3, 1, 1)
  concat skip (64+64=128)
  ResBlock(128, 64, t_emb=512)
  ResBlock(64,  64, t_emb=512)

out_conv:
  GroupNorm(32, 64) → SiLU → Conv2d(64, 3, 3, 1, 1)

-------------------------------------------------------
 출력: ε_θ (B, 3, 192, 192)
-------------------------------------------------------
```

### ResBlock 상세 구조

```python
class ResBlock(nn.Module):
    """
    입력: x (B, C_in, H, W), t_emb (B, 512)
    출력: (B, C_out, H, W)
    """
    def __init__(self, c_in, c_out, t_emb_dim=512):
        # Block 1
        self.norm1 = GroupNorm(32, c_in)
        self.act1  = SiLU()
        self.conv1 = Conv2d(c_in, c_out, 3, 1, 1)
        
        # Timestep projection
        self.t_proj = Linear(t_emb_dim, c_out)
        
        # Block 2
        self.norm2 = GroupNorm(32, c_out)
        self.act2  = SiLU()
        self.drop  = Dropout(0.0)        # 학습 안정화 시 0.1로 변경 가능
        self.conv2 = Conv2d(c_out, c_out, 3, 1, 1)
        
        # Skip connection
        self.skip = Conv2d(c_in, c_out, 1) if c_in != c_out else Identity()
    
    def forward(self, x, t_emb):
        h = self.conv1(self.act1(self.norm1(x)))
        h = h + self.t_proj(SiLU()(t_emb))[:, :, None, None]   # timestep 주입
        h = self.conv2(self.drop(self.act2(self.norm2(h))))
        return h + self.skip(x)
```

### SelfAttention 상세 구조

```python
class SelfAttention(nn.Module):
    """
    Bottleneck에서만 사용 (12x12 해상도)
    """
    def __init__(self, channels, num_heads=8):
        self.norm = GroupNorm(32, channels)
        self.qkv  = Conv2d(channels, channels * 3, 1)
        self.proj = Conv2d(channels, channels, 1)
        self.num_heads = num_heads
        self.scale = (channels // num_heads) ** -0.5
    
    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).reshape(B, 3, self.num_heads, C // self.num_heads, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        attn = (q.transpose(-1, -2) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        h = (v @ attn.transpose(-1, -2)).reshape(B, C, H, W)
        
        return x + self.proj(h)
```

---

## 4. Noise Schedule (DDPM)

### 파라미터

```python
# Linear schedule
T = 1000                              # 총 timestep 수
beta_start = 1e-4
beta_end = 0.02
betas = torch.linspace(beta_start, beta_end, T)   # (T,)

# 파생 변수
alphas = 1.0 - betas                               # (T,)
alphas_cumprod = torch.cumprod(alphas, dim=0)       # ᾱ_t, (T,)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - alphas_cumprod)

# Posterior 계산용
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
posterior_variance = betas * (1 - alphas_cumprod_prev) / (1 - alphas_cumprod)
```

### Forward Process (학습 시)

```python
def q_sample(x_0, t, noise=None):
    """
    x_0: clean residual (B, 3, 192, 192)
    t:   timestep (B,)
    return: noisy residual r_t
    """
    if noise is None:
        noise = torch.randn_like(x_0)
    
    sqrt_alpha = sqrt_alphas_cumprod[t][:, None, None, None]
    sqrt_one_minus = sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
    
    return sqrt_alpha * x_0 + sqrt_one_minus * noise
```

---

## 5. YODA Sampling Logic (Inference Only)

### Confidence Map 생성

```python
def compute_confidence_map(r_predicted, t, T, strategy="magnitude"):
    """
    r_predicted: 현재 step에서 예측된 residual (B, 3, H, W)
    t:           현재 timestep
    T:           총 timestep
    
    return: M (B, 1, H, W), 값 범위 [0, 1]
            1 = HAT이 충분 (residual을 0으로 → HAT 값 유지)
            0 = diffusion 필요 (residual 유지)
    """
    if strategy == "magnitude":
        # residual 크기가 작으면 HAT이 이미 잘 복원한 것
        magnitude = torch.abs(r_predicted).mean(dim=1, keepdim=True)  # (B,1,H,W)
        
        # adaptive threshold: 초반 step에서는 느슨하게, 후반에서 엄격하게
        progress = 1.0 - (t / T)                         # 0→1 (시간 진행)
        tau = 0.1 * (1.0 - progress) + 0.02 * progress   # threshold 감소
        
        # soft mask (sigmoid로 부드럽게)
        temperature = 10.0
        M = torch.sigmoid((tau - magnitude) * temperature)
        
        # spatial smoothing (패치 경계 아티팩트 방지)
        M = F.avg_pool2d(M, kernel_size=5, stride=1, padding=2)
        
        return M
    
    elif strategy == "gradient":
        # 고주파 영역(엣지, 텍스처)은 diffusion에 맡김
        sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32)
        sobel_y = sobel_x.T
        # ... gradient magnitude 계산 후 유사한 thresholding
        pass
```

### DDPM Sampling with YODA

```python
@torch.no_grad()
def yoda_sample(unet, i_hat, shape, device):
    """
    unet:   학습된 Residual Diffusion UNet
    i_hat:  HAT 출력 (B, 3, 192, 192), 이미 HR 해상도
    shape:  (B, 3, 192, 192)
    
    return: 최종 SR 이미지 (B, 3, 192, 192)
    """
    # 순수 가우시안 노이즈에서 시작
    r_t = torch.randn(shape, device=device)
    
    for t in reversed(range(T)):           # T-1, T-2, ..., 1, 0
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        
        # --- Step 1: UNet으로 노이즈 예측 ---
        unet_input = torch.cat([r_t, i_hat], dim=1)     # (B, 6, 192, 192)
        eps_pred = unet(unet_input, t_batch)              # (B, 3, 192, 192)
        
        # --- Step 2: x_0 예측 (r_0 예측) ---
        sqrt_alpha = sqrt_alphas_cumprod[t]
        sqrt_one_minus = sqrt_one_minus_alphas_cumprod[t]
        r_0_pred = (r_t - sqrt_one_minus * eps_pred) / sqrt_alpha
        r_0_pred = torch.clamp(r_0_pred, -1.0, 1.0)      # 안정화
        
        # --- Step 3: YODA Confidence Masking ---
        M_t = compute_confidence_map(r_0_pred, t, T)
        r_0_pred = (1.0 - M_t) * r_0_pred                 # HAT이 잘한 곳: 0으로
        
        # --- Step 4: DDPM posterior sampling ---
        if t > 0:
            # posterior mean
            beta_t = betas[t]
            alpha_t = alphas[t]
            alpha_bar_t = alphas_cumprod[t]
            alpha_bar_prev = alphas_cumprod_prev[t]
            
            # mean 계산 (두 가지 방법 중 x_0 prediction 방식)
            coef1 = beta_t * torch.sqrt(alpha_bar_prev) / (1 - alpha_bar_t)
            coef2 = (1 - alpha_bar_prev) * torch.sqrt(alpha_t) / (1 - alpha_bar_t)
            mean = coef1 * r_0_pred + coef2 * r_t
            
            # variance
            var = posterior_variance[t]
            noise = torch.randn_like(r_t)
            r_t = mean + torch.sqrt(var) * noise
        else:
            r_t = r_0_pred
    
    # 최종: I_hat + residual
    sr = i_hat + r_t
    sr = torch.clamp(sr, 0.0, 1.0)
    
    return sr
```

### DDIM Sampling with YODA (빠른 추론용)

```python
@torch.no_grad()
def yoda_ddim_sample(unet, i_hat, shape, device, ddim_steps=50, eta=0.0):
    """
    DDIM: T=1000 step을 50 step으로 단축
    eta=0.0: deterministic, eta=1.0: DDPM과 동일
    """
    # DDIM timestep subsequence
    step_size = T // ddim_steps
    timesteps = list(range(0, T, step_size))    # [0, 20, 40, ..., 980]
    timesteps = list(reversed(timesteps))        # [980, 960, ..., 0]
    
    r_t = torch.randn(shape, device=device)
    
    for i, t in enumerate(timesteps):
        t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
        t_prev = timesteps[i + 1] if i + 1 < len(timesteps) else 0
        
        # UNet 예측
        unet_input = torch.cat([r_t, i_hat], dim=1)
        eps_pred = unet(unet_input, t_batch)
        
        # x_0 예측
        alpha_bar_t = alphas_cumprod[t]
        alpha_bar_prev = alphas_cumprod[t_prev] if t_prev > 0 else torch.tensor(1.0)
        
        r_0_pred = (r_t - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t)
        r_0_pred = torch.clamp(r_0_pred, -1.0, 1.0)
        
        # YODA masking
        M_t = compute_confidence_map(r_0_pred, t, T)
        r_0_pred = (1.0 - M_t) * r_0_pred
        
        # DDIM step
        sigma = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * \
                torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)
        
        dir_xt = torch.sqrt(1 - alpha_bar_prev - sigma**2) * eps_pred
        noise = torch.randn_like(r_t) if t_prev > 0 else 0
        
        r_t = torch.sqrt(alpha_bar_prev) * r_0_pred + dir_xt + sigma * noise
    
    sr = i_hat + r_t
    sr = torch.clamp(sr, 0.0, 1.0)
    return sr
```

---

## 6. 데이터 파이프라인

### 디렉토리 구조
```
data/
├── train/
│   ├── lr/             # 원본 LR 이미지 (.png 또는 .tif)
│   ├── hr/             # 원본 HR 이미지
│   └── hat_cache/      # HAT 캐싱 출력 (1회 전처리)
├── valid/
│   ├── lr/
│   ├── hr/
│   └── hat_cache/
└── test/
    ├── lr/
    ├── hr/
    └── hat_cache/
```

### Dataset 클래스

```python
class ResidualDiffusionDataset(Dataset):
    """
    HR과 HAT 캐싱 출력에서 동일 좌표 random crop → residual 계산
    """
    def __init__(self, hr_dir, hat_cache_dir, patch_size=192, augment=True):
        self.hr_paths = sorted(glob(f"{hr_dir}/*"))
        self.hat_paths = sorted(glob(f"{hat_cache_dir}/*"))
        self.patch_size = patch_size          # HR 기준
        self.augment = augment
        
        assert len(self.hr_paths) == len(self.hat_paths)
    
    def __len__(self):
        return len(self.hr_paths)
    
    def __getitem__(self, idx):
        # 1. 이미지 로드
        hr = load_image(self.hr_paths[idx])         # (3, H, W), [0, 1]
        i_hat = load_image(self.hat_paths[idx])     # (3, H, W), [0, 1]
        
        # 2. 동일 좌표 random crop
        _, H, W = hr.shape
        p = self.patch_size
        y = random.randint(0, H - p)
        x = random.randint(0, W - p)
        
        hr_patch = hr[:, y:y+p, x:x+p]              # (3, 192, 192)
        hat_patch = i_hat[:, y:y+p, x:x+p]          # (3, 192, 192)
        
        # 3. On-the-fly augmentation
        if self.augment:
            # Random horizontal flip
            if random.random() > 0.5:
                hr_patch = torch.flip(hr_patch, dims=[2])
                hat_patch = torch.flip(hat_patch, dims=[2])
            
            # Random vertical flip
            if random.random() > 0.5:
                hr_patch = torch.flip(hr_patch, dims=[1])
                hat_patch = torch.flip(hat_patch, dims=[1])
            
            # Random 90° rotation
            k = random.randint(0, 3)
            if k > 0:
                hr_patch = torch.rot90(hr_patch, k, dims=[1, 2])
                hat_patch = torch.rot90(hat_patch, k, dims=[1, 2])
        
        # 4. Residual 계산
        residual = hr_patch - hat_patch               # (3, 192, 192)
        
        return {
            'residual': residual,       # diffusion target
            'i_hat': hat_patch,         # condition
            'hr': hr_patch,             # evaluation용
        }
```

### DataLoader 설정

```python
train_dataset = ResidualDiffusionDataset(
    hr_dir="data/train/hr",
    hat_cache_dir="data/train/hat_cache",
    patch_size=192,
    augment=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=4,              # 10GB GPU, FP16 기준
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    drop_last=True,
    persistent_workers=True    # worker 재생성 방지
)
```

---

## 7. 학습 루프

### 하이퍼파라미터

```python
config = {
    # 모델
    'T':                1000,
    'beta_start':       1e-4,
    'beta_end':         0.02,
    'unet_channels':    [64, 128, 256, 256, 512],  # encoder + bottleneck
    't_emb_dim':        512,
    
    # 학습
    'batch_size':       4,          # GPU 10GB 기준
    'lr':               2e-4,
    'weight_decay':     0.0,
    'optimizer':        'AdamW',
    'betas':            (0.9, 0.999),
    'ema_decay':        0.9999,     # EMA model for stable inference
    'grad_clip':        1.0,
    'warmup_steps':     5000,
    'total_steps':      500000,     # 또는 epoch 기반
    'fp16':             True,       # Mixed precision 필수
    'grad_checkpoint':  True,       # VRAM 절약
    
    # 데이터
    'patch_size':       192,        # HR 기준
    'num_workers':      4,
    
    # 로깅
    'log_every':        100,
    'save_every':       10000,
    'sample_every':     5000,
}
```

### 학습 코드 구조

```python
# 모델 초기화
unet = UNet(in_ch=6, out_ch=3, channels=[64,128,256,256], t_emb_dim=512).cuda()
ema_model = copy.deepcopy(unet)
optimizer = AdamW(unet.parameters(), lr=2e-4)
scaler = GradScaler()    # FP16

# 학습 루프
for step in range(total_steps):
    batch = next(train_loader_iter)
    residual = batch['residual'].cuda()     # (B, 3, 192, 192)
    i_hat = batch['i_hat'].cuda()           # (B, 3, 192, 192)
    
    # 1. Random timestep
    t = torch.randint(0, T, (B,), device='cuda')
    
    # 2. Forward diffusion
    noise = torch.randn_like(residual)
    r_t = q_sample(residual, t, noise)       # noisy residual
    
    # 3. UNet forward
    with autocast():
        unet_input = torch.cat([r_t, i_hat], dim=1)   # (B, 6, 192, 192)
        noise_pred = unet(unet_input, t)                # (B, 3, 192, 192)
        loss = F.mse_loss(noise_pred, noise)             # simple loss
    
    # 4. Backward
    optimizer.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(unet.parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
    
    # 5. EMA update
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), unet.parameters()):
            p_ema.data.mul_(0.9999).add_(p.data, alpha=1-0.9999)
    
    # 6. Learning rate warmup
    if step < warmup_steps:
        lr = config['lr'] * step / warmup_steps
        for pg in optimizer.param_groups:
            pg['lr'] = lr
```

### Gradient Checkpointing 적용

```python
# UNet의 ResBlock에 적용하여 VRAM 절약
from torch.utils.checkpoint import checkpoint

class ResBlock(nn.Module):
    def forward(self, x, t_emb):
        if self.training and self.use_checkpoint:
            return checkpoint(self._forward, x, t_emb, use_reentrant=False)
        return self._forward(x, t_emb)
    
    def _forward(self, x, t_emb):
        # 실제 forward 로직
        ...
```

---

## 8. 평가 메트릭

```python
# Distortion metrics (HAT 대비 개선 확인)
PSNR:    skimage.metrics.peak_signal_noise_ratio
SSIM:    skimage.metrics.structural_similarity

# Perceptual metrics (Diffusion 효과 확인)
LPIPS:   lpips.LPIPS(net='alex')
FID:     torch_fidelity (데이터셋 단위)

# 평가 시
# HAT only:      I_hat vs HR         → PSNR 높음, LPIPS 높음(나쁨)
# HAT + Diff:    SR vs HR            → PSNR 약간↓, LPIPS 크게↓(좋음)
# HAT + YODA:    SR_yoda vs HR       → PSNR 유지, LPIPS ↓(최적)
```

---

## 9. 추론 파이프라인 (전체)

```python
@torch.no_grad()
def inference(lr_image, hat_model, unet, device):
    """
    lr_image: (1, 3, H, W) 원본 LR 이미지
    return:   (1, 3, H*4, W*4) 최종 SR
    """
    # Stage 1: HAT
    i_hat = sliding_window_inference(
        model=hat_model,
        image=lr_image,
        tile_size=128,
        tile_overlap=16,
        scale=4
    )   # (1, 3, H*4, W*4)
    
    # Stage 2: 큰 이미지면 타일 단위 diffusion
    sr = tiled_yoda_diffusion(
        unet=unet,
        i_hat=i_hat,
        tile_size=192,        # HR 기준 diffusion 패치
        tile_overlap=32,      # seam 방지
        ddim_steps=50,        # 빠른 추론
        device=device
    )
    
    return sr


def tiled_yoda_diffusion(unet, i_hat, tile_size=192, tile_overlap=32,
                          ddim_steps=50, device='cuda'):
    """
    큰 이미지를 타일 단위로 diffusion → 블렌딩
    HAT sliding window와 동일한 로직
    """
    B, C, H, W = i_hat.shape
    stride = tile_size - tile_overlap
    output = torch.zeros_like(i_hat)
    weight = torch.zeros(B, 1, H, W, device=device)
    
    for y in range(0, H, stride):
        for x in range(0, W, stride):
            y_end = min(y + tile_size, H)
            x_end = min(x + tile_size, W)
            y_start = y_end - tile_size
            x_start = x_end - tile_size
            
            hat_tile = i_hat[:, :, y_start:y_end, x_start:x_end]
            
            sr_tile = yoda_ddim_sample(
                unet=unet,
                i_hat=hat_tile,
                shape=(B, 3, tile_size, tile_size),
                device=device,
                ddim_steps=ddim_steps,
                eta=0.0
            )
            
            output[:, :, y_start:y_end, x_start:x_end] += sr_tile
            weight[:, :, y_start:y_end, x_start:x_end] += 1
    
    return output / weight
```

---

## 10. VRAM 예산 (10GB, FP16 기준)

```
구성요소                          VRAM
─────────────────────────────────────────
UNet parameters (~25M, FP16)     ~50MB
UNet optimizer states (AdamW)    ~200MB
Activations (192x192, B=4)      ~3-4GB
  └ gradient checkpointing 시    ~1.5-2GB
Batch data (입출력 텐서)          ~0.5GB
Gradient buffer                  ~50MB
CUDA context                     ~0.5GB
─────────────────────────────────────────
합계 (grad checkpoint 적용)      ~3-4GB
여유                             ~6-7GB
─────────────────────────────────────────

→ batch_size=4 안정적 운용 가능
→ 여유 있으면 batch_size=8까지 시도 가능
```

---

## 11. 파일 구조 (구현 시)

```
project/
├── configs/
│   └── default.yaml              # 모든 하이퍼파라미터
├── models/
│   ├── unet.py                   # Residual Diffusion UNet
│   ├── resblock.py               # ResBlock, SelfAttention
│   ├── diffusion.py              # noise schedule, q_sample, p_sample
│   └── yoda.py                   # confidence map, YODA sampling
├── data/
│   ├── dataset.py                # ResidualDiffusionDataset
│   └── transforms.py             # augmentation
├── scripts/
│   ├── cache_hat.py              # HAT 캐싱 전처리
│   ├── train.py                  # 학습 루프
│   ├── inference.py              # 추론 파이프라인
│   └── evaluate.py               # 메트릭 계산
├── pretrained/
│   └── HAT-S_SRx4.pth
└── outputs/
    ├── checkpoints/
    ├── samples/
    └── logs/
```
