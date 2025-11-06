import torch, torch.nn as nn, torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from einops import rearrange, repeat
from typing import Optional, Dict
from .utils import expand_first_conv_in_channels, LearnedPositionalEncoding

SD_SCALING = 0.18215  # Stable Diffusion latent scaling

class ActionConditioner(nn.Module):
    def __init__(self, num_actions: int, seq_len: int, hidden_dim: int = 768, noise_buckets: int = 10):
        super().__init__()
        self.action_emb = nn.Embedding(num_actions, hidden_dim)
        self.pos_emb = LearnedPositionalEncoding(seq_len, hidden_dim)
        self.noise_emb = nn.Embedding(noise_buckets, hidden_dim)
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.noise_buckets = noise_buckets

    def forward(self, actions: torch.LongTensor, noise_bucket: torch.LongTensor):
        """
        actions: (B, L) int tokens
        noise_bucket: (B,) int in [0, noise_buckets-1]
        returns encoder_hidden_states: (B, 1+L, hidden_dim) where first token is noise token
        """
        B, L = actions.shape
        a = self.action_emb(actions) + self.pos_emb(L).to(actions.device)  # (B,L,D)
        noise_tok = self.noise_emb(noise_bucket).unsqueeze(1)              # (B,1,D)
        cond = torch.cat([noise_tok, a], dim=1)
        return cond

class GameNGenFlappy(nn.Module):
    """
    Wraps SD VAE + UNet with modifications:
     - UNet input channels = 4 (noised target latent) + 4*K (K context latents concatenated)
     - Cross-attention conditioning replaced by action tokens (+ a noise-level token)
    """
    def __init__(self, sd_model_dir: str, context_frames: int, action_horizon: int,
                 num_actions: int = 2, noise_buckets: int = 10, use_v_pred: bool = True):
        super().__init__()
        # Load VAE + UNet from SD1.5 (or SD1.4)
        self.vae = AutoencoderKL.from_pretrained(sd_model_dir, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(sd_model_dir, subfolder="unet")
        # Expand UNet input conv to accept (4 + 4*K) channels
        extra = 4 * context_frames
        if extra > 0:
            self.unet = expand_first_conv_in_channels(self.unet, extra_in_channels=extra)

        # Replace text conditioning with action conditioning
        cross_dim = self.unet.config.cross_attention_dim
        self.cond = ActionConditioner(num_actions=num_actions, seq_len=action_horizon,
                                      hidden_dim=cross_dim, noise_buckets=noise_buckets)
        # Diffusion scheduler (v-prediction)
        self.scheduler = DDPMScheduler(prediction_type=("v_prediction" if use_v_pred else "epsilon"),
                                       num_train_timesteps=1000, beta_schedule="linear")

        self.context_frames = context_frames
        self.action_horizon = action_horizon
        self.num_actions = num_actions
        self.noise_buckets = noise_buckets
        self.use_v_pred = use_v_pred

        # Freeze VAE encoder by default (decoder FT is optional and separate)
        for p in self.vae.encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def encode_img(self, x: torch.FloatTensor) -> torch.FloatTensor:
        # x in [B,3,H,W] scaled to [-1,1]
        posterior = self.vae.encode(x).latent_dist
        z = posterior.sample() * SD_SCALING
        return z

    @torch.no_grad()
    def decode_latents(self, z: torch.FloatTensor) -> torch.FloatTensor:
        z = z / SD_SCALING
        x = self.vae.decode(z).sample
        return x.clamp(-1, 1)

    def forward(self, batch: Dict, device: torch.device, max_noise: float = 0.7):
        """
        Teacher-forced training on a single step.
          - Encode target image to latent and add diffusion noise at step t
          - Encode K context images to latents and add *Gaussian* corruption (noise augmentation)
          - Concatenate [noised_target_latent, K * context_latent] along channel dim
          - Cross-attend on [noise-token, action tokens]
        """
        # Prepare images to [-1,1]
        target = (batch["target_img"].to(device) * 2.0) - 1.0           # (B,3,H,W)
        B = target.shape[0]
        use_context = batch["use_context"].to(device).view(B)
        actions = batch["actions"].to(device)                            # (B,L)

        # Encode target latent
        with torch.no_grad():
            target_latent = self.encode_img(target)                      # (B,4,h,w)

        # Diffusion time step
        t = torch.randint(0, self.scheduler.config.num_train_timesteps, (B,), device=device).long()
        noise = torch.randn_like(target_latent)
        noisy_latent = self.scheduler.add_noise(target_latent, noise, t) # (B,4,h,w)

        # Context latents (optionally dropped)
        if batch["context_imgs"] is not None:
            ctx_imgs = batch["context_imgs"].to(device)                  # (B,K,3,H,W) or (K,3,H,W) per sample? ensure batch
            if ctx_imgs.dim() == 4:  # dataset may deliver per-sample (K,3,H,W)
                ctx_imgs = ctx_imgs.unsqueeze(0).repeat(B,1,1,1,1)
        else:
            ctx_imgs = None

        if ctx_imgs is not None:
            # [-1,1] scaling
            ctx_imgs = (ctx_imgs * 2.0) - 1.0
            K = ctx_imgs.shape[1]
            ctx_latents = []
            with torch.no_grad():
                for k in range(K):
                    z = self.encode_img(ctx_imgs[:,k])
                    ctx_latents.append(z)
            ctx_latents = torch.stack(ctx_latents, dim=1)                # (B,K,4,h,w)

            # Noise augmentation on context (Gaussian, not diffusion timestep)
            # Sample per-batch noise level in [0, max_noise], bucketized for embedding
            noise_levels = torch.rand(B, device=device) * max_noise      # [0, max_noise]
            buckets = torch.clamp((noise_levels / max_noise * (self.noise_buckets-1)).round().long(), 0, self.noise_buckets-1)
            gauss = torch.randn_like(ctx_latents)
            ctx_latents = ctx_latents + noise_levels.view(B,1,1,1,1) * gauss

            # Concatenate along channels
            ctx_latents = ctx_latents.view(B, -1, *ctx_latents.shape[-2:])  # (B, 4*K, h, w)
        else:
            # No context -> zero channels of same spatial size
            _, _, h, w = noisy_latent.shape
            K = self.context_frames
            ctx_latents = torch.zeros(B, 4*K, h, w, device=device)
            buckets = torch.zeros(B, dtype=torch.long, device=device)

        # Combine latents
        unet_in = torch.cat([noisy_latent, ctx_latents], dim=1)          # (B, 4+4K, h, w)

        # Action + noise-level conditioning
        enc_states = self.cond(actions, buckets)                          # (B, 1+L, D)

        # UNet predicts v (or eps)
        model_pred = self.unet(unet_in, t, encoder_hidden_states=enc_states).sample

        # Target for v-prediction or epsilon
        if self.use_v_pred:
            # v = alpha_t * eps - sigma_t * x0 (see diffusers utils)
            # Use built-in conversion
            target = self.scheduler.get_velocity(target_latent, noise, t)
        else:
            target = noise

        loss = F.mse_loss(model_pred, target)
        return loss
