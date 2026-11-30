from __future__ import annotations

from itertools import chain
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from munch import Munch
from torch.nn import CTCLoss, CrossEntropyLoss
from torch.utils.data import DataLoader

from higan_frequency.data import (SpiSGANHDF5Dataset, WriterPairBatchSampler,
                                  collate_words)
from higan_frequency.frequency import FREQUENCY_ENCODER_VARIANT, FrequencyStyleEncoder
from higan_frequency.losses import (optional_supcon_loss,
                                    supervised_contrastive_loss,
                                    supcon_weight_at_step)
from higan_frequency.preview import save_preview
from lib.alphabet import Alphabets, get_lexicon, strLabelConverter, word_capitalize
from lib.utils import AverageMeterManager, get_logger, option_to_string
from networks.BigGAN_networks import Discriminator, Generator
from networks.module import Recognizer, WriterIdentifier
from networks.utils import get_scheduler, idx_to_words, rand_clip, set_requires_grad

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    from tensorboardX import SummaryWriter


def kl_loss(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return torch.mean(-0.5 * torch.sum(1 + logvar - mu.square() - logvar.exp(), dim=1))


def training_time_limit_reached(started_at: float, max_hours: float,
                                now: float | None = None) -> bool:
    if max_hours <= 0:
        return False
    current = time.monotonic() if now is None else float(now)
    return current - started_at >= max_hours * 3600.0


class BaseModel:
    def __init__(self, opt, log_root: str, dataset_root: str):
        self.opt = opt
        self.device = torch.device(opt.device)
        self.log_root = str(Path(log_root).resolve())
        self.dataset_root = str(Path(dataset_root).resolve())
        self.models = Munch()
        self.logger = None
        self.writer = None
        self.label_converter = strLabelConverter("spisgan_iam")

    def create_logger(self):
        Path(self.log_root).mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_root)
        Path(self.log_root, "config.txt").write_text(option_to_string(self.opt), encoding="utf-8")
        self.logger = get_logger(self.log_root)

    def print(self, value):
        (self.logger.info if self.logger else print)(value)

    def set_mode(self, mode: str):
        for model in self.models.values():
            model.train(mode == "train")

    def checkpoint_path(self, tag: str) -> Path:
        return Path(self.log_root, self.opt.training.ckpt_dir, f"{tag}.pth")

    def save(self, tag: str, epoch: int):
        path = self.checkpoint_path(tag)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "models": {name: model.state_dict() for name, model in self.models.items()},
            "epoch": int(epoch),
            "frequency": {"padding_mode": str(self.opt.frequency.padding_mode),
                          "encoder_variant": FREQUENCY_ENCODER_VARIANT},
            "supcon": {
                "enabled": bool(self.opt.supcon.enabled),
                "weight": float(self.opt.supcon.weight),
                "start_step": int(self.opt.supcon.start_step),
                "ramp_steps": int(self.opt.supcon.ramp_steps),
                "temperature": float(self.opt.supcon.temperature),
                "text_mode": str(self.opt.supcon.text_mode),
                "writers_per_batch": int(self.opt.supcon.writers_per_batch),
            },
            "alphabet": "spisgan_iam",
        }, path)
        return path

    def load(self, path: str | Path):
        checkpoint = torch.load(path, map_location=self.device)
        variant = checkpoint.get("frequency", {}).get("encoder_variant")
        if variant != FREQUENCY_ENCODER_VARIANT:
            raise ValueError(
                "checkpoint frequency encoder mismatch: "
                f"checkpoint={variant!r}, configured={FREQUENCY_ENCODER_VARIANT!r}; "
                "band-specific encoders require retraining")
        for name, model in self.models.items():
            model.load_state_dict(checkpoint["models"][name])
        return checkpoint


class AdversarialModel(BaseModel):
    """Original HiGAN objectives with frequency-conditioned reference styles."""

    def __init__(self, opt, log_root="./", dataset_root="data"):
        super().__init__(opt, log_root, dataset_root)
        expected_classes = len(Alphabets["spisgan_iam"])
        configured = [int(opt.GenModel.n_class), int(opt.DiscModel.n_class), int(opt.OcrModel.n_class)]
        if configured != [expected_classes] * 3:
            raise ValueError(f"SpiS-GAN requires {expected_classes} G/D/R classes; got {configured}")
        if int(opt.WidModel.n_writer) != 339:
            raise ValueError("SpiS-GAN train split requires WidModel.n_writer=339")
        if int(opt.GenModel.style_dim) != 128 or int(opt.EncModel.style_dim) != 32:
            raise ValueError("frequency conditioning requires GenModel.style_dim=128 and EncModel.style_dim=32")
        if str(opt.frequency.encoder_variant) != FREQUENCY_ENCODER_VARIANT:
            raise ValueError(
                f"frequency.encoder_variant must be {FREQUENCY_ENCODER_VARIANT!r}")

        self.lexicon = get_lexicon(opt.training.lexicon, Alphabets["spisgan_iam"],
                                   max_length=opt.training.max_word_len)
        self.models = Munch(
            G=Generator(**opt.GenModel).to(self.device),
            D=Discriminator(**opt.DiscModel).to(self.device),
            R=Recognizer(**opt.OcrModel).to(self.device),
            E=FrequencyStyleEncoder(padding_mode=opt.frequency.padding_mode,
                                    band_config=opt.frequency.band_encoders,
                                    **opt.EncModel).to(self.device),
            W=WriterIdentifier(**opt.WidModel).to(self.device),
        )
        self.ctc_loss = CTCLoss(zero_infinity=True, reduction="mean")
        self.classify_loss = CrossEntropyLoss()
        self.style_reconstruction = bool(opt.training.style_reconstruction)
        self.supcon_enabled = bool(opt.supcon.enabled)
        self.supcon_weight = float(opt.supcon.weight)
        self.supcon_start_step = int(opt.supcon.start_step)
        self.supcon_ramp_steps = int(opt.supcon.ramp_steps)
        self.supcon_temperature = float(opt.supcon.temperature)
        self.supcon_text_mode = str(opt.supcon.text_mode)
        self.supcon_writers_per_batch = int(opt.supcon.writers_per_batch)
        self.preview_every_steps = int(opt.training.preview_every_steps)
        self.preview_items = int(opt.training.preview_items)
        self.max_hours = float(opt.training.max_hours)
        if self.preview_every_steps < 0:
            raise ValueError("training.preview_every_steps must be non-negative")
        if self.preview_items < 1:
            raise ValueError("training.preview_items must be positive")
        if self.max_hours < 0:
            raise ValueError("training.max_hours must be non-negative")
        if self.supcon_weight < 0:
            raise ValueError("supcon.weight must be non-negative")
        if self.supcon_start_step < 1 or self.supcon_ramp_steps < 0:
            raise ValueError("supcon.start_step must be >= 1 and ramp_steps non-negative")
        if self.supcon_temperature <= 0:
            raise ValueError("supcon.temperature must be positive")
        if self.supcon_text_mode not in {"shared", "per_item"}:
            raise ValueError("supcon.text_mode must be 'shared' or 'per_item'")
        if (self.supcon_enabled
                and int(opt.training.batch_size) != 2 * self.supcon_writers_per_batch):
            raise ValueError(
                "SupCon requires training.batch_size == 2 * supcon.writers_per_batch")

    def _random_labels(self, batch_size: int):
        indices = torch.randint(len(self.lexicon), (batch_size,), device=self.device)
        words = idx_to_words(indices.cpu().tolist(), self.lexicon, self.opt.training.capitalize_ratio)
        labels, lengths = self.label_converter.encode(words)
        return labels.to(self.device).long(), lengths.to(self.device).long()

    def _reference_latent(self, images, image_lens, vae_mode=True):
        encoded = self.models.E(
            images, image_lens, self.models.W.cnn_backbone, vae_mode=vae_mode)
        style = encoded[0] if vae_mode else encoded
        noise = torch.randn((len(images), 32), device=self.device)
        return torch.cat((noise, style), dim=1), encoded

    def _generate(self, latent, labels, label_lens):
        return self.models.G(latent, labels, label_lens)

    def _supcon_loss(self, images, image_lens, writers, labels, label_lens):
        """Generated-style SupCon branch from HiGAN-Contrastive."""
        reference_style = self.models.E(
            images, image_lens, self.models.W.cnn_backbone, vae_mode=False)
        if self.supcon_text_mode == "shared":
            labels = labels[:1].expand(len(images), -1).contiguous()
            label_lens = label_lens[:1].expand(len(images)).contiguous()
        shared_noise = torch.randn((1, 32), device=self.device).expand(len(images), -1)
        generated = self._generate(
            torch.cat((shared_noise, reference_style), dim=1), labels, label_lens)
        generated_style = self.models.E(
            generated, label_lens * int(self.opt.char_width),
            self.models.W.cnn_backbone, vae_mode=False)
        return supervised_contrastive_loss(
            generated_style, writers, self.supcon_temperature)

    @torch.inference_mode()
    def save_training_preview(self, batch, epoch: int, global_step: int) -> Path:
        modes = {name: model.training for name, model in self.models.items()}
        for model in self.models.values():
            model.eval()
        try:
            images, image_lens, _, _, writers, reference_texts = batch[:6]
            count = min(self.preview_items, len(images))
            images = images[:count].to(self.device)
            image_lens = image_lens[:count].to(self.device)
            writers = writers[:count].tolist()
            reference_texts = list(reference_texts[:count])

            preview_seed = int(self.opt.seed) + int(global_step)
            word_rng = random.Random(preview_seed)
            query_texts = []
            for reference_text in reference_texts:
                candidates = self.lexicon
                query = word_rng.choice(candidates)
                if len(candidates) > 1:
                    while query.lower() == reference_text.lower():
                        query = word_rng.choice(candidates)
                if word_rng.random() < float(self.opt.training.capitalize_ratio):
                    query = word_capitalize(query)
                query_texts.append(query)
            labels, label_lens = self.label_converter.encode(query_texts)
            labels = labels.to(self.device).long()
            label_lens = label_lens.to(self.device).long()
            generated_lens = label_lens * int(self.opt.char_width)

            generator = torch.Generator(device=self.device)
            generator.manual_seed(preview_seed)
            random_z_single = torch.randn(
                (1, 128), generator=generator, device=self.device)
            random_z = random_z_single.expand(count, -1)
            frequency_style = self.models.E(
                images, image_lens, self.models.W.cnn_backbone, vae_mode=False)
            frequency_low, frequency_high, frequency_masks = (
                self.models.E.band_splitter(
                    images, image_lens, return_masks=True))
            reference_noise = torch.randn(
                (count, 32), generator=generator, device=self.device)
            random_images = self._generate(random_z, labels, label_lens)
            reference_images = self._generate(
                torch.cat((reference_noise, frequency_style), dim=1), labels, label_lens)

            metadata = {
                "phase": "training",
                "epoch": int(epoch),
                "global_step": int(global_step),
                "seed": preview_seed,
                "latent_order": ["noise32", "fused_style96"],
                "frequency_encoder_variant": FREQUENCY_ENCODER_VARIANT,
                "frequency": {
                    "padding_mode": str(self.opt.frequency.padding_mode),
                },
                "supcon": {
                    "enabled": self.supcon_enabled,
                    "weight": self.supcon_weight,
                    "effective_weight": supcon_weight_at_step(
                        max(1, int(global_step)), self.supcon_weight,
                        self.supcon_start_step, self.supcon_ramp_steps)
                    if self.supcon_enabled else 0.0,
                    "text_mode": self.supcon_text_mode,
                },
                "random_style": {
                    "definition": "One shared 128-D N(0,I) latent for every row.",
                    "z": random_z_single[0].float().cpu().tolist(),
                },
                "reference_style": {
                    "definition": "Per-row [noise32, fused multiband style96].",
                    "noise": reference_noise.float().cpu().tolist(),
                    "fused_style_vectors": frequency_style.float().cpu().tolist(),
                },
            }
            path = Path(self.log_root, "previews", f"step_{global_step:08d}.png")
            return save_preview(
                images, image_lens, random_images, reference_images, generated_lens,
                reference_texts, query_texts, path, max_items=count,
                writer_ids=writers,
                header=f"TRAIN | epoch={epoch:03d} | global_step={global_step:08d} | seed={preview_seed}",
                metadata=metadata,
                frequency_low=frequency_low,
                frequency_high=frequency_high,
                frequency_masks=frequency_masks)
        finally:
            for name, model in self.models.items():
                model.train(modes[name])

    def train(self, max_batches: int = 0):
        self.create_logger()
        opt = self.opt
        # Deliberately instantiate only train_32.hdf5. test_32.hdf5 is first
        # touched by evaluate.py after the final epoch.
        train_dataset = SpiSGANHDF5Dataset(self.dataset_root, "train")
        use_pinned_memory = self.device.type == "cuda"
        num_workers = int(opt.training.num_workers)
        pair_sampler = None
        loader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": use_pinned_memory,
            "persistent_workers": num_workers > 0,
            "collate_fn": collate_words,
        }
        if self.supcon_enabled:
            pair_sampler = WriterPairBatchSampler(
                train_dataset.wids, self.supcon_writers_per_batch, int(opt.seed))
            loader = DataLoader(
                train_dataset, batch_sampler=pair_sampler, **loader_kwargs)
            self.print(
                "SupCon enabled: "
                f"weight={self.supcon_weight:g}, start_step={self.supcon_start_step}, "
                f"ramp_steps={self.supcon_ramp_steps}, "
                f"temperature={self.supcon_temperature:g}, "
                f"text_mode={self.supcon_text_mode}")
        else:
            loader = DataLoader(
                train_dataset, batch_size=opt.training.batch_size, shuffle=True,
                drop_last=True, **loader_kwargs)
            self.print("SupCon disabled; using the baseline shuffled DataLoader")
        optimizers = Munch(
            G=torch.optim.Adam(chain(self.models.G.parameters(), self.models.E.parameters()),
                               lr=opt.training.lr,
                               betas=(opt.training.adam_b1, opt.training.adam_b2)),
            D=torch.optim.Adam(chain(self.models.D.parameters(), self.models.R.parameters(),
                                     self.models.W.parameters()), lr=opt.training.lr,
                               betas=(opt.training.adam_b1, opt.training.adam_b2)),
        )
        schedulers = [get_scheduler(optimizer, opt.training) for optimizer in optimizers.values()]
        meters = AverageMeterManager([
            "adv_loss", "fake_disc_loss", "real_disc_loss", "info_loss",
            "fake_ctc_loss", "real_ctc_loss", "fake_wid_loss", "real_wid_loss",
            "kl_loss", "gp_ctc", "gp_info", "gp_wid", "supcon_loss",
            "supcon_weight",
        ])
        iteration = 0
        started_at = time.monotonic()
        stopped_by_time_limit = False
        if self.max_hours > 0:
            self.print(f"Training time limit: {self.max_hours:.2f} hours")
        for epoch in range(1, int(opt.training.epochs) + 1):
            if pair_sampler is not None:
                pair_sampler.set_epoch(epoch - 1)
            for batch_index, batch in enumerate(loader):
                images, image_lens, labels, label_lens, writers, _ = batch[:6]
                real = images.to(self.device, non_blocking=use_pinned_memory)
                real_lens = image_lens.to(self.device, non_blocking=use_pinned_memory)
                real_labels = labels.to(
                    self.device, dtype=torch.long, non_blocking=use_pinned_memory)
                real_label_lens = label_lens.to(
                    self.device, dtype=torch.long, non_blocking=use_pinned_memory)
                writers = writers.to(self.device, non_blocking=use_pinned_memory)
                self.set_mode("train")
                optimizers.D.zero_grad(set_to_none=True)
                set_requires_grad([self.models.G, self.models.E], False)
                set_requires_grad([self.models.D, self.models.R, self.models.W], True)
                real_ctc = self.models.R(real)
                real_ctc_loss = self.ctc_loss(real_ctc, real_labels, real_lens // 8, real_label_lens)
                clipped, clipped_lens = rand_clip(real, real_lens)
                real_wid_loss = self.classify_loss(self.models.W(clipped, clipped_lens), writers)
                with torch.no_grad():
                    fake_labels, fake_label_lens = self._random_labels(len(real))
                    random_z = torch.randn((len(real), 128), device=self.device)
                    random_images = self._generate(random_z, fake_labels, fake_label_lens)
                    reference_z, _ = self._reference_latent(real, real_lens)
                    reference_images = self._generate(reference_z, fake_labels, fake_label_lens)
                    fake_cat = torch.cat((random_images, reference_images), dim=0)
                    fake_lens_cat = (fake_label_lens * opt.char_width).repeat(2)
                    fake_label_lens_cat = fake_label_lens.repeat(2)
                fake_disc_loss = F.relu(1 + self.models.D(
                    fake_cat, fake_lens_cat, fake_label_lens_cat)).mean()
                real_disc_loss = F.relu(1 - self.models.D(real, real_lens, real_label_lens)).mean()
                (real_ctc_loss + real_wid_loss + fake_disc_loss + real_disc_loss).backward()
                optimizers.D.step()

                meters.update("real_ctc_loss", real_ctc_loss.item())
                meters.update("real_wid_loss", real_wid_loss.item())
                meters.update("fake_disc_loss", fake_disc_loss.item())
                meters.update("real_disc_loss", real_disc_loss.item())

                if iteration % int(opt.training.num_critic_train) == 0:
                    optimizers.G.zero_grad(set_to_none=True)
                    set_requires_grad([self.models.D, self.models.R, self.models.W], False)
                    set_requires_grad([self.models.G, self.models.E], True)
                    fake_labels, fake_label_lens = self._random_labels(len(real))
                    fake_lens = fake_label_lens * opt.char_width
                    random_z = torch.randn((len(real), 128), device=self.device)
                    random_images = self._generate(random_z, fake_labels, fake_label_lens)
                    reference_z, (_, mu, logvar) = self._reference_latent(real, real_lens)
                    reference_images = self._generate(reference_z, fake_labels, fake_label_lens)
                    fake_cat = torch.cat((random_images, reference_images), dim=0)
                    labels_cat = fake_labels.repeat(2, 1)
                    label_lens_cat = fake_label_lens.repeat(2)
                    image_lens_cat = fake_lens.repeat(2)

                    adv_loss = -self.models.D(fake_cat, image_lens_cat, label_lens_cat).mean()
                    fake_ctc = self.models.R(fake_cat)
                    fake_ctc_loss = self.ctc_loss(
                        fake_ctc, labels_cat, image_lens_cat // 8, label_lens_cat)
                    fake_wid_logits = self.models.W(reference_images, fake_lens)
                    fake_wid_loss = self.classify_loss(fake_wid_logits, writers)
                    kld = kl_loss(mu, logvar)

                    grad_adv = torch.autograd.grad(
                        adv_loss, fake_cat, create_graph=False, retain_graph=True)[0]
                    grad_ctc = torch.autograd.grad(
                        fake_ctc_loss, fake_ctc, create_graph=False, retain_graph=True)[0]
                    grad_wid = torch.autograd.grad(
                        fake_wid_loss, fake_wid_logits, create_graph=False, retain_graph=True)[0]
                    std_adv = grad_adv.std()
                    gp_ctc = (std_adv / (grad_ctc.std() + 1e-8)).detach().add(1).clamp_max(100)
                    gp_wid = (std_adv / (grad_wid.std() + 1e-8)).detach().add(1).clamp_max(10)

                    if self.style_reconstruction:
                        reconstructed = self.models.E(
                            random_images, fake_lens, self.models.W.cnn_backbone)
                        info_loss = (reconstructed - random_z[:, 32:].detach()).abs().mean()
                        grad_info = torch.autograd.grad(
                            info_loss, random_images, create_graph=False, retain_graph=True)[0]
                        gp_info = (std_adv / (grad_info.std() + 1e-8)).detach().add(1)
                    else:
                        info_loss = adv_loss.new_zeros(())
                        gp_info = adv_loss.new_zeros(())

                    effective_supcon_weight = (
                        supcon_weight_at_step(
                            iteration + 1, self.supcon_weight,
                            self.supcon_start_step, self.supcon_ramp_steps)
                        if self.supcon_enabled else 0.0)
                    supcon_loss = optional_supcon_loss(
                        effective_supcon_weight, adv_loss,
                        lambda: self._supcon_loss(
                            real, real_lens, writers, fake_labels, fake_label_lens))

                    generator_loss = (2 * adv_loss + gp_ctc * fake_ctc_loss
                                      + gp_wid * fake_wid_loss + opt.training.lambda_kl * kld
                                      + effective_supcon_weight * supcon_loss)
                    if self.style_reconstruction:
                        generator_loss = generator_loss + gp_info * info_loss
                    generator_loss.backward()
                    optimizers.G.step()
                    for key, value in (("adv_loss", adv_loss), ("fake_ctc_loss", fake_ctc_loss),
                                       ("fake_wid_loss", fake_wid_loss), ("kl_loss", kld),
                                       ("info_loss", info_loss), ("gp_ctc", gp_ctc),
                                       ("gp_wid", gp_wid), ("gp_info", gp_info),
                                       ("supcon_loss", supcon_loss)):
                        meters.update(key, float(value.detach()))
                    meters.update("supcon_weight", effective_supcon_weight)

                if iteration % int(opt.training.print_iter_val) == 0:
                    values = meters.eval_all()
                    self.print(f"[{epoch:03d}/{int(opt.training.epochs):03d}] "
                               f"[{batch_index:04d}/{len(loader):04d}] "
                               + " ".join(f"{key}={value:.4f}" for key, value in values.items()))
                    for key, value in values.items():
                        self.writer.add_scalar(f"loss/{key}", value, iteration)
                    meters.reset_all()
                global_step = iteration + 1
                stopped_by_time_limit = training_time_limit_reached(
                    started_at, self.max_hours)
                should_preview = (self.preview_every_steps > 0
                                  and global_step % self.preview_every_steps == 0)
                if stopped_by_time_limit or (max_batches and batch_index + 1 >= max_batches):
                    should_preview = True
                if should_preview:
                    preview_path = self.save_training_preview(batch, epoch, global_step)
                    self.print(f"Saved preview: {preview_path}")
                iteration += 1
                if stopped_by_time_limit:
                    elapsed_hours = (time.monotonic() - started_at) / 3600.0
                    self.print(
                        f"Training time limit reached after {elapsed_hours:.2f} hours "
                        f"at epoch={epoch:03d}, batch={batch_index + 1:04d}, "
                        f"global_step={global_step:08d}; saving last.pth")
                    break
                if max_batches and batch_index + 1 >= max_batches:
                    break

            self.save("last", epoch)
            cadence = int(opt.training.save_every_epochs)
            epoch_completed = batch_index + 1 >= len(loader)
            if cadence > 0 and epoch % cadence == 0 and epoch_completed:
                self.save(f"epoch_{epoch:03d}", epoch)
            if epoch_completed:
                for scheduler in schedulers:
                    scheduler.step(epoch)
            if max_batches or stopped_by_time_limit:
                break
        self.writer.close()
        return self.checkpoint_path("last")
