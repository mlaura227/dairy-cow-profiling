"""Közös autoencoder modellek és tanítási segédfüggvények."""

import copy
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    latent_dim: int = 8
    hidden_dim: int = 32
    batch_size: int = 512
    learning_rate: float = 1e-3
    max_epochs: int = 20
    patience: int = 4
    min_delta: float = 1e-4
    huber_beta: float = 1.0
    gradient_clip: float = 1.0


def set_seed(seed):
    # A véletlen műveletek reprodukálhatósága azonos környezetben
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class DenseAutoencoder(nn.Module):
    def __init__(self, window_days, n_features, latent_dim=8, hidden_dim=32):
        super().__init__()
        self.window_days = window_days
        self.n_features = n_features
        input_dim = window_days * n_features
        self.encoder = nn.Sequential(
            nn.Flatten(), nn.Linear(input_dim, 2 * hidden_dim), nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim), nn.ReLU(),
            nn.Linear(2 * hidden_dim, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstruction = self.decoder(latent).reshape(-1, self.window_days, self.n_features)
        return reconstruction, latent


class LSTMAutoencoder(nn.Module):
    def __init__(self, window_days, n_features, latent_dim=8, hidden_dim=32, input_features=None):
        super().__init__()
        self.window_days = window_days
        inner_dim = hidden_dim // 2
        self.encoder1 = nn.LSTM(input_features if input_features is not None else n_features, hidden_dim, batch_first=True)
        self.encoder2 = nn.LSTM(hidden_dim, inner_dim, batch_first=True)
        self.to_latent = nn.Linear(inner_dim, latent_dim)
        self.decoder1 = nn.LSTM(latent_dim, inner_dim, batch_first=True)
        self.decoder2 = nn.LSTM(inner_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, n_features)

    def encode(self, x):
        sequence, _ = self.encoder1(x)
        _, (hidden, _) = self.encoder2(sequence)
        return self.to_latent(hidden[-1])

    def forward(self, x):
        latent = self.encode(x)
        # A látens vektor minden időlépéshez ugyanaz, nincs teacher forcing
        repeated = latent.unsqueeze(1).expand(-1, self.window_days, -1).contiguous()
        sequence, _ = self.decoder1(repeated)
        sequence, _ = self.decoder2(sequence)
        return self.output(sequence), latent


def make_model(architecture, window_days, n_features, config):
    if architecture == "hybrid_lstm":
        return LSTMAutoencoder(window_days, n_features, config.latent_dim,
                               config.hidden_dim, input_features=2 * n_features)
    classes = {"dense": DenseAutoencoder, "lstm": LSTMAutoencoder}
    return classes[architecture](window_days, n_features, config.latent_dim, config.hidden_dim)


def make_loader(arrays, representation, batch_size, shuffle=False, seed=42):
    # A közös populációs skála a cél, a bemenet normalizációja modellenként eltérhet
    if representation == "hybrid":
        # A két reprezentáció összefűzése az aktuális tömbökből (perturbáció esetén is)
        inputs = np.concatenate([arrays["population"], arrays["individual"]], axis=-1)
    else:
        inputs = arrays[representation]
    dataset = TensorDataset(*[torch.as_tensor(value, dtype=torch.float32)
                              for value in [inputs, arrays["population"], arrays["center"], arrays["scale"]]])
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=generator, num_workers=0)


def to_common_scale(reconstruction, center, scale, representation, train_mean, train_scale):
    # Az egyedi rekonstrukció visszavetítése a közös training skálára
    if representation in {"population", "hybrid"}:
        return reconstruction
    if representation != "individual":
        raise ValueError(f"Unknown representation: {representation}")
    return (reconstruction * scale + center - train_mean) / train_scale


@torch.no_grad()
def predict(model, arrays, representation, config, device, train_mean, train_scale):
    model.eval()
    reconstructions, embeddings = [], []
    for batch in make_loader(arrays, representation, config.batch_size):
        x, _, center, scale = [value.to(device) for value in batch]
        reconstruction, latent = model(x)
        common = to_common_scale(reconstruction, center, scale, representation,
                                 train_mean, train_scale)
        reconstructions.append(common.cpu().numpy())
        embeddings.append(latent.cpu().numpy())
    return np.concatenate(reconstructions), np.concatenate(embeddings)


def fit_autoencoder(architecture, representation, train, validation, config,
                    device, train_mean, train_scale, verbose=True):
    set_seed(config.seed)
    window_days, n_features = train["population"].shape[1:]
    model = make_model(architecture, window_days, n_features, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.SmoothL1Loss(beta=config.huber_beta)
    train_loader = make_loader(train, representation, config.batch_size, True, config.seed)
    val_loader = make_loader(validation, representation, config.batch_size)
    best_metric, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        train_loss, train_mae, train_count = 0.0, 0.0, 0
        for batch in train_loader:
            x, target, center, scale = [value.to(device) for value in batch]
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _ = model(x)
            common = to_common_scale(reconstruction, center, scale, representation,
                                     train_mean, train_scale)
            loss = loss_fn(common, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            train_loss += loss.item() * len(x)
            train_mae += (common.detach() - target).abs().mean().item() * len(x)
            train_count += len(x)

        # A legjobb checkpoint kiválasztása csak validációs MAE alapján
        model.eval()
        val_loss, val_mae, val_count = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                x, target, center, scale = [value.to(device) for value in batch]
                reconstruction, _ = model(x)
                common = to_common_scale(reconstruction, center, scale, representation,
                                         train_mean, train_scale)
                val_loss += loss_fn(common, target).item() * len(x)
                val_mae += (common - target).abs().mean().item() * len(x)
                val_count += len(x)
        val_metric = val_mae / val_count
        if not np.isfinite(val_metric):
            raise FloatingPointError("Non-finite validation MAE.")
        history.append({"epoch": epoch, "train_huber": train_loss / train_count,
                        "validation_huber": val_loss / val_count,
                        "train_mae_online": train_mae / train_count,
                        "validation_mae": val_metric})
        if verbose:
            print(f"Epoch {epoch:02d} | train Huber: {train_loss/train_count:.5f} | val MAE: {val_metric:.5f}", flush=True)
        if val_metric < best_metric - config.min_delta:
            best_metric, best_epoch, stale = val_metric, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, time.perf_counter() - started


def reconstruction_metrics(target, reconstruction):
    # Az ablak végi score ugyanarra a napra vonatkozik, mint a történeti referencia score-ja
    error = reconstruction.astype(np.float64) - target.astype(np.float64)
    last_error = error[:, -1, :]
    scores = np.sqrt(np.mean(last_error ** 2, axis=1))
    return {"window_mae": float(np.abs(error).mean()),
            "window_rmse": float(np.sqrt(np.mean(error ** 2))),
            "last_day_mae": float(np.abs(last_error).mean()),
            "last_day_rmse": float(np.sqrt(np.mean(last_error ** 2)))}, scores, last_error
