# LSTM seq2seq pour la prevision de la consommation electrique (DSTI - Time Series, Part 1)
# Encode une fenetre d'historique (168 pas = 7 jours) puis decode 96 pas futurs (1 jour)
# en utilisant les exogenes connues d'avance (temperature et termes de Fourier du jour cible).

import numpy as np
import torch
import torch.nn as nn


class Seq2SeqLSTM(nn.Module):
    def __init__(self, n_hist, n_fut, hidden=64):
        super().__init__()
        self.enc = nn.LSTM(n_hist, hidden, num_layers=2, batch_first=True)
        self.dec = nn.LSTM(n_fut + hidden, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_hist, x_fut):
        _, (h, c) = self.enc(x_hist)
        h = h.detach(); c = c.detach()
        # Concatene l'etat cache final de l'encodeur a chaque pas du decodeur
        h_last = h[-1].unsqueeze(1).expand(x_fut.size(0), x_fut.size(1), -1)
        inp = torch.cat([x_fut, h_last], dim=-1)
        out, _ = self.dec(inp, (h, c))
        return self.head(out).squeeze(-1)


def _make_windows(power, temp, fourier, hist_len, horizon, stride):
    """Echantillons : [i-hist_len, i) en entree, cibles aux indices i..i+horizon-1."""
    T = len(power)
    starts = np.arange(hist_len, T - horizon + 1, stride)
    n_in = 2 + fourier.shape[1]
    X, F, Y = [], [], []
    for t in starts:
        hist = np.column_stack([power[t - hist_len:t], temp[t - hist_len:t], fourier[t - hist_len:t]])
        fut = np.column_stack([temp[t:t + horizon], fourier[t:t + horizon]])
        X.append(hist); F.append(fut); Y.append(power[t:t + horizon])
    return (np.asarray(X, dtype=np.float32), np.asarray(F, dtype=np.float32),
            np.asarray(Y, dtype=np.float32))


def fit_predict_lstm(power, temp, fourier, temp_future, fourier_future,
                     hist_len=168, horizon=96, hidden=64, epochs=80, lr=1e-3,
                     batch=256, stride=8, seed=123, device="cpu"):
    """Entrainne la LSTM sur l'historique et prevision des `horizon` pas suivants.

    power/temp/fourier : historique d'entrainement (vecteur/matrice numpy).
    temp_future/fourier_future : exogenes connues pour les horizon pas a prevoir.
    Retourne un vecteur numpy de longueur `horizon` (echelle originale).
    """
    # R transmet tous les scalaires en float64 -> coercition explicite des entiers
    hist_len, horizon, hidden = int(hist_len), int(horizon), int(hidden)
    epochs, batch, stride = int(epochs), int(batch), int(stride)
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    dtype = torch.float32

    power_tr = np.asarray(power, dtype=np.float64)
    temp_tr = np.asarray(temp, dtype=np.float64)
    fourier_tr = np.asarray(fourier, dtype=np.float64)
    temp_future = np.asarray(temp_future, dtype=np.float64)
    fourier_future = np.asarray(fourier_future, dtype=np.float64)

    # Standardisation calculee UNIQUEMENT sur l'entrainement (pas de fuite)
    mu_s, sd_s = power_tr.mean(), power_tr.std()
    mu_t, sd_t = temp_tr.mean(), max(temp_tr.std(), 1e-8)
    mu_f, sd_f = fourier_tr.mean(axis=0), np.maximum(fourier_tr.std(axis=0), 1e-8)

    X, F, Y = _make_windows((power_tr - mu_s) / sd_s, (temp_tr - mu_t) / sd_t,
                            (fourier_tr - mu_f) / sd_f, hist_len, horizon, stride)
    # Entree du decodeur pour la prediction : les horizon pas futurs (exogenes connues)
    Tf = np.column_stack([(temp_future - mu_t) / sd_t, (fourier_future - mu_f) / sd_f])
    Fp = Tf.astype(np.float32)  # [horizon, n_fut]

    Xt = torch.from_numpy(X).to(dev, dtype)
    Ft = torch.from_numpy(F).to(dev, dtype)
    Yt = torch.from_numpy(Y).to(dev, dtype)

    ds = torch.utils.data.TensorDataset(Xt, Ft, Yt)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True)

    model = Seq2SeqLSTM(X.shape[2], F.shape[2], hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(epochs // 3, 1), gamma=0.5)
    lossf = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        for xb, fb, yb in dl:
            opt.zero_grad()
            loss = lossf(model(xb, fb), yb)
            loss.backward()
            opt.step()
        sched.step()

    # Fenetre d'encodage pour la prediction : les hist_len derniers points de l'historique
    hist_last = np.column_stack([
        ((power_tr - mu_s) / sd_s)[-hist_len:],
        ((temp_tr - mu_t) / sd_t)[-hist_len:],
        ((fourier_tr - mu_f) / sd_f)[-hist_len:],
    ]).astype(np.float32)[None]

    model.eval()
    with torch.no_grad():
        x_last = torch.from_numpy(hist_last).to(dev, dtype)
        f_pred = torch.from_numpy(Fp[None]).to(dev, dtype)
        pred = model(x_last, f_pred)[0].float().cpu().numpy()
    return pred * sd_s + mu_s
