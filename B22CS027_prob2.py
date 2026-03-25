import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# TOKENS
# =========================
PAD = "_"
START = "^"
END = "$"

# =========================
# LOAD DATA
# =========================
with open("TrainingNames.txt") as f:
    raw_names = [line.strip().lower() for line in f]

names = [START + n + END for n in raw_names]

chars = sorted(list(set("".join(names) + PAD)))
char2idx = {ch: i for i, ch in enumerate(chars)}
idx2char = {i: ch for ch, i in char2idx.items()}

vocab_size = len(chars)


def encode(text):
    return [char2idx[c] for c in text]


# =========================
# BATCH
# =========================
seq_len = 15
batch_size = 32


def get_batch():
    x_batch, y_batch = [], []

    while len(x_batch) < batch_size:
        name = random.choice(names)
        enc = encode(name)

        x = enc[:-1]
        y = enc[1:]

        if len(x) < seq_len:
            pad = [char2idx[PAD]] * (seq_len - len(x))
            x += pad
            y += pad
        else:
            x = x[:seq_len]
            y = y[:seq_len]

        x_batch.append(torch.tensor(x))
        y_batch.append(torch.tensor(y))

    return torch.stack(x_batch).to(device), torch.stack(y_batch).to(device)


# =========================
# RNN
# =========================
class RNN(nn.Module):
    def __init__(self, vocab, embed, hidden):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed)

        self.Wx = nn.Parameter(torch.randn(embed, hidden) * 0.1)
        self.Wh = nn.Parameter(torch.randn(hidden, hidden) * 0.1)
        self.bh = nn.Parameter(torch.zeros(hidden))

        self.Wy = nn.Parameter(torch.randn(hidden, vocab) * 0.1)
        self.by = nn.Parameter(torch.zeros(vocab))

        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.embed(x)
        batch, seq, _ = x.shape

        h = torch.zeros(batch, self.Wh.shape[0]).to(device)
        outputs = []

        for t in range(seq):
            h = torch.tanh(x[:, t] @ self.Wx + h @ self.Wh + self.bh)
            h = self.dropout(h)
            y = h @ self.Wy + self.by
            outputs.append(y.unsqueeze(1))

        return torch.cat(outputs, dim=1)


# =========================
# LSTM CELL
# =========================
class LSTMCell(nn.Module):
    def __init__(self, inp, hid):
        super().__init__()
        self.W = nn.Parameter(torch.randn(inp + hid, 4 * hid) * 0.1)
        self.b = nn.Parameter(torch.zeros(4 * hid))
        self.hid = hid

    def forward(self, x, h, c):
        combined = torch.cat([x, h], dim=1)
        gates = combined @ self.W + self.b

        i, f, o, g = gates.chunk(4, dim=1)

        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)

        c = f * c + i * g
        h = o * torch.tanh(c)

        return h, c


# =========================
# BLSTM
# =========================
class BLSTM(nn.Module):
    def __init__(self, vocab, embed, hidden):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed)

        self.f1 = LSTMCell(embed, hidden)
        self.f2 = LSTMCell(hidden, hidden)

        self.fc = nn.Linear(hidden, vocab)
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.embed(x)
        batch, seq, _ = x.shape

        h1 = torch.zeros(batch, self.f1.hid).to(device)
        c1 = torch.zeros_like(h1)
        h2 = torch.zeros(batch, self.f2.hid).to(device)
        c2 = torch.zeros_like(h2)

        out = []
        for t in range(seq):
            h1, c1 = self.f1(x[:, t], h1, c1)
            h2, c2 = self.f2(h1, h2, c2)
            out.append(h2.unsqueeze(1))

        out = torch.cat(out, dim=1)
        out = self.dropout(out)

        return self.fc(out)


# =========================
# ATTENTION
# =========================
class AttentionRNN(nn.Module):
    def __init__(self, vocab, embed, hidden):
        super().__init__()
        self.embed = nn.Embedding(vocab, embed)

        self.Wx = nn.Parameter(torch.randn(embed, hidden) * 0.1)
        self.Wh = nn.Parameter(torch.randn(hidden, hidden) * 0.1)

        self.fc = nn.Linear(hidden * 2, vocab)

    def forward(self, x):
        x = self.embed(x)
        batch, seq, _ = x.shape

        h = torch.zeros(batch, self.Wh.shape[0]).to(device)
        outputs = []

        for t in range(seq):
            h = torch.tanh(x[:, t] @ self.Wx + h @ self.Wh)
            outputs.append(h)

        outputs = torch.stack(outputs, dim=1)

        scores = torch.bmm(outputs, outputs.transpose(1, 2))
        mask = torch.tril(torch.ones(seq, seq)).to(device)
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights, outputs)

        return self.fc(torch.cat([outputs, context], dim=2))


# =========================
# GENERATION
# =========================
def generate(model, max_len=12, temp=0.8):
    model.eval()

    x = torch.tensor([[char2idx[START]]]).to(device)
    name = ""

    for _ in range(max_len):
        out = model(x)
        logits = out[0, -1] / temp

        # Prevent emitting control tokens as regular characters.
        logits[char2idx[START]] = -1e9
        logits[char2idx[PAD]] = -1e9
        if len(name) < 3:
            logits[char2idx[END]] = -1e9

        # Light repetition penalty.
        if len(name) > 0:
            logits[char2idx[name[-1]]] /= 1.2

        # Top-k filtering for more stable names.
        k = min(8, logits.numel())
        top_vals, top_idx = torch.topk(logits, k=k)
        filtered_logits = torch.full_like(logits, -1e9)
        filtered_logits[top_idx] = top_vals

        probs = F.softmax(filtered_logits, dim=0)

        idx = torch.multinomial(probs, 1).item()
        ch = idx2char[idx]

        if ch == END:
            break
        if ch == PAD:
            continue

        name += ch

        x = torch.cat([x, torch.tensor([[idx]]).to(device)], dim=1)

    return name


# =========================
# LOSS
# =========================
def cross_entropy_from_scratch(logits, targets, pad_idx):
    logits = logits.view(-1, logits.size(-1))
    targets = targets.view(-1)

    mask = targets != pad_idx
    logits = logits[mask]
    targets = targets[mask]

    log_probs = torch.log_softmax(logits, dim=1)
    return -log_probs[torch.arange(targets.numel(), device=logits.device), targets].mean()


def clip_gradients_from_scratch(params, max_norm=5.0, eps=1e-8):
    total_sq_norm = 0.0
    for p in params:
        if p.grad is not None:
            total_sq_norm += p.grad.pow(2).sum().item()

    total_norm = math.sqrt(total_sq_norm)
    scale = min(1.0, max_norm / (total_norm + eps))

    if scale < 1.0:
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)


def adam_step_from_scratch(params, m, v, step_idx, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    with torch.no_grad():
        for i, p in enumerate(params):
            if p.grad is None:
                continue

            g = p.grad
            m[i].mul_(beta1).add_(g, alpha=(1.0 - beta1))
            v[i].mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))

            m_hat = m[i] / (1.0 - beta1 ** step_idx)
            v_hat = v[i] / (1.0 - beta2 ** step_idx)

            p.addcdiv_(m_hat, torch.sqrt(v_hat) + eps, value=-lr)


# =========================
# TRAIN
# =========================
def train(model, epochs=2000, lr=0.002):
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    step_idx = 0

    for e in range(epochs):
        model.train()
        x, y = get_batch()

        out = model(x)
        loss = cross_entropy_from_scratch(out, y, char2idx[PAD])

        for p in params:
            if p.grad is not None:
                p.grad.zero_()

        loss.backward()

        clip_gradients_from_scratch(params, max_norm=5.0)

        step_idx += 1
        lr_t = lr * (0.7 ** (e // 700))
        adam_step_from_scratch(params, m, v, step_idx, lr_t)

        if e % 400 == 0:
            print(f"Epoch {e}, Loss: {loss.item():.4f}")

    return model


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def novelty(generated):
    train_set = set(n[1:-1] for n in names)
    return sum(1 for g in generated if g not in train_set) / len(generated)


def diversity(generated):
    return len(set(generated)) / len(generated)


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    embed, hidden = 64, 128

    models = {
        "RNN": RNN(vocab_size, embed, hidden),
        "BLSTM": BLSTM(vocab_size, embed, hidden),
        "Attention": AttentionRNN(vocab_size, embed, hidden),
    }

    results = {}

    for name, model in models.items():
        print(f"\nTraining {name}")
        print("Params:", count_params(model))

        model = train(model)

        gen = [generate(model) for _ in range(100)]

        print(f"\n{name} Samples:")
        for g in gen[:10]:
            print(g)

        gen = [g for g in gen if len(g) > 2]
        results[name] = (novelty(gen), diversity(gen))

    print("\n=== FINAL RESULTS ===")
    for k, (n, d) in results.items():
        print(f"{k}: Novelty={n:.2f}, Diversity={d:.2f}")