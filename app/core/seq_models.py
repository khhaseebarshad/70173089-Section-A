"""Pool C models (C1 translation, C2 summarisation, C3 captioning) for the AI-101 Model Studio.

The nn.Module classes below are copied from the task notebooks with the SAME attribute names, so the
state_dicts saved by each notebook's last cell load with strict=True. Decoding mirrors the notebooks.
No Streamlit code in this module.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAD, UNK, BOS, EOS = 0, 1, 2, 3            # SentencePiece ids used in C1/C2


def _load(path: Path) -> dict:
    return torch.load(path, map_location=DEV, weights_only=False)


# =============================================================================== C1 — EN → UR
class Encoder(nn.Module):
    def __init__(self, V, E, H, drop):
        super().__init__()
        self.emb = nn.Embedding(V, E, padding_idx=PAD)
        self.rnn = nn.GRU(E, H, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * H, H)
        self.drop = nn.Dropout(drop)

    def forward(self, src, lens):
        x = self.drop(self.emb(src))
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, h = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h0 = torch.tanh(self.bridge(torch.cat([h[0], h[1]], dim=-1)))
        return out, h0


class BahdanauAttention(nn.Module):
    def __init__(self, H, A):
        super().__init__()
        self.W_enc = nn.Linear(2 * H, A, bias=False); self.W_dec = nn.Linear(H, A); self.v = nn.Linear(A, 1, bias=False)

    def keys(self, enc_out):
        return self.W_enc(enc_out)

    def forward(self, keys, enc_out, h, mask):
        e = self.v(torch.tanh(keys + self.W_dec(h).unsqueeze(1))).squeeze(-1)
        e = e.masked_fill(~mask, -1e4)
        a = torch.softmax(e, dim=-1)
        return torch.bmm(a.unsqueeze(1), enc_out).squeeze(1), a


class Decoder(nn.Module):
    def __init__(self, V, E, H, A, drop):
        super().__init__()
        self.emb = nn.Embedding(V, E, padding_idx=PAD)
        self.attn = BahdanauAttention(H, A)
        self.rnn = nn.GRUCell(E + 2 * H, H)
        self.out = nn.Linear(H + 2 * H + E, V)
        self.drop = nn.Dropout(drop)

    def step(self, y_prev, h, keys, enc_out, mask):
        e = self.drop(self.emb(y_prev))
        ctx, a = self.attn(keys, enc_out, h, mask)
        h = self.rnn(torch.cat([e, ctx], -1), h)
        logits = self.out(self.drop(torch.cat([h, ctx, e], -1)))
        return logits, h, a


class Seq2Seq(nn.Module):
    def __init__(self, V_src, V_tgt, E=256, H=512, A=256, drop=0.3):
        super().__init__()
        self.enc = Encoder(V_src, E, H, drop); self.dec = Decoder(V_tgt, E, H, A, drop)


class C1Translator:
    """Model 1 (trained BiGRU + Bahdanau) with the notebook's greedy and beam decoders."""

    def __init__(self, model_dir: str | Path):
        import sentencepiece as spm
        d = Path(model_dir)
        ck = _load(d / "c1_seq2seq.pt")
        cfg, V = ck["cfg"], ck["vocab"]
        self.meta = ck
        self.max_sub = ck.get("max_sub", 64)
        self.model = Seq2Seq(V, V, E=cfg["emb"], H=cfg["hidden"], A=cfg["attn"], drop=cfg["dropout"]).to(DEV)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        self.sp_en = spm.SentencePieceProcessor(model_file=str(d / "spm_en.model"))
        self.sp_ur = spm.SentencePieceProcessor(model_file=str(d / "spm_ur.model"))

    def _encode_src(self, sents):
        ids = [self.sp_en.encode(s)[:self.max_sub] + [EOS] for s in sents]
        S = torch.full((len(ids), max(map(len, ids))), PAD)
        for i, a in enumerate(ids):
            S[i, :len(a)] = torch.tensor(a)
        return S.to(DEV), torch.tensor([len(a) for a in ids])

    @torch.no_grad()
    def greedy(self, sent: str, max_len: int = 80):
        """Return (translation, src_pieces, tgt_pieces, attention[tgt, src])."""
        m = self.model
        src, lens = self._encode_src([sent])
        enc_out, h = m.enc(src, lens); mask = src != PAD; keys = m.dec.attn.keys(enc_out)
        y = torch.full((1,), BOS, device=DEV); seq, att = [], []
        for _ in range(max_len):
            lg, h, a = m.dec.step(y, h, keys, enc_out, mask)
            y = lg.argmax(-1); seq.append(int(y)); att.append(a[0].cpu())
            if int(y) == EOS:
                break
        ids = seq[:seq.index(EOS)] if EOS in seq else seq
        A = torch.stack(att).numpy()[:len(ids) + 1, :int(lens[0])]
        src_pieces = self.sp_en.encode(sent, out_type=str)[:self.max_sub] + ["</s>"]
        tgt_pieces = [self.sp_ur.id_to_piece(t) for t in ids] + ["</s>"]
        return self.sp_ur.decode(ids), src_pieces, tgt_pieces, A

    @torch.no_grad()
    def beam(self, sent: str, k: int = 4, max_len: int = 80, alpha: float = 0.7) -> str:
        m = self.model
        src, lens = self._encode_src([sent])
        enc_out, h = m.enc(src, lens); mask = src != PAD; keys = m.dec.attn.keys(enc_out)
        seqs = [[BOS]]; scores = torch.zeros(1, device=DEV); finished = []
        for _ in range(max_len):
            n = len(seqs)
            y = torch.tensor([s[-1] for s in seqs], device=DEV)
            lg, h_new, _ = m.dec.step(y, h, keys.expand(n, -1, -1), enc_out.expand(n, -1, -1), mask.expand(n, -1))
            total = (scores.unsqueeze(1) + torch.log_softmax(lg.float(), -1)).view(-1)
            top_s, top_i = total.topk(min(2 * k, total.numel()))
            new_seqs, new_scores, new_h = [], [], []
            for s_, i_ in zip(top_s.tolist(), top_i.tolist()):
                b, tokid = divmod(i_, lg.size(-1))
                cand = seqs[b] + [tokid]
                if tokid == EOS:
                    finished.append((s_ / (len(cand) - 1) ** alpha, cand))
                else:
                    new_seqs.append(cand); new_scores.append(s_); new_h.append(h_new[b])
                if len(new_seqs) == k:
                    break
            if len(finished) >= k or not new_seqs:
                break
            seqs, scores, h = new_seqs, torch.tensor(new_scores, device=DEV), torch.stack(new_h)
        if not finished:
            finished = [(sc / len(s) ** alpha, s) for sc, s in zip(scores.tolist(), seqs)]
        best = max(finished, key=lambda x: x[0])[1]
        return self.sp_ur.decode([t for t in best if t not in (BOS, EOS, PAD)])


class MarianTranslator:
    """Model 2 — pretrained Helsinki-NLP/opus-mt-en-ur (downloaded from Hugging Face on first use)."""
    NAME = "Helsinki-NLP/opus-mt-en-ur"

    def __init__(self, name: str = NAME):
        from transformers import MarianMTModel, MarianTokenizer
        self.tok = MarianTokenizer.from_pretrained(name)
        self.model = MarianMTModel.from_pretrained(name).to(DEV).eval()

    @torch.no_grad()
    def translate(self, sent: str, num_beams: int = 4) -> str:
        enc = self.tok([sent], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
        out = self.model.generate(**enc, num_beams=num_beams, max_new_tokens=128)
        return self.tok.batch_decode(out, skip_special_tokens=True)[0]


def load_c1(model_dir) -> C1Translator:
    return C1Translator(model_dir)


# =============================================================================== C2 — XSum
class C2Encoder(nn.Module):
    def __init__(self, emb, H, drop):
        super().__init__()
        self.emb = emb; self.rnn = nn.LSTM(emb.embedding_dim, H, batch_first=True, bidirectional=True)
        self.bridge_h = nn.Linear(2 * H, H); self.bridge_c = nn.Linear(2 * H, H); self.drop = nn.Dropout(drop)

    def forward(self, src, lens):
        x = self.drop(self.emb(src))
        out, (h, c) = self.rnn(nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False))
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=src.size(1))
        h0 = torch.tanh(self.bridge_h(torch.cat([h[0], h[1]], -1))); c0 = self.bridge_c(torch.cat([c[0], c[1]], -1))
        return out, (h0, c0)


class C2Attention(nn.Module):
    def __init__(self, H, A):
        super().__init__()
        self.W_enc = nn.Linear(2 * H, A, bias=False); self.W_dec = nn.Linear(H, A); self.v = nn.Linear(A, 1, bias=False)

    def keys(self, enc_out):
        return self.W_enc(enc_out)

    def forward(self, keys, enc_out, h, mask):
        e = self.v(torch.tanh(keys + self.W_dec(h).unsqueeze(1))).squeeze(-1).masked_fill(~mask, -1e4)
        a = torch.softmax(e, -1)
        return torch.bmm(a.unsqueeze(1), enc_out).squeeze(1), a


class C2Decoder(nn.Module):
    def __init__(self, emb, H, A, drop):
        super().__init__()
        E = emb.embedding_dim
        self.emb = emb; self.attn = C2Attention(H, A); self.cell = nn.LSTMCell(E + 2 * H, H)
        self.pre_out = nn.Linear(H + 2 * H, E); self.drop = nn.Dropout(drop)

    def step(self, y, state, keys, enc_out, mask):
        e = self.drop(self.emb(y)); h, c = state
        ctx, a = self.attn(keys, enc_out, h, mask)
        h, c = self.cell(torch.cat([e, ctx], -1), (h, c))
        o = torch.tanh(self.pre_out(self.drop(torch.cat([h, ctx], -1))))
        return o @ self.emb.weight.T, (h, c), a


class Summariser(nn.Module):
    def __init__(self, V, E=256, H=512, A=256, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(V, E, padding_idx=PAD)
        self.enc = C2Encoder(self.emb, H, drop); self.dec = C2Decoder(self.emb, H, A, drop)


def first_sentence(doc: str) -> str:
    """Lead-1 baseline, identical to the notebook."""
    line = doc.strip().split("\n")[0]
    return re.split(r"(?<=[.!?])\s+", line)[0]


class C2Summariser:
    """Model 1 (BiLSTM + attention) and, if present, Model 2 (fine-tuned bart-base / t5-small in models/c2_m2)."""

    def __init__(self, model_dir: str | Path):
        import sentencepiece as spm
        d = Path(model_dir)
        ck = _load(d / "c2_summariser.pt")
        self.meta = ck
        cfg = ck["cfg"]
        self.src_max, self.tgt_max = ck.get("src_max", 400), ck.get("tgt_max", 40)
        self.model = Summariser(ck["vocab"], E=cfg["emb"], H=cfg["hidden"], A=cfg["attn"], drop=cfg["dropout"]).to(DEV)
        self.model.load_state_dict(ck["state_dict"], strict=True)
        self.model.eval()
        self.sp = spm.SentencePieceProcessor(model_file=str(d / "c2_spm.model"))
        self.m2_dir = d / "c2_m2"
        self.m2 = self.tok2 = None
        self.prefix = ck.get("prefix", "")
        self.m2_src, self.m2_tgt = ck.get("m2_src", 512), ck.get("m2_tgt", 64)

    @property
    def has_m2(self) -> bool:
        return (self.m2_dir / "config.json").exists()

    def load_m2(self):
        if self.m2 is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self.tok2 = AutoTokenizer.from_pretrained(str(self.m2_dir))
            self.m2 = AutoModelForSeq2SeqLM.from_pretrained(str(self.m2_dir)).to(DEV).eval()
        return self.m2

    def _enc(self, doc):
        ids = self.sp.encode(doc.replace("\n", " "))[:self.src_max] or [UNK]
        return torch.tensor([ids], device=DEV), torch.tensor([len(ids)])

    @torch.no_grad()
    def m1_greedy(self, doc: str, max_len: int | None = None) -> str:
        m = self.model; max_len = max_len or self.tgt_max + 5
        src, lens = self._enc(doc); enc_out, st = m.enc(src, lens)
        mask = src != PAD; keys = m.dec.attn.keys(enc_out)
        y = torch.full((1,), BOS, device=DEV); seq = []
        for _ in range(max_len):
            lg, st, _ = m.dec.step(y, st, keys, enc_out, mask)
            y = lg.argmax(-1); seq.append(int(y))
            if int(y) == EOS:
                break
        seq = seq[:seq.index(EOS)] if EOS in seq else seq
        return self.sp.decode([t for t in seq if t != PAD])

    @torch.no_grad()
    def m1_beam(self, doc: str, k: int = 4, max_len: int | None = None, alpha: float = 0.8) -> str:
        m = self.model; max_len = max_len or self.tgt_max + 5
        src, lens = self._enc(doc); enc_out, (h, c) = m.enc(src, lens)
        mask = src != PAD; keys = m.dec.attn.keys(enc_out)
        seqs, scores, finished = [[BOS]], torch.zeros(1, device=DEV), []
        for _ in range(max_len):
            n = len(seqs); y = torch.tensor([s[-1] for s in seqs], device=DEV)
            lg, (h2, c2), _ = m.dec.step(y, (h, c), keys.expand(n, -1, -1), enc_out.expand(n, -1, -1), mask.expand(n, -1))
            total = (scores.unsqueeze(1) + torch.log_softmax(lg.float(), -1)).view(-1)
            ts, ti = total.topk(min(2 * k, total.numel())); keep_s, keep_q, keep_h, keep_c = [], [], [], []
            for s_, i_ in zip(ts.tolist(), ti.tolist()):
                b, tok = divmod(i_, lg.size(-1)); cand = seqs[b] + [tok]
                if tok == EOS:
                    finished.append((s_ / (len(cand) - 1) ** alpha, cand))
                else:
                    keep_q.append(cand); keep_s.append(s_); keep_h.append(h2[b]); keep_c.append(c2[b])
                if len(keep_q) == k:
                    break
            if len(finished) >= k or not keep_q:
                break
            seqs, scores, h, c = keep_q, torch.tensor(keep_s, device=DEV), torch.stack(keep_h), torch.stack(keep_c)
        if not finished:
            finished = [(sc / len(s) ** alpha, s) for sc, s in zip(scores.tolist(), seqs)]
        return self.sp.decode([t for t in max(finished, key=lambda x: x[0])[1] if t not in (BOS, EOS, PAD)])

    @torch.no_grad()
    def m2_generate(self, doc: str, num_beams: int = 4, max_new_tokens: int | None = None) -> str:
        m2 = self.load_m2()
        enc = self.tok2([self.prefix + doc], max_length=self.m2_src, truncation=True, padding=True,
                        return_tensors="pt").to(DEV)
        g = m2.generate(**enc, num_beams=num_beams, no_repeat_ngram_size=3,
                        max_new_tokens=max_new_tokens or self.m2_tgt, early_stopping=True)
        return self.tok2.batch_decode(g, skip_special_tokens=True)[0].strip()


def load_c2(model_dir) -> C2Summariser:
    return C2Summariser(model_dir)


# =============================================================================== C3 — Flickr8k
C3_PAD, C3_BOS, C3_EOS, C3_UNK = 0, 1, 2, 3        # itos = ["<pad>", "<start>", "<end>", "<unk>", ...]


class MergeCaptioner(nn.Module):
    """Model 1 — merge architecture: image vector merged with the LSTM state just before the softmax."""
    name = "Model 1 – merge (ResNet-50 vector + LSTM)"

    def __init__(self, V, E=256, H=256, drop=0.5):
        super().__init__()
        self.img = nn.Sequential(nn.Dropout(drop), nn.Linear(2048, H), nn.ReLU())
        self.emb = nn.Embedding(V, E, padding_idx=C3_PAD); self.drop = nn.Dropout(drop)
        self.lstm = nn.LSTMCell(E, H)
        self.head = nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, V))

    def prepare(self, vec, grid=None):                  # vec: (B, 2048)
        return self.img(vec)

    def init_state(self, ctx):
        z = torch.zeros(ctx.size(0), self.lstm.hidden_size, device=ctx.device); return (z, z.clone())

    def step(self, y, state, ctx):
        h, c = self.lstm(self.drop(self.emb(y)), state)
        return self.head(ctx + h), (h, c), None


class AttentionCaptioner(nn.Module):
    """Model 2 — Show, Attend and Tell: soft attention over the 7×7 ResNet-50 grid."""
    name = "Model 2 – Show-Attend-Tell (7×7 attention)"

    def __init__(self, V, E=256, H=512, A=256, drop=0.5, lam=1.0):
        super().__init__()
        self.lam = lam
        self.feat_proj = nn.Linear(2048, A); self.dec_proj = nn.Linear(H, A); self.v = nn.Linear(A, 1)
        self.init_h = nn.Linear(2048, H); self.init_c = nn.Linear(2048, H)
        self.gate = nn.Linear(H, 2048)
        self.emb = nn.Embedding(V, E, padding_idx=C3_PAD); self.drop = nn.Dropout(drop)
        self.lstm = nn.LSTMCell(E + 2048, H); self.out = nn.Linear(H, V)

    def prepare(self, vec, grid):                       # grid: (B, 49, 2048)
        f = grid.float()
        return torch.cat([f, self.feat_proj(f)], -1)

    def init_state(self, ctx):
        m = ctx[..., :2048].mean(1); return (torch.tanh(self.init_h(m)), torch.tanh(self.init_c(m)))

    def step(self, y, state, ctx):
        h, c = state
        f, keys = ctx[..., :2048], ctx[..., 2048:]
        e = self.v(torch.tanh(keys + self.dec_proj(h).unsqueeze(1))).squeeze(-1)
        a = torch.softmax(e, -1)
        ctx = torch.sigmoid(self.gate(h)) * (a.unsqueeze(-1) * f).sum(1)
        h, c = self.lstm(torch.cat([self.drop(self.emb(y)), ctx], -1), (h, c))
        return self.out(self.drop(h)), (h, c), a


class C3Captioner:
    """Frozen ResNet-50 encoder + both trained decoders, with greedy and beam decoding."""

    def __init__(self, model_dir: str | Path):
        import torchvision
        from torchvision import transforms
        ck = _load(Path(model_dir) / "c3_captioners.pt")
        self.meta = ck
        self.itos = ck["itos"]; self.max_len = ck.get("max_len", 30); V = len(self.itos)
        cfg = ck.get("cfg", {})
        c1, c2 = cfg.get("Model 1", {}), cfg.get("Model 2", {})
        self.merge = MergeCaptioner(V, E=c1.get("embedding", 256), H=c1.get("hidden", 256), drop=c1.get("dropout", 0.5)).to(DEV)
        self.attn = AttentionCaptioner(V, E=c2.get("embedding", 256), H=c2.get("hidden", 512), A=c2.get("attention", 256),
                                       drop=c2.get("dropout", 0.5), lam=c2.get("doubly_stochastic_lambda", 1.0)).to(DEV)
        self.merge.load_state_dict(ck["merge"], strict=True); self.attn.load_state_dict(ck["attn"], strict=True)
        self.merge.eval(); self.attn.eval()
        # downloads the ImageNet weights (~100 MB) on first use
        cnn = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        self.backbone = nn.Sequential(*list(cnn.children())[:-2]).to(DEV).eval()
        self.tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                      transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def features(self, pil_image):
        x = self.tf(pil_image.convert("RGB")).unsqueeze(0).to(DEV)
        f = self.backbone(x)                                  # (1, 2048, 7, 7)
        return f.mean((2, 3)), f.flatten(2).transpose(1, 2)   # vec (1, 2048), grid (1, 49, 2048)

    def _model(self, which: str):
        return self.merge if which == "merge" else self.attn

    def _words(self, ids):
        return [self.itos[t] for t in ids]

    @torch.no_grad()
    def greedy(self, feats, which: str = "merge"):
        """Return (list of words, attention array [steps, 49] or None)."""
        model = self._model(which); vec, grid = feats
        ctx = model.prepare(vec, grid); st = model.init_state(ctx)
        y = torch.full((1,), C3_BOS, device=DEV); out, alphas = [], []
        for _ in range(self.max_len):
            lg, st, a = model.step(y, st, ctx); y = lg.argmax(-1); out.append(int(y))
            if a is not None:
                alphas.append(a[0].cpu())
            if int(y) == C3_EOS:
                break
        ids = out[:out.index(C3_EOS)] if C3_EOS in out else out
        A = torch.stack(alphas).numpy()[:len(ids)] if alphas else None
        return self._words(ids), A

    @torch.no_grad()
    def beam(self, feats, which: str = "merge", k: int = 3, alpha: float = 0.7):
        model = self._model(which); vec, grid = feats
        ctx = model.prepare(vec, grid); (h, c) = model.init_state(ctx)
        seqs, scores, done = [[C3_BOS]], torch.zeros(1, device=DEV), []
        V = len(self.itos)
        for _ in range(self.max_len):
            n = len(seqs); y = torch.tensor([s[-1] for s in seqs], device=DEV)
            lg, (h2, c2), _ = model.step(y, (h, c), ctx.expand(n, *ctx.shape[1:]))
            tot = (scores.unsqueeze(1) + torch.log_softmax(lg, -1)).view(-1); ts, ti = tot.topk(min(2 * k, tot.numel()))
            ks, kq, kh, kc = [], [], [], []
            for s_, i_ in zip(ts.tolist(), ti.tolist()):
                b, tok = divmod(i_, V); cand = seqs[b] + [tok]
                if tok == C3_EOS:
                    done.append((s_ / (len(cand) - 1) ** alpha, cand))
                else:
                    kq.append(cand); ks.append(s_); kh.append(h2[b]); kc.append(c2[b])
                if len(kq) == k:
                    break
            if len(done) >= k or not kq:
                break
            seqs, scores, h, c = kq, torch.tensor(ks, device=DEV), torch.stack(kh), torch.stack(kc)
        if not done:
            done = [(sc / len(s) ** alpha, s) for sc, s in zip(scores.tolist(), seqs)]
        return [self.itos[t] for t in max(done, key=lambda x: x[0])[1][1:] if t != C3_EOS]


def load_c3(model_dir) -> C3Captioner:
    return C3Captioner(model_dir)


def results_metrics(meta: dict, match: str, keys: list[str]) -> dict:
    """Pick metrics from the 'results' records saved by a notebook (first row whose values contain `match`)."""
    for r in meta.get("results", []):
        if any(isinstance(v, str) and match.lower() in v.lower() for v in r.values()):
            return {k: float(r[k]) for k in keys if k in r and r[k] == r[k]}
    return {}
