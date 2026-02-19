import numpy as np
import heapq, collections, random, pickle, re
from math import sqrt, sin, pi
from typing import Optional, List, Dict, Any

# Optional cortex bridge (external)
try:
    from cortex_bridge import CortexBridge, CortexRequest, ProcessCortexBackend, HeuristicCortexBackend
except Exception:
    CortexBridge = None
    CortexRequest = None
    ProcessCortexBackend = None
    HeuristicCortexBackend = None

# ============================== utils ==============================
def _softsat(x, gain=1.0): return np.tanh(gain * x)
def _sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def _clip01(x): return np.clip(x, 0.0, 1.0)
def _nan_guard(arr, lo=-10.0, hi=10.0):
    np.nan_to_num(arr, copy=False, nan=0.0, posinf=hi, neginf=lo); np.clip(arr, lo, hi, out=arr); return arr
def _unit(v, eps=1e-8):
    n = np.linalg.norm(v) + eps
    return v / n
def _softmax(z, temp=1.0):
    z = np.asarray(z, float); z = z - np.max(z); ex = np.exp(z / max(1e-6, temp)); s = ex / (np.sum(ex) + 1e-8); return s
def _entropy(p, eps=1e-12):
    p = np.asarray(p, float); p = p / (p.sum() + eps); p = np.clip(p, eps, 1.0); return float(-(p * np.log(p)).sum())
def _layer_norm(x, eps=1e-5):
    mu = np.mean(x); sig = np.sqrt(np.var(x) + eps); return (x - mu) / sig
def _cosine(a, b, eps=1e-8):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.dot(a, b) / ((np.linalg.norm(a)+eps)*(np.linalg.norm(b)+eps)))
def _orthonormalize(M, beta=0.2, eps=1e-8):
    S = M.copy(); n = S.shape[0]
    for i in range(n):
        for j in range(i):
            proj = beta * float(np.dot(S[i], S[j])) * S[j]
            S[i] -= proj
        S[i] /= (np.linalg.norm(S[i]) + eps)
    return S

class _ZStats:
    def __init__(self): self.n=0; self.mu=0.0; self.m2=0.0
    def update(self, x): self.n+=1; d=x-self.mu; self.mu+=d/max(self.n,1); self.m2+=d*(x-self.mu)
    def z(self, x):
        if self.n < 10: return 0.0
        var = max(self.m2 / max(1, self.n - 1), 1e-6)
        return (x - self.mu) / np.sqrt(var)

# ======================= Priority Queue ============================
class PriorityQueue:
    def __init__(self): self.heap=[]; self.counter=0
    def push(self, priority, payload): heapq.heappush(self.heap, (-float(priority), self.counter, payload)); self.counter+=1
    def pop(self): return heapq.heappop(self.heap)[-1] if self.heap else None
    def top_priority(self): return -self.heap[0][0] if self.heap else -np.inf
    def __len__(self): return len(self.heap)

# ======================= Cortex proposals ============================
class CortexProposal:
    def __init__(self, vector, priority, confidence=0.0, salience=0.0, tokens=None, created_t=0, ttl=50):
        self.vector = np.asarray(vector, float).copy()
        self.priority = float(priority)
        self.confidence = float(confidence)
        self.salience = float(salience)
        self.tokens = tokens if tokens is not None else {}
        self.created_t = int(created_t)
        self.ttl = int(ttl)

    def expired(self, now_t: int) -> bool:
        return (now_t - self.created_t) > self.ttl


class CortexProposalQueue:
    def __init__(self, max_len=64, ttl=50):
        self.items = []
        self.max_len = int(max(1, max_len))
        self.ttl = int(max(1, ttl))
        self._counter = 0

    def __len__(self): return len(self.items)

    def prune(self, now_t: int):
        if not self.items:
            return
        self.items = [(p, c, item) for (p, c, item) in self.items if not item.expired(now_t)]

    def push(self, priority: float, proposal: CortexProposal):
        if proposal.ttl <= 0:
            proposal.ttl = self.ttl
        self.items.append((float(priority), self._counter, proposal))
        self._counter += 1
        if len(self.items) > self.max_len:
            # drop lowest priority item
            worst_idx = int(np.argmin([p for (p, _, __) in self.items]))
            self.items.pop(worst_idx)

    def pop_top_k(self, k=1, now_t=0):
        self.prune(now_t)
        if not self.items:
            return []
        k = int(max(1, k))
        # sort by priority desc, then older first
        self.items.sort(key=lambda x: (-x[0], x[1]))
        out = [item for (_, __, item) in self.items[:k]]
        self.items = self.items[k:]
        return out

# ======================= Low-rank with STP =========================
class LowRank:
    """ y = sign * (U_eff @ (V_eff.T @ x)); nonneg magnitudes (Dale), per-rank STP, spectral control. """
    def __init__(self, out_dim, in_dim, rank, scale=0.05, sign=+1.0, seed=None):
        rng = np.random.default_rng(seed)
        self.U = np.abs(rng.normal(0, scale, size=(out_dim, rank)))
        self.V = np.abs(rng.normal(0, scale, size=(in_dim, rank)))
        self.sign = float(np.sign(sign))
        self.F = np.ones(rank); self.D = np.ones(rank)
        self.alpha_f=0.05; self.alpha_d=0.10; self.u_f=0.02; self.u_d=0.05
        self.sigma_max = 1.6; self.pi_iters=2; self.target_row_norm=0.5
    def __call__(self, x):
        x = np.asarray(x, float)
        z = self.V.T @ x
        mag = np.abs(z)
        self.F += self.alpha_f*(1.0-self.F) + self.u_f*mag
        self.D += self.alpha_d*(1.0-self.D) - self.u_d*mag
        self.F = np.clip(self.F, 0.5, 3.0); self.D = np.clip(self.D, 0.2, 1.0)
        Ueff = self.U * self.F; Veff = self.V * self.D
        y = Ueff @ (Veff.T @ x)
        return self.sign * y
    def constrain(self): np.clip(self.U, 0.0, None, out=self.U); np.clip(self.V, 0.0, None, out=self.V)
    def synaptic_scale(self):
        rn = np.linalg.norm(self.U, axis=1, keepdims=True) + 1e-6
        self.U *= np.clip(self.target_row_norm / rn, 0.5, 2.0)
    def spectral_control(self):
        in_dim = self.V.shape[0]; v = np.random.normal(size=in_dim).astype(float)
        v /= (np.linalg.norm(v)+1e-8)
        for _ in range(self.pi_iters):
            y = self.U @ (self.V.T @ v); y /= (np.linalg.norm(y)+1e-8)
            v = self.V @ (self.U.T @ y); v /= (np.linalg.norm(v)+1e-8)
        y = self.U @ (self.V.T @ v); s = float(np.linalg.norm(y))
        if s > self.sigma_max: self.U *= self.sigma_max/(s+1e-8)

# ======================= LIF spiking population ====================
class LIFPopulation:
    """Discrete-time LIF with refractory, adaptation, and rate readout."""
    def __init__(self, N, tau_m=10.0, v_th=1.0, v_reset=0.0, ref_steps=2, rate_tau=20.0, adapt_tau=50.0, adapt_inc=0.2, noise=0.01, seed=None):
        self.N = int(N); rng = np.random.default_rng(seed)
        self.v = rng.normal(0, 0.02, size=self.N).astype(float)
        self.ref = np.zeros(self.N, dtype=int)
        self.a = np.zeros(self.N, float)       # adaptation current
        self.s = np.zeros(self.N, dtype=float) # spikes (0/1)
        self.rate = np.zeros(self.N, float)    # low-pass of spikes
        self.tau_m = float(tau_m); self.v_th=float(v_th); self.v_reset=float(v_reset)
        self.ref_steps = int(ref_steps)
        self.alpha_rate = 1.0/max(1.0, rate_tau)
        self.alpha_adapt = 1.0/max(1.0, adapt_tau)
        self.adapt_inc = float(adapt_inc)
        self.noise = float(noise)
        self.rng = rng
    def step(self, I):
        I = np.asarray(I, float)
        if I.shape[0] != self.N: I = np.resize(I, self.N)
        dv = (-self.v + I - self.a) / self.tau_m + self.noise*self.rng.normal(size=self.N)
        self.v += dv
        # apply refractory
        active = self.ref <= 0
        s = (self.v > self.v_th) & active
        self.s = s.astype(float)
        # reset spiked
        self.v[s] = self.v_reset
        # refractory update
        self.ref[active & s] = self.ref_steps
        self.ref[self.ref > 0] -= 1
        # adaptation
        self.a += self.alpha_adapt * (-self.a) + self.adapt_inc * self.s
        # rate readout
        self.rate = (1.0 - self.alpha_rate)*self.rate + self.alpha_rate*self.s
        return self.rate.copy()

# ======================= Multimodal Front-End =======================
class MultiModalEncoder:
    """Encode {'vision','audio','proprio','goal','vector','text','reward','done'} into target_dim."""
    def __init__(self, target_dim, rng=None, plastic=True):
        self.rng = np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.target_dim = int(target_dim)
        self.order = []; self.meta = {}
        self.last_power = {}; self.last_latents = {}
        self._ema_power = {}; self._gate_bias = {}
        self._ema_mean = {}; self._ema_var = {}
        self.plastic = bool(plastic)
        # open-world stability: fixed unknown-field bucket + reserved slots decided at init
        self.extra_raw_dim = 128
        self.extra_bucket_dim = int(max(4, min(14, self.target_dim // 6)))
        self.reserve_slots = int(max(0, min(6, self.target_dim // 14)))
        self._reserve_keys = []
        self._reserve_available = collections.deque()
        self._reserve_map = {}
        self._text_docs = 0
        self._text_df = collections.Counter()
        self._text_cache = {}
        self._text_stop = {
            "the", "a", "an", "to", "of", "in", "on", "at", "for", "and",
            "or", "is", "are", "be", "this", "that", "it", "as", "by",
        }
    def _stable_hash(self, s):
        h = 2166136261
        for ch in str(s):
            h = (h ^ ord(ch)) * 16777619
            h &= 0xFFFFFFFF
        return int(h)
    def _route_unknown_to_extra(self, acc, key, arr):
        if acc is None:
            return
        x = np.asarray(arr, float).ravel()
        if x.size <= 0:
            return
        n = int(min(64, x.size))
        for i in range(n):
            h = self._stable_hash(f"{key}:{i}")
            idx = int(h % self.extra_raw_dim)
            sgn = 1.0 if ((h >> 13) & 1) == 0 else -1.0
            acc[idx] += sgn * float(np.tanh(x[i]))
        hm = self._stable_hash(f"{key}:mean")
        acc[int(hm % self.extra_raw_dim)] += 0.25 * float(np.tanh(np.mean(x[:n])))
    def _token_vec(self, token, dim):
        key = (str(token), int(dim))
        v = self._text_cache.get(key)
        if v is not None:
            return v
        h = 2166136261
        for ch in str(token):
            h = (h ^ ord(ch)) * 16777619
            h &= 0xFFFFFFFF
        rng = np.random.default_rng(h)
        nnz = int(max(2, min(10, dim // 10)))
        idx = rng.integers(0, max(1, dim), size=nnz)
        sgn = rng.choice(np.array([-1.0, 1.0], float), size=nnz)
        v = np.zeros(dim, float)
        np.add.at(v, idx, sgn)
        v = v / (np.linalg.norm(v) + 1e-6)
        if len(self._text_cache) > 8192:
            self._text_cache.clear()
        self._text_cache[key] = v
        return v
    def _text_to_vec(self, s, dim=96):
        arr = np.zeros(dim, float)
        if not s:
            return arr
        txt = str(s).strip().lower()
        if not txt:
            return arr
        toks = re.findall(r"[a-z0-9']+", txt)
        if not toks:
            toks = list(txt)
        uniq = set(toks)
        self._text_docs += 1
        for tok in uniq:
            self._text_df[tok] += 1
        tf = collections.Counter(toks)
        for tok, cnt in tf.items():
            if tok in self._text_stop:
                continue
            df = float(max(1, self._text_df.get(tok, 1)))
            idf = np.log((1.0 + self._text_docs) / (1.0 + df)) + 1.0
            w = (1.0 + np.log1p(float(cnt))) * idf
            arr += w * self._token_vec(tok, dim)
        for i in range(max(0, len(toks) - 1)):
            bg = toks[i] + "_" + toks[i + 1]
            arr += 0.35 * self._token_vec(bg, dim)
        for i in range(max(0, len(txt) - 2)):
            tri = txt[i:i + 3]
            h = 2166136261
            for ch in tri:
                h = (h ^ ord(ch)) * 16777619
                h &= 0xFFFFFFFF
            arr[h % dim] += 0.08
            arr[(h >> 10) % dim] -= 0.04
        if "?" in txt:
            arr[0 % dim] += 0.6
        if "!" in txt:
            arr[1 % dim] += 0.5
        if any(ch.isdigit() for ch in txt):
            arr[2 % dim] += 0.4
        return np.tanh(arr / (np.linalg.norm(arr) + 1e-6))
    def _alloc_dims_safe(self, keys, raws, target):
        if target<=0: return [], {}
        if target < len(keys): keys = sorted(keys, key=lambda k: len(raws[k]), reverse=True)[:target]
        weights = np.array([max(1,len(raws[k])) for k in keys], float)
        weights/=weights.sum()
        raw_assign = weights*target; floors = np.maximum(np.floor(raw_assign).astype(int),1)
        remain = target - int(floors.sum())
        order = np.argsort(-(raw_assign - floors))
        i=0
        while remain>0 and i<len(keys): floors[order[i]]+=1; remain-=1; i+=1
        if remain<0:
            i=len(keys)-1
            while remain<0 and i>=0:
                idx=order[i]
                if floors[idx]>1: floors[idx]-=1; remain+=1
                i-=1
        return keys, {k:int(d) for k,d in zip(keys,floors)}
    def _init_if_needed(self, raws):
        if self.order:
            return
        base_keys = sorted([k for k in raws.keys() if k not in ('extra',)])
        reserve = int(min(self.reserve_slots, max(0, self.target_dim - len(base_keys) - 1)))
        extra_d = int(min(self.extra_bucket_dim, max(1, self.target_dim - len(base_keys) - reserve)))
        base_target = int(max(0, self.target_dim - extra_d - reserve))
        core_keys, core_dims = self._alloc_dims_safe(base_keys, raws, base_target)
        used = int(sum(core_dims.values()) + extra_d + reserve)
        if used < self.target_dim:
            extra_d += int(self.target_dim - used)
        elif used > self.target_dim:
            shrink = int(used - self.target_dim)
            extra_d = max(1, extra_d - shrink)
        self.order = list(core_keys) + ['extra']
        for k in core_keys:
            raw_dim = len(raws[k]); d = max(1, int(core_dims[k]))
            self.meta[k]={'W':self.rng.normal(0,0.15,size=(d,raw_dim)),'d':d,'raw':raw_dim}
            self._ema_power[k]=0.0; self._gate_bias[k]=0.0; self._ema_mean[k]=0.0; self._ema_var[k]=1.0
        self.meta['extra']={'W':self.rng.normal(0,0.15,size=(int(extra_d), self.extra_raw_dim)),
                            'd':int(extra_d),'raw':int(self.extra_raw_dim)}
        self._ema_power['extra']=0.0; self._gate_bias['extra']=0.0; self._ema_mean['extra']=0.0; self._ema_var['extra']=1.0
        self._reserve_keys=[]; self._reserve_available=collections.deque(); self._reserve_map={}
        for i in range(int(reserve)):
            rk=f'__reserve_{i}'
            self._reserve_keys.append(rk); self._reserve_available.append(rk); self.order.append(rk)
            self.meta[rk]={'W':self.rng.normal(0,0.15,size=(1,1)),'d':1,'raw':1}
            self._ema_power[rk]=0.0; self._gate_bias[rk]=0.0; self._ema_mean[rk]=0.0; self._ema_var[rk]=1.0
    def _ingest_new_keys(self, raws):
        if not raws or not self.order:
            return
        for k in list(raws.keys()):
            if k in self.order or k in ('extra',):
                continue
            if k in self._reserve_map:
                slot=self._reserve_map[k]
                if slot in self.order:
                    raws[slot]=raws[k]
                continue
            if self._reserve_available:
                slot=self._reserve_available.popleft()
                self._reserve_map[k]=slot
                raws[slot]=raws[k]
    def _oja(self,W,z,x,eta=5e-5):
        if not self.plastic: return W
        W += eta*(np.outer(z,x) - (np.outer(z,z) @ W)); _nan_guard(W,-0.8,0.8); return W
    def _whiten(self,k,v,alpha=0.01):
        mu=self._ema_mean[k]; var=self._ema_var[k]
        mu=(1-alpha)*mu+alpha*float(np.mean(v)); var=(1-alpha)*var+alpha*float(np.var(v)+1e-6)
        self._ema_mean[k]=mu; self._ema_var[k]=var
        return (v-mu)/np.sqrt(var+1e-6)
    def encode(self, obs: dict)->np.ndarray:
        raws={}
        if 'vision' in obs and obs['vision'] is not None: raws['vision']=np.asarray(obs['vision'],float).ravel()
        if 'audio'  in obs and obs['audio']  is not None: raws['audio']=np.asarray(obs['audio'],float).ravel()
        if 'proprio'in obs and obs['proprio']is not None: raws['proprio']=np.asarray(obs['proprio'],float).ravel()
        if 'goal'   in obs and obs['goal']   is not None: raws['goal']=np.asarray(obs['goal'],float).ravel()
        if 'vector' in obs and obs['vector'] is not None: raws['vector']=np.asarray(obs['vector'],float).ravel()
        if 'text'   in obs and isinstance(obs['text'],str): raws['text']=self._text_to_vec(obs['text'],96)
        extra_vec=np.zeros(self.extra_raw_dim,float)
        if isinstance(obs,dict):
            # Control/meta keys are handled elsewhere; keep reserve slots for truly new sensors.
            known={
                'vision','audio','proprio','goal','vector','text','reward','done','x',
                'task_id','instruction','teacher_action','teacher_confidence',
                'demonstration_action','expert_action','n_actions','action_mask','body',
            }
            for k,v in obs.items():
                if k in known or v is None:
                    continue
                if isinstance(v,str):
                    if k in self._reserve_map:
                        raws[self._reserve_map[k]]=self._text_to_vec(v, 16)
                    elif self._reserve_available:
                        slot=self._reserve_available.popleft(); self._reserve_map[k]=slot
                        raws[slot]=self._text_to_vec(v,16)
                    else:
                        self._route_unknown_to_extra(extra_vec, k, self._text_to_vec(v, 32))
                elif isinstance(v,(int,float,bool,np.number)):
                    if k in self._reserve_map:
                        raws[self._reserve_map[k]]=np.array([float(v)],float)
                    elif self._reserve_available:
                        slot=self._reserve_available.popleft(); self._reserve_map[k]=slot
                        raws[slot]=np.array([float(v)],float)
                    else:
                        self._route_unknown_to_extra(extra_vec, k, np.array([float(v)],float))
                elif isinstance(v,dict):
                    vals=[]
                    for vv in v.values():
                        if isinstance(vv,(int,float,bool,np.number)):
                            vals.append(float(vv))
                    arr=np.asarray(vals,float) if vals else np.zeros(0,float)
                    if arr.size > 0:
                        if k in self._reserve_map:
                            raws[self._reserve_map[k]]=arr
                        elif self._reserve_available:
                            slot=self._reserve_available.popleft(); self._reserve_map[k]=slot
                            raws[slot]=arr
                        else:
                            self._route_unknown_to_extra(extra_vec, k, arr)
                else:
                    try:
                        arr=np.asarray(v,float).ravel()
                    except Exception:
                        arr=np.zeros(0,float)
                    if arr.size > 0:
                        if k in self._reserve_map:
                            raws[self._reserve_map[k]]=arr[:64]
                        elif self._reserve_available:
                            slot=self._reserve_available.popleft(); self._reserve_map[k]=slot
                            raws[slot]=arr[:64]
                        else:
                            self._route_unknown_to_extra(extra_vec, k, arr[:64])
        raws['extra']=np.tanh(extra_vec)
        ctrl=[]
        if 'reward' in obs and obs['reward'] is not None: ctrl.append(float(obs['reward']))
        if 'done'   in obs and obs['done']   is not None: ctrl.append(1.0 if bool(obs['done']) else 0.0)
        if ctrl: raws['ctrl']=np.asarray(ctrl,float)
        if not raws and 'x' in obs:
            x=np.asarray(obs['x'],float).ravel()
            if x.size==self.target_dim: return x
            if x.size> self.target_dim: return x[:self.target_dim]
            out=np.zeros(self.target_dim,float); out[:x.size]=x; return out
        if not raws: return np.zeros(self.target_dim,float)
        self._init_if_needed(raws)
        self._ingest_new_keys(raws)
        # raw-dim change
        for k,v in raws.items():
            meta=self.meta.get(k)
            if (k in self.order) and meta and (k != 'extra') and meta['raw']!=len(v):
                d=meta['d']; self.meta[k]={'W':self.rng.normal(0,0.15,size=(d,len(v))),'d':d,'raw':len(v)}
        parts=[]; self.last_power.clear(); self.last_latents.clear()
        for k in self.order:
            d=self.meta[k]['d']
            if k not in raws:
                parts.append(np.zeros(d,float)); self.last_power[k]=0.0; self.last_latents[k]=np.zeros(d,float); continue
            W=self.meta[k]['W']; xk=self._whiten(k,raws[k]); z=np.tanh(W@xk); power=float(np.linalg.norm(z))
            self._ema_power[k]=0.98*self._ema_power[k]+0.02*power
            gate=_sigmoid(2.0*(power-(self._ema_power[k]+self._gate_bias[k])))
            zn=z/(np.linalg.norm(z)+1e-6); z_g=gate*zn
            self.meta[k]['W']=self._oja(W,z,xk)
            parts.append(z_g); self.last_power[k]=power; self.last_latents[k]=z_g.copy()
        out=np.concatenate(parts) if parts else np.zeros(self.target_dim,float)
        out=_layer_norm(out); _nan_guard(out,-5,5); return out

# ============================ Cross-Modal Binding ====================
class BindingPool:
    """Factorized bilinear tokens for pairs of modality latents across a short window."""
    def __init__(self, slot_dim=32, window=4, rng=None):
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.slot_dim=int(slot_dim); self.window=int(max(1,window))
        self.buffers={}; self.proj={}
    def _ensure(self, mod, d):
        if mod not in self.proj or self.proj[mod].shape[1]!=d:
            self.proj[mod]=self.rng.normal(0,0.12,size=(self.slot_dim,d))
    def update_buffers(self, latents:dict):
        for k,v in latents.items():
            v=np.asarray(v,float).ravel(); self._ensure(k,v.size)
            if k not in self.buffers: self.buffers[k]=collections.deque(maxlen=self.window)
            self.buffers[k].append(v.copy())
    def tokens(self, latents:dict):
        if not latents: return np.zeros((0,self.slot_dim),float)
        self.update_buffers(latents)
        avg={}
        for k,buf in self.buffers.items():
            if len(buf)==0: continue
            A=np.stack(list(buf),axis=0); avg[k]=np.mean(A,axis=0)
        mods=sorted(avg.keys()); toks=[]
        for i in range(len(mods)):
            for j in range(i+1,len(mods)):
                a,b=mods[i],mods[j]
                fa=np.tanh(self.proj[a]@avg[a]); fb=np.tanh(self.proj[b]@avg[b])
                toks.append(np.tanh(fa*fb))
        if not toks: return np.zeros((0,self.slot_dim),float)
        return np.stack(toks,axis=0)

# ============================ Slot Binder ============================
class SlotBinder:
    """Slot attention with orthogonalization to prevent collapse."""
    def __init__(self, in_dim, slot_dim=32, n_slots=4, n_tokens=8, iters=3, rng=None, temp=0.6, ortho_beta=0.2):
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.in_dim=int(in_dim); self.slot_dim=int(slot_dim)
        self.n_slots=int(n_slots); self.n_tokens=int(max(2,n_tokens)); self.iters=int(max(1,iters))
        self.temp=float(max(0.2,temp)); self.ortho_beta=float(max(0.0,min(1.0,ortho_beta)))
        self.W_in=self.rng.normal(0,0.12,size=(self.slot_dim,self.in_dim))
        self.W_tok=self.rng.normal(0,0.10,size=(self.n_tokens*self.slot_dim,self.in_dim))
        self.keys=_unit(self.rng.normal(0,1.0,size=(self.n_slots,self.slot_dim)))
        self.slots=_unit(self.rng.normal(0,1.0,size=(self.n_slots,self.slot_dim)))
        self._prev_slots=self.slots.copy()
        self.last_att_mass=np.zeros(self.n_slots,float); self.last_novelty=np.zeros(self.n_slots,float)
        self.last_cosine_matrix=np.eye(self.n_slots)
    def _tokens(self,x):
        return np.tanh(self.W_tok@x).reshape(self.n_tokens,self.slot_dim)
    def bind(self,x,extra_tokens:np.ndarray=None):
        f=np.tanh(self.W_in@x); toks=self._tokens(x)
        if extra_tokens is not None and extra_tokens.size>0: toks=np.vstack([toks,f[None,:],extra_tokens])
        else: toks=np.vstack([toks,f[None,:]])
        slots=self.slots.copy(); eps=1e-6; scale=1.0/sqrt(self.slot_dim)
        for _ in range(self.iters):
            logits=(toks@self.keys.T + toks@slots.T)*scale
            att=_softmax(logits/self.temp, temp=1.0); att=att/(att.sum(axis=1,keepdims=True)+eps)
            denom=att.sum(axis=0,keepdims=True)+eps; updates=(att.T@toks)/denom.T
            slots=0.82*slots+0.18*np.tanh(updates)
            slots=_orthonormalize(slots,beta=self.ortho_beta) if self.ortho_beta>0 else np.array([_unit(s) for s in slots])
        att_mass=att.sum(axis=0); att_mass/= (att_mass.sum()+eps)
        novelty=np.array([1.0-_cosine(slots[i], self._prev_slots[i]) for i in range(self.n_slots)])
        C=np.zeros((self.n_slots,self.n_slots),float)
        for i in range(self.n_slots):
            for j in range(self.n_slots): C[i,j]=_cosine(slots[i],slots[j])
        self.last_cosine_matrix=C; self.keys=0.98*self.keys+0.02*slots; self.keys=np.array([_unit(k) for k in self.keys])
        self._prev_slots=self.slots.copy(); self.slots=slots; self.last_att_mass=att_mass; self.last_novelty=novelty
        return self.slots.copy(), att_mass.copy()

# =========================== Global Workspace ========================
class GlobalWorkspace:
    """Competitive integration of candidate contents; broadcasts to A/M/S with layer-norm; hysteresis + inhibition-of-return via EMAs."""
    def __init__(self, gw_dim, A_E, M_E, S_E, rng=None, hysteresis_kappa=0.15):
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.gw_dim=int(gw_dim); self._proj={}; self._score_stats=collections.defaultdict(_ZStats)
        self._recent_mix=collections.defaultdict(float); self._winner_state=collections.defaultdict(float)
        self._kappa=float(max(0.0,hysteresis_kappa))
        self.W_to_A=self.rng.normal(0,0.05,size=(A_E,self.gw_dim))
        self.W_to_M=self.rng.normal(0,0.05,size=(M_E,self.gw_dim))
        self.W_to_S=self.rng.normal(0,0.05,size=(S_E,self.gw_dim))
        self.last_scores={}; self.last_mix={}
    def set_hysteresis_kappa(self,kappa:float): self._kappa=float(max(0.0,kappa))
    def _proj_for(self,name,in_dim):
        W=self._proj.get(name)
        if W is None or W.shape[1]!=in_dim:
            W=self.rng.normal(0,0.08,size=(self.gw_dim,in_dim)); self._proj[name]=W
        return W
    def aggregate(self,candidates:dict,saliences:dict,neuromods:dict=None,topk=2):
        names=list(candidates.keys())
        if not names: self.last_mix={}; self.last_scores={}; return np.zeros(self.gw_dim,float), {}
        NE=float(neuromods.get('norepinephrine',0.5)) if neuromods else 0.5
        ACh=float(neuromods.get('acetylcholine',0.5)) if neuromods else 0.5
        DA=float(neuromods.get('dopamine',0.5)) if neuromods else 0.5
        mod_scale={'error':0.6+0.9*NE,'wm':0.8+0.5*(1.0-ACh),'policy':0.9+0.7*DA,'slots':1.0,'binding':1.05+0.3*(1.0-ACh)}
        scores=[]; embs={}
        for n in names:
            v=np.asarray(candidates[n],float).ravel(); W=self._proj_for(n,v.size); e=np.tanh(W@v); embs[n]=e
            ext=float(max(0.0,saliences.get(n,0.0))); intr=float(np.linalg.norm(e)); nov=float(max(0.0,saliences.get(f'novelty_{n}',0.0)))
            self._score_stats[n+':ext'].update(ext); self._score_stats[n+':intr'].update(intr); self._score_stats[n+':nov'].update(nov)
            z_ext=self._score_stats[n+':ext'].z(ext); z_intr=self._score_stats[n+':intr'].z(intr); z_nov=self._score_stats[n+':nov'].z(nov)
            scale=mod_scale.get(n,1.0); penalty=0.25*self._recent_mix[n]; hyst=self._kappa*self._winner_state[n]
            scores.append(scale*(1.0*z_ext+0.35*z_intr+0.25*z_nov) - penalty + hyst)
        scores=np.asarray(scores); order=np.argsort(-scores)[:max(1,min(topk,len(names)))]
        sel_names=[names[i] for i in order]; sel_scores=scores[order]
        temp=max(0.35, 1.2 - 0.6*NE + 0.4*ACh); w=_softmax(sel_scores, temp=temp)
        gw=np.zeros(self.gw_dim,float); mix={n:0.0 for n in names}
        for alpha,n in zip(w, sel_names): gw+=float(alpha)*embs[n]; mix[n]=float(alpha)
        gw=_layer_norm(gw); _nan_guard(gw,-5,5)
        self.last_mix=mix; self.last_scores={n:float(s) for n,s in zip(sel_names, sel_scores)}
        for n in names:
            self._recent_mix[n]=0.95*self._recent_mix[n]+0.05*mix.get(n,0.0)
            self._winner_state[n]=0.95*self._winner_state[n]+0.05*mix.get(n,0.0)
        return gw, mix
    def dwell_hint(self,names): 
        if not names: return 0.0
        return float(np.mean([self._winner_state.get(n,0.0) for n in names]))

# =========================== Qualia Trace ===========================
class QualiaTrace:
    def __init__(self,maxlen=1024): self.buf=collections.deque(maxlen=maxlen); self.last=None
    def push(self,rec:dict): self.buf.append(rec); self.last=rec
    def note_action(self,logits,action_idx):
        if self.last is None: return
        if self.buf and self.buf[-1] is self.last:
            self.last['policy_logits']=np.asarray(logits,float).copy()
            self.last['action_taken']=int(action_idx)
    def get(self,last_n=256):
        if last_n is None or last_n<=0: return list(self.buf)
        return list(self.buf)[-int(last_n):]

# =========================== Introspection ==========================
class IntrospectionHead:
    def __init__(self, A_E, M_E, gw_dim, rng=None):
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.W_rep_A=self.rng.normal(0,0.06,size=(16,A_E))
        self.W_rep_M=self.rng.normal(0,0.06,size=(16,M_E))
        self.W_rep_G=self.rng.normal(0,0.06,size=(16,gw_dim))
    def report(self,p):
        rep={}
        rep['time']=int(getattr(p,'current_time',-1))
        rep['avg_error']=float(getattr(p,'avg_error',0.0))
        rep['neuromodulators']={k:float(v) for k,v in getattr(p,'neuromodulators',getattr(p,'tonic',{})).items()}
        rep['rates']={'rA_mean':float(np.mean(getattr(p,'rA',np.zeros(p.A_E)))), 'rM_mean':float(np.mean(getattr(p,'rM',np.zeros(p.M_E))))}
        rep['modal_power']=getattr(p.mm,'last_power',{}).copy()
        rep['workspace_mix']=getattr(p,'_gw_mix',{}).copy()
        rep['workspace_scores']=getattr(getattr(p,'workspace',None),'last_scores',{}).copy()
        rep['slot_attn']=getattr(p.binder,'last_att_mass',np.zeros(getattr(p.binder,'n_slots',0))).tolist()
        rep['slot_novelty']=getattr(p.binder,'last_novelty',np.zeros(getattr(p.binder,'n_slots',0))).tolist()
        try:
            C=getattr(p.binder,'last_cosine_matrix',None); rep['slot_cosine_flat']=C.flatten().tolist() if C is not None else None
        except Exception: rep['slot_cosine_flat']=None
        try:
            rA=getattr(p,'rA',np.zeros(p.A_E)); rM=getattr(p,'rM',np.zeros(p.M_E)); gw=getattr(p,'_last_gw',np.zeros(self.W_rep_G.shape[1]))
            rep['embeds']={'A':np.tanh(self.W_rep_A@rA).tolist(),'M':np.tanh(self.W_rep_M@rM).tolist(),'GW':np.tanh(self.W_rep_G@gw).tolist()}
        except Exception: rep['embeds']={'A':None,'M':None,'GW':None}
        try:
            logits=p.get_action_logits(); rep['action_logits']=np.asarray(logits,float).tolist()
            rep['action_entropy']=float(_entropy(_softmax(logits))); rep['pred_action']=int(np.argmax(logits))
        except Exception: rep['action_logits']=None; rep['action_entropy']=None; rep['pred_action']=None
        rep['gw_to_act_gain']=float(getattr(p,'_gw_to_act_gain',0.0)); rep['binding_enabled']=bool(getattr(p,'_binding_enabled',True))
        try:
            q=p.get_current_qualia(); rep['qualia_winners']=q.get('winners',None); rep['qualia_dwell_hint']=float(q.get('dwell_hint',0.0))
        except Exception: rep['qualia_winners']=None; rep['qualia_dwell_hint']=None
        return rep

# ======================= Hippocampal Context (NEW) ==================
class HippocampalContext:
    """
    Simple contextual novelty module:
    - Keeps an EMA context vector via a low-dim projection.
    - Compares to a bank of context prototypes (like CA3 attractors).
    - Outputs a mismatch signal (contextual novelty) to modulate VTA-DA.
    """
    def __init__(self, in_dim, ctx_dim=32, K=16, ema=0.97, rng=None):
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.in_dim=int(in_dim); self.ctx_dim=int(ctx_dim); self.K=int(K); self.ema=float(ema)
        self.W_ctx=self.rng.normal(0,0.10,size=(self.ctx_dim,self.in_dim))
        self.ctx=np.zeros(self.ctx_dim,float)
        self.protos=np.zeros((self.K,self.ctx_dim),float)
        self.counts=np.zeros(self.K,dtype=np.int32)
        self.alpha=0.05
        self.last_mismatch=0.0
    def update(self, x):
        x=np.asarray(x,float).ravel()
        z=np.tanh(self.W_ctx@x)
        self.ctx=self.ema*self.ctx + (1.0-self.ema)*z
        if self.counts.sum()==0:
            idx=0; self.protos[idx]=_unit(self.ctx); self.counts[idx]=1
            self.last_mismatch=1.0; return self.last_mismatch
        sims=np.array([_cosine(self.ctx,p) for p in self.protos])
        best=int(np.argmax(sims)); best_sim=float(sims[best])
        # update / allocate
        if best_sim>0.7:
            self.protos[best]=_unit((1.0-self.alpha)*self.protos[best]+self.alpha*self.ctx); self.counts[best]+=1
        else:
            worst=int(np.argmin(self.counts)); self.protos[worst]=_unit(self.ctx); self.counts[worst]=1
        self.last_mismatch=1.0-np.clip(best_sim,0.0,1.0)
        return self.last_mismatch

# ======================= Long-Term Memory ===========================
class LongTermMemory:
    """Stable episodic-semantic store with cue retrieval and delayed credit assignment."""
    def __init__(self, cue_dim, action_dim, capacity=50000, topk=8, rng=None):
        self.cue_dim=int(cue_dim); self.action_dim=int(action_dim)
        self.capacity=int(max(256,capacity)); self.topk=int(max(1,topk))
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.keys=np.zeros((self.capacity,self.cue_dim),float)
        self.actions=np.zeros(self.capacity,dtype=np.int32)
        self.task_ids=np.zeros(self.capacity,dtype=np.int32)
        self.credit=np.zeros(self.capacity,float)
        self.value=np.zeros(self.capacity,float)
        self.reward_ema=np.zeros(self.capacity,float)
        self.usage=np.zeros(self.capacity,float)
        self.novelty=np.ones(self.capacity,float)
        self.last_t=np.zeros(self.capacity,dtype=np.int64)
        self.size=0; self.ptr=0
        self.trace_lambda=0.92; self.credit_eta=0.08
        self.decay=0.9995
        self.pending=collections.deque(maxlen=256)
        self.utility_reject_quantile=0.30
        self.utility_reject_margin=0.05

    def _fit_cue(self, cue):
        x=np.asarray(cue,float).ravel()
        if x.size==self.cue_dim: return x
        out=np.zeros(self.cue_dim,float); n=min(self.cue_dim,x.size)
        if n>0: out[:n]=x[:n]
        return out

    def _novelty(self, cue):
        if self.size <= 0: return 1.0
        x=_unit(self._fit_cue(cue))
        K=self.keys[:self.size]
        den=(np.linalg.norm(K,axis=1)+1e-8)*(np.linalg.norm(x)+1e-8)
        sims=(K@x)/den
        return float(1.0-np.clip(np.max(sims),0.0,1.0))

    def _replacement_index(self):
        if self.size < self.capacity:
            idx=self.size; self.size+=1; return idx
        util=np.abs(self.credit[:self.size]) + 0.4*np.abs(self.value[:self.size]) + 0.2*self.usage[:self.size] + 0.2*(1.0-self.novelty[:self.size])
        idx=int(np.argmin(util + 1e-6*self.rng.normal(size=self.size)))
        return idx

    def store(self, cue, action, reward=0.0, td=0.0, task_id=0, t=0):
        c=self._fit_cue(cue)
        incoming_util=float(np.clip(0.6*abs(td) + 0.3*abs(reward) + 0.2*self._novelty(c), 0.0, 5.0))
        if self.size >= self.capacity:
            util=np.abs(self.credit[:self.size]) + 0.4*np.abs(self.value[:self.size]) + 0.2*self.usage[:self.size] + 0.2*(1.0-self.novelty[:self.size])
            gate=float(np.quantile(util, self.utility_reject_quantile))
            if incoming_util < (gate + self.utility_reject_margin):
                return -1
        idx=self._replacement_index()
        self.keys[idx]=_unit(c)
        self.actions[idx]=int(max(0,action))
        self.task_ids[idx]=int(max(0,task_id))
        self.reward_ema[idx]=0.95*self.reward_ema[idx] + 0.05*float(reward)
        self.value[idx]=0.95*self.value[idx] + 0.05*float(td)
        self.credit[idx]=0.97*self.credit[idx] + 0.03*float(td)
        self.novelty[idx]=0.9*self.novelty[idx] + 0.1*self._novelty(c)
        self.usage[idx]*=0.99
        self.last_t[idx]=int(t)
        self.ptr=(idx+1) % self.capacity
        return int(idx)

    def push_trace(self, idx:int):
        self.pending.appendleft((int(idx),1.0))

    def assign_credit(self, td: float):
        if self.size <= 0:
            return
        td=float(td)
        if not np.isfinite(td):
            return
        newq=collections.deque(maxlen=self.pending.maxlen)
        for idx,w in self.pending:
            if 0 <= idx < self.size:
                self.credit[idx]=0.995*self.credit[idx] + self.credit_eta*w*td
                self.value[idx]=0.995*self.value[idx] + 0.03*w*td
                self.reward_ema[idx]=0.995*self.reward_ema[idx] + 0.02*w*td
            w2=w*self.trace_lambda
            if w2 > 1e-3:
                newq.append((idx,w2))
        self.pending=newq
        self.credit[:self.size]*=self.decay
        self.value[:self.size]*=self.decay
        self.reward_ema[:self.size]*=self.decay

    def retrieve(self, cue, task_id=0, topk=None):
        if self.size <= 0:
            return {'action_bias':np.zeros(self.action_dim,float),'vector':np.zeros(self.cue_dim,float),
                    'value':0.0,'novelty':1.0,'confidence':0.0,'indices':[]}
        c=_unit(self._fit_cue(cue))
        K=self.keys[:self.size]
        den=(np.linalg.norm(K,axis=1)+1e-8)*(np.linalg.norm(c)+1e-8)
        sims=(K@c)/den
        same_task=(self.task_ids[:self.size]==int(max(0,task_id))).astype(float)
        score=sims + 0.08*same_task + 0.20*np.tanh(np.abs(self.credit[:self.size])) + 0.08*self.usage[:self.size]
        k=int(max(1,min(self.size, self.topk if topk is None else topk)))
        idx=np.argpartition(score,-k)[-k:]
        idx=idx[np.argsort(-score[idx])]
        w=_softmax(score[idx], temp=0.35)
        action_bias=np.zeros(self.action_dim,float)
        vec=np.zeros(self.cue_dim,float); val=0.0
        for ww,i in zip(w,idx):
            a=int(np.clip(self.actions[i],0,self.action_dim-1))
            action_bias[a]+=float(ww)*np.tanh(self.credit[i] + 0.5*self.value[i] + 0.3*self.reward_ema[i])
            vec+=float(ww)*self.keys[i]
            val+=float(ww)*self.value[i]
            self.usage[i]=float(np.clip(self.usage[i]+0.05,0.0,5.0))
        novelty=float(1.0-np.clip(np.max(sims[idx]),0.0,1.0))
        best=float(sims[idx[0]]) if idx.size>0 else -1.0
        second=float(sims[idx[1]]) if idx.size>1 else -1.0
        margin=best-second
        ent=float(_entropy(w))
        ent_norm=ent/np.log(max(2,len(w)))
        conf=float(np.clip(0.55*_sigmoid(4.0*(best-0.20)) + 0.35*_sigmoid(8.0*(margin-0.03)) + 0.10*(1.0-ent_norm), 0.0, 1.0))
        return {'action_bias':action_bias,'vector':vec,'value':val,'novelty':novelty,'confidence':conf,'indices':[int(i) for i in idx]}

    def expand_action_dim(self, new_action_dim: int):
        n=int(max(self.action_dim,new_action_dim))
        self.action_dim=n
        self.actions[:self.size]=np.clip(self.actions[:self.size],0,n-1)

    def export_state(self):
        return {
            'cue_dim':int(self.cue_dim),'action_dim':int(self.action_dim),'capacity':int(self.capacity),'topk':int(self.topk),
            'size':int(self.size),'ptr':int(self.ptr),
            'keys':self.keys[:self.size].copy(),
            'actions':self.actions[:self.size].copy(),
            'task_ids':self.task_ids[:self.size].copy(),
            'credit':self.credit[:self.size].copy(),
            'value':self.value[:self.size].copy(),
            'reward_ema':self.reward_ema[:self.size].copy(),
            'usage':self.usage[:self.size].copy(),
            'novelty':self.novelty[:self.size].copy(),
            'last_t':self.last_t[:self.size].copy(),
            'pending':list(self.pending),
            'trace_lambda':float(self.trace_lambda),
            'credit_eta':float(self.credit_eta),
            'decay':float(self.decay),
            'utility_reject_quantile':float(self.utility_reject_quantile),
            'utility_reject_margin':float(self.utility_reject_margin),
        }

    def import_state(self, st):
        if not isinstance(st,dict):
            return
        cdim=int(st.get('cue_dim',self.cue_dim))
        adim=int(st.get('action_dim',self.action_dim))
        if cdim != self.cue_dim:
            return
        self.expand_action_dim(adim)
        n=int(min(self.capacity, max(0, st.get('size',0))))
        self.size=n; self.ptr=int(st.get('ptr',0)) % max(1,self.capacity)
        for name in ('keys','actions','task_ids','credit','value','reward_ema','usage','novelty','last_t'):
            arr=np.asarray(st.get(name,[]))
            target=getattr(self,name)
            if arr.ndim==target.ndim and arr.shape[0]>=n:
                if target.ndim==2 and arr.shape[1]==target.shape[1]:
                    target[:n]=arr[:n]
                elif target.ndim==1:
                    target[:n]=arr[:n]
        self.pending=collections.deque(st.get('pending',[]), maxlen=self.pending.maxlen)
        self.trace_lambda=float(st.get('trace_lambda',self.trace_lambda))
        self.credit_eta=float(st.get('credit_eta',self.credit_eta))
        self.decay=float(st.get('decay',self.decay))
        self.utility_reject_quantile=float(st.get('utility_reject_quantile',self.utility_reject_quantile))
        self.utility_reject_margin=float(st.get('utility_reject_margin',self.utility_reject_margin))

# ======================= Relational Memory Graph ====================
class RelationalMemoryGraph:
    """
    Episodic graph memory:
    - temporal links (event sequences),
    - similarity links (semantic neighbors),
    - retrieval that composes action priors from both.
    """
    def __init__(self, cue_dim, action_dim, capacity=12000, neighbor_k=6, topk=10, rng=None):
        self.cue_dim=int(cue_dim); self.action_dim=int(action_dim)
        self.capacity=int(max(256, capacity)); self.neighbor_k=int(max(1, neighbor_k)); self.topk=int(max(1, topk))
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.keys=np.zeros((self.capacity, self.cue_dim), float)
        self.actions=np.zeros(self.capacity, dtype=np.int32)
        self.rewards=np.zeros(self.capacity, float)
        self.td=np.zeros(self.capacity, float)
        self.task_ids=np.zeros(self.capacity, dtype=np.int32)
        self.times=np.zeros(self.capacity, dtype=np.int64)
        self.prev_idx=np.full(self.capacity, -1, dtype=np.int32)
        self.next_idx=np.full(self.capacity, -1, dtype=np.int32)
        self.nei_idx=np.full((self.capacity, self.neighbor_k), -1, dtype=np.int32)
        self.nei_w=np.zeros((self.capacity, self.neighbor_k), float)
        self.size=0; self.ptr=0; self.last_idx=-1

    def _fit_cue(self, cue):
        x=np.asarray(cue, float).ravel()
        if x.size == self.cue_dim:
            return x
        out=np.zeros(self.cue_dim, float)
        n=min(self.cue_dim, x.size)
        if n > 0:
            out[:n] = x[:n]
        return out

    def _alloc_index(self):
        if self.size < self.capacity:
            idx=self.size
            self.size += 1
            return int(idx)
        idx=int(self.ptr)
        self.ptr=(self.ptr + 1) % self.capacity
        if self.last_idx == idx:
            self.last_idx = int(self.prev_idx[idx])
        p=int(self.prev_idx[idx]); n=int(self.next_idx[idx])
        if 0 <= p < self.capacity:
            self.next_idx[p] = n
        if 0 <= n < self.capacity:
            self.prev_idx[n] = p
        self.prev_idx[idx] = -1; self.next_idx[idx] = -1
        self.nei_idx[idx].fill(-1); self.nei_w[idx].fill(0.0)
        return int(idx)

    def store(self, cue, action, reward=0.0, td=0.0, task_id=0, t=0):
        c=_unit(self._fit_cue(cue))
        idx=self._alloc_index()
        self.keys[idx] = c
        self.actions[idx] = int(np.clip(action, 0, max(0, self.action_dim - 1)))
        self.rewards[idx] = float(np.clip(reward, -2.0, 2.0))
        self.td[idx] = float(np.clip(td, -3.0, 3.0))
        self.task_ids[idx] = int(max(0, task_id))
        self.times[idx] = int(t)
        self.prev_idx[idx] = -1; self.next_idx[idx] = -1
        self.nei_idx[idx].fill(-1); self.nei_w[idx].fill(0.0)

        if 0 <= self.last_idx < self.size and self.last_idx != idx:
            self.prev_idx[idx] = int(self.last_idx)
            self.next_idx[self.last_idx] = int(idx)
        self.last_idx = int(idx)

        n=self.size
        if n > 1:
            valid=np.arange(n)
            valid=valid[valid != idx]
            if valid.size > 0:
                K=self.keys[valid]
                den=(np.linalg.norm(K, axis=1) + 1e-8) * (np.linalg.norm(c) + 1e-8)
                sims=(K @ c) / den
                k=min(self.neighbor_k, valid.size)
                ii=np.argpartition(sims, -k)[-k:]
                cand=valid[ii[np.argsort(-sims[ii])]]
                w=np.clip(sims[ii[np.argsort(-sims[ii])]], 0.0, 1.0)
                self.nei_idx[idx, :k] = cand
                self.nei_w[idx, :k] = w
                for j, ww in zip(cand, w):
                    row=self.nei_w[int(j)]
                    slot=int(np.argmin(row))
                    self.nei_idx[int(j), slot] = int(idx)
                    self.nei_w[int(j), slot] = float(max(self.nei_w[int(j), slot], 0.5 * ww))
        return int(idx)

    def retrieve(self, cue, task_id=0, now_t=0, topk=None):
        if self.size <= 0:
            return {'action_bias':np.zeros(self.action_dim,float),'context':np.zeros(self.cue_dim,float),
                    'confidence':0.0,'indices':[]}
        c=_unit(self._fit_cue(cue))
        K=self.keys[:self.size]
        den=(np.linalg.norm(K,axis=1)+1e-8) * (np.linalg.norm(c)+1e-8)
        sims=(K @ c) / den
        same_task=(self.task_ids[:self.size] == int(max(0, task_id))).astype(float)
        age=np.maximum(1.0, float(now_t) - self.times[:self.size].astype(float))
        recency=1.0 / (1.0 + 0.01 * age)
        score=sims + 0.10*same_task + 0.06*np.tanh(np.abs(self.td[:self.size])) + 0.05*recency
        k=int(max(1, min(self.size, self.topk if topk is None else topk)))
        idx=np.argpartition(score, -k)[-k:]
        idx=idx[np.argsort(-score[idx])]
        w=_softmax(score[idx], temp=0.35)
        action_bias=np.zeros(self.action_dim, float)
        context=np.zeros(self.cue_dim, float)
        for ww, i in zip(w, idx):
            i=int(i)
            a=int(np.clip(self.actions[i], 0, self.action_dim - 1))
            val=np.tanh(0.8*self.rewards[i] + 0.4*self.td[i])
            action_bias[a] += float(ww) * val
            context += float(ww) * self.keys[i]
            # follow short temporal chain
            j=i
            for hop in range(2):
                j=int(self.next_idx[j])
                if j < 0 or j >= self.size:
                    break
                aa=int(np.clip(self.actions[j], 0, self.action_dim - 1))
                w_h=float(ww) * (0.55 ** (hop + 1))
                action_bias[aa] += w_h * np.tanh(0.7*self.rewards[j] + 0.3*self.td[j])
                context += 0.4 * w_h * self.keys[j]
            # neighborhood relations
            for j, nw in zip(self.nei_idx[i], self.nei_w[i]):
                jj=int(j)
                if jj < 0 or jj >= self.size or nw <= 0.0:
                    continue
                aa=int(np.clip(self.actions[jj], 0, self.action_dim - 1))
                action_bias[aa] += 0.25 * float(ww) * float(nw) * np.tanh(self.rewards[jj])
                context += 0.10 * float(ww) * float(nw) * self.keys[jj]
        best=float(sims[idx[0]]) if idx.size > 0 else -1.0
        second=float(sims[idx[1]]) if idx.size > 1 else -1.0
        margin=best - second
        ent=float(_entropy(w))
        ent_norm=ent / np.log(max(2, len(w)))
        conf=float(np.clip(
            0.55*_sigmoid(4.5*(best - 0.20))
            + 0.30*_sigmoid(8.0*(margin - 0.03))
            + 0.15*(1.0 - ent_norm),
            0.0, 1.0
        ))
        return {'action_bias':action_bias,'context':context,'confidence':conf,'indices':[int(i) for i in idx]}

    def expand_action_dim(self, new_action_dim):
        n=int(max(self.action_dim, new_action_dim))
        self.action_dim=n
        if self.size > 0:
            self.actions[:self.size] = np.clip(self.actions[:self.size], 0, n - 1)

    def export_state(self):
        return {
            'cue_dim':int(self.cue_dim),'action_dim':int(self.action_dim),
            'capacity':int(self.capacity),'neighbor_k':int(self.neighbor_k),'topk':int(self.topk),
            'size':int(self.size),'ptr':int(self.ptr),'last_idx':int(self.last_idx),
            'keys':self.keys.copy(),'actions':self.actions.copy(),'rewards':self.rewards.copy(),
            'td':self.td.copy(),'task_ids':self.task_ids.copy(),'times':self.times.copy(),
            'prev_idx':self.prev_idx.copy(),'next_idx':self.next_idx.copy(),
            'nei_idx':self.nei_idx.copy(),'nei_w':self.nei_w.copy(),
        }

    def import_state(self, st):
        if not isinstance(st, dict):
            return
        if int(st.get('cue_dim', self.cue_dim)) != self.cue_dim:
            return
        self.expand_action_dim(int(st.get('action_dim', self.action_dim)))
        self.size=int(np.clip(st.get('size', self.size), 0, self.capacity))
        self.ptr=int(st.get('ptr', self.ptr)) % max(1, self.capacity)
        self.last_idx=int(st.get('last_idx', self.last_idx))
        for name in ('keys','actions','rewards','td','task_ids','times','prev_idx','next_idx','nei_idx','nei_w'):
            arr=np.asarray(st.get(name, getattr(self, name)))
            target=getattr(self, name)
            if arr.shape == target.shape:
                target[...] = arr

# ========================== World Model Planner =====================
class WorldModelPlanner:
    """Latent dynamics model with random-shooting MPC action bias."""
    def __init__(self, obs_dim, latent_dim, action_dim, horizon=4, rollouts=48, lr=0.003, rng=None):
        self.obs_dim=int(obs_dim); self.latent_dim=int(latent_dim); self.action_dim=int(action_dim)
        self.horizon=int(max(2, horizon)); self.rollouts=int(max(8, rollouts)); self.lr=float(max(1e-5, lr))
        self.discount=0.92
        self.rng=np.random.default_rng(None if rng is None else rng.integers(1<<30))
        self.W_enc=self.rng.normal(0, 0.08, size=(self.latent_dim, self.obs_dim + self.latent_dim))
        self.W_lat=self.rng.normal(0, 0.07, size=(self.latent_dim, self.latent_dim))
        self.W_act=self.rng.normal(0, 0.07, size=(self.latent_dim, self.action_dim))
        self.W_dec=self.rng.normal(0, 0.07, size=(self.obs_dim, self.latent_dim))
        self.w_val=self.rng.normal(0, 0.05, size=self.latent_dim)
        self.goal=np.zeros(self.obs_dim, float)
        self.last_latent=np.zeros(self.latent_dim, float)
        self.last_pred_err=0.0
        self.last_plan={'action_bias':np.zeros(self.action_dim,float),'scores':np.zeros(self.action_dim,float),'confidence':0.0}

    def _fit_obs(self, x):
        v=np.asarray(x, float).ravel()
        if v.size == self.obs_dim:
            return v
        out=np.zeros(self.obs_dim, float)
        n=min(self.obs_dim, v.size)
        if n > 0:
            out[:n] = v[:n]
        return out

    def _fit_lat(self, z):
        v=np.asarray(z, float).ravel()
        if v.size == self.latent_dim:
            return v
        out=np.zeros(self.latent_dim, float)
        n=min(self.latent_dim, v.size)
        if n > 0:
            out[:n] = v[:n]
        return out

    def _action_oh(self, action):
        oh=np.zeros(self.action_dim, float)
        idx=int(np.clip(action, 0, max(0, self.action_dim - 1)))
        oh[idx] = 1.0
        return oh

    def encode(self, obs, context=None):
        x=self._fit_obs(obs)
        c=self._fit_lat(self.last_latent if context is None else context)
        z=np.tanh(self.W_enc @ np.concatenate([x, c]))
        return z

    def _predict_latent(self, z, action):
        oh=self._action_oh(action)
        pre=self.W_lat @ z + self.W_act @ oh
        return np.tanh(pre), oh

    def set_goal(self, goal_vec):
        g=self._fit_obs(goal_vec)
        if np.linalg.norm(g) > 1e-8:
            g=_unit(g)
        self.goal=g

    def update_transition(self, obs, action, next_obs, reward=0.0, td=0.0):
        x=self._fit_obs(obs); xn=self._fit_obs(next_obs)
        z=self.encode(x, self.last_latent)
        zp, oh=self._predict_latent(z, action)
        xhat=self.W_dec @ zp
        obs_err=np.clip(xn - xhat, -4.0, 4.0)
        val_pred=float(np.dot(self.w_val, zp))
        target=float(np.clip(reward + 0.25*td, -3.0, 3.0))
        val_err=float(np.clip(target - val_pred, -3.0, 3.0))
        dz=self.W_dec.T @ obs_err + 0.35 * val_err * self.w_val
        dpre=dz * (1.0 - zp**2)
        eta=self.lr
        self.W_dec += eta * np.outer(obs_err, zp)
        self.W_lat += eta * np.outer(dpre, z)
        self.W_act += eta * np.outer(dpre, oh)
        self.w_val += eta * val_err * zp
        enc_in=np.concatenate([x, self._fit_lat(self.last_latent)])
        self.W_enc += 0.2 * eta * np.outer((zp - z), enc_in)
        _nan_guard(self.W_enc, -1.5, 1.5); _nan_guard(self.W_lat, -1.5, 1.5)
        _nan_guard(self.W_act, -1.5, 1.5); _nan_guard(self.W_dec, -1.5, 1.5)
        _nan_guard(self.w_val, -1.5, 1.5)
        z_next=self.encode(xn, zp)
        self.last_latent = 0.85*zp + 0.15*z_next
        self.last_pred_err = float(np.linalg.norm(obs_err) / np.sqrt(max(1, self.obs_dim)))
        return self.last_pred_err

    def plan(self, obs, goal_vec=None, policy_prior=None):
        x=self._fit_obs(obs)
        z0=self.encode(x, self.last_latent)
        goal=self.goal if goal_vec is None else self._fit_obs(goal_vec)
        if np.linalg.norm(goal) > 1e-8:
            goal=_unit(goal)
        if policy_prior is None:
            prior=np.ones(self.action_dim, float) / float(max(1, self.action_dim))
        else:
            p=np.asarray(policy_prior, float).ravel()
            if p.size != self.action_dim:
                pp=np.zeros(self.action_dim, float); n=min(self.action_dim, p.size)
                if n > 0:
                    pp[:n] = p[:n]
                p=pp
            prior=_softmax(p, temp=0.9)
        scores=np.zeros(self.action_dim, float)
        per_action=max(1, self.rollouts // max(1, self.action_dim))
        for a0 in range(self.action_dim):
            total=0.0
            for _ in range(per_action):
                z=z0.copy()
                ret=0.0; disc=1.0
                for h in range(self.horizon):
                    if h == 0:
                        a=a0
                    elif self.rng.random() < 0.70:
                        a=int(self.rng.choice(self.action_dim, p=prior))
                    else:
                        a=int(self.rng.integers(self.action_dim))
                    z, _ = self._predict_latent(z, a)
                    xh=self.W_dec @ z
                    val=np.tanh(np.dot(self.w_val, z))
                    goal_term=0.0 if np.linalg.norm(goal) < 1e-8 else _cosine(xh, goal)
                    novelty=1.0 - max(0.0, _cosine(xh, x))
                    ret += disc * (0.55*val + 0.30*goal_term + 0.15*novelty)
                    disc *= self.discount
                total += ret
            scores[a0] = total / float(max(1, per_action))
        centered=scores - np.mean(scores)
        bias=np.tanh(centered)
        conf=float(np.clip(_sigmoid(3.0*(float(np.max(scores)) - float(np.median(scores)))), 0.0, 1.0))
        self.last_plan={'action_bias':bias,'scores':scores,'confidence':conf}
        return self.last_plan

    def expand_action_dim(self, new_action_dim):
        n=int(max(self.action_dim, new_action_dim))
        if n <= self.action_dim:
            return
        W=np.zeros((self.latent_dim, n), float)
        W[:, :self.action_dim] = self.W_act
        W[:, self.action_dim:] = self.rng.normal(0, 0.07, size=(self.latent_dim, n - self.action_dim))
        self.W_act = W
        self.action_dim = n
        self.last_plan={'action_bias':np.zeros(self.action_dim,float),'scores':np.zeros(self.action_dim,float),'confidence':0.0}

    def export_state(self):
        return {
            'obs_dim':int(self.obs_dim),'latent_dim':int(self.latent_dim),'action_dim':int(self.action_dim),
            'horizon':int(self.horizon),'rollouts':int(self.rollouts),'lr':float(self.lr),'discount':float(self.discount),
            'W_enc':self.W_enc.copy(),'W_lat':self.W_lat.copy(),'W_act':self.W_act.copy(),
            'W_dec':self.W_dec.copy(),'w_val':self.w_val.copy(),
            'goal':self.goal.copy(),'last_latent':self.last_latent.copy(),'last_pred_err':float(self.last_pred_err),
            'last_plan':{
                'action_bias':np.asarray(self.last_plan.get('action_bias',np.zeros(self.action_dim,float)),float).copy(),
                'scores':np.asarray(self.last_plan.get('scores',np.zeros(self.action_dim,float)),float).copy(),
                'confidence':float(self.last_plan.get('confidence',0.0)),
            }
        }

    def import_state(self, st):
        if not isinstance(st, dict):
            return
        if int(st.get('obs_dim', self.obs_dim)) != self.obs_dim or int(st.get('latent_dim', self.latent_dim)) != self.latent_dim:
            return
        self.expand_action_dim(int(st.get('action_dim', self.action_dim)))
        self.horizon=int(max(2, st.get('horizon', self.horizon)))
        self.rollouts=int(max(8, st.get('rollouts', self.rollouts)))
        self.lr=float(max(1e-5, st.get('lr', self.lr)))
        self.discount=float(np.clip(st.get('discount', self.discount), 0.1, 0.999))
        for name in ('W_enc','W_lat','W_act','W_dec','w_val','goal','last_latent'):
            arr=np.asarray(st.get(name, getattr(self, name)))
            target=getattr(self, name)
            if arr.shape == target.shape:
                target[...] = arr
        self.last_pred_err=float(st.get('last_pred_err', self.last_pred_err))
        lp=st.get('last_plan', {})
        self.last_plan={
            'action_bias':np.asarray(lp.get('action_bias', np.zeros(self.action_dim,float)),float),
            'scores':np.asarray(lp.get('scores', np.zeros(self.action_dim,float)),float),
            'confidence':float(lp.get('confidence', 0.0)),
        }

# ================================ PNN7 ================================
class PNN7:
    def __init__(self, input_size, hidden_size,
                 learning_rate=0.008, fatigue_rate=0.05, recovery_rate=0.01,
                 max_queue_age=50, gamma_cycles=5, seed=None, debug=False,
                 cortex_bridge=None, cortex_enabled=True,
                 cortex_max_prompt=512, cortex_max_new=128,
                 cortex_max_calls=2, cortex_window=30, cortex_min_interval=4,
                 cortex_trigger=0.35, n_actions=4, max_n_actions=12,
                 embodiment_enabled=True, sensory_scale=1.5,
                 associative_ratio=0.75, max_population_size=2048):
        self.rng=np.random.default_rng(seed); self.debug=debug
        # sizes
        self.input_size=int(input_size)
        self.A_E=int(hidden_size); self.A_I=max(8,int(0.2*self.A_E))
        self.sensory_scale=float(max(1.0, sensory_scale))
        self.associative_ratio=float(max(0.25, associative_ratio))
        self.max_population_size=None if max_population_size is None else int(max(0, max_population_size))
        raw_S=max(self.input_size, int(self.sensory_scale*self.input_size))
        raw_M=max(24, int(self.associative_ratio*self.A_E))
        if self.max_population_size is not None and self.max_population_size > 0:
            raw_S=min(raw_S, self.max_population_size)
            raw_M=min(raw_M, self.max_population_size)
        self.S_E=int(max(self.input_size, raw_S))
        self.M_E=int(max(24, raw_M)); self.M_I=max(8,int(0.25*self.M_E))
        # action space (No-Op channel is always the tail index)
        self.n_actions=int(np.clip(n_actions, 4, 32))
        self.max_n_actions=int(max(self.n_actions, min(64, int(max_n_actions))))
        self.NOOP_IDX=self.n_actions-1

        self.T_dim=3
        self.hidden_size=self.A_E; self.total_input_dim=self.input_size + self.hidden_size
        # oscillations
        self.gamma_cycles=int(gamma_cycles); self.theta_period=6
        self.theta=0.0; self.beta=0.0; self.gamma=0.0
        self.theta_w=2*np.pi/max(4,self.theta_period); self.beta_w=2*np.pi/12.0; self.gamma_w=2*np.pi/3.0

        # spiking populations
        self.pop_AE=LIFPopulation(self.A_E,tau_m=10,v_th=1.0,ref_steps=2, rate_tau=25, adapt_tau=60, adapt_inc=0.15, noise=0.01, seed=self.rng.integers(1e9))
        self.pop_AI=LIFPopulation(self.A_I,tau_m=8, v_th=1.0,ref_steps=2, rate_tau=25, adapt_tau=50, adapt_inc=0.12, noise=0.01, seed=self.rng.integers(1e9))
        self.pop_ME=LIFPopulation(self.M_E,tau_m=10,v_th=1.0,ref_steps=2, rate_tau=25, adapt_tau=60, adapt_inc=0.15, noise=0.01, seed=self.rng.integers(1e9))
        self.pop_MI=LIFPopulation(self.M_I,tau_m=8, v_th=1.0,ref_steps=2, rate_tau=25, adapt_tau=50, adapt_inc=0.12, noise=0.01, seed=self.rng.integers(1e9))
        # explicit inhibitory subtypes (PV/SOM/VIP) for richer local cortical dynamics
        self.A_PV=max(4,int(0.35*self.A_I)); self.A_SOM=max(4,int(0.30*self.A_I)); self.A_VIP=max(4,int(0.25*self.A_I))
        self.M_PV=max(4,int(0.35*self.M_I)); self.M_SOM=max(4,int(0.30*self.M_I)); self.M_VIP=max(4,int(0.25*self.M_I))
        self.pop_A_PV=LIFPopulation(self.A_PV,tau_m=8,v_th=1.0,ref_steps=2,rate_tau=30,adapt_tau=45,adapt_inc=0.10,noise=0.01,seed=self.rng.integers(1e9))
        self.pop_A_SOM=LIFPopulation(self.A_SOM,tau_m=11,v_th=1.0,ref_steps=2,rate_tau=30,adapt_tau=65,adapt_inc=0.16,noise=0.01,seed=self.rng.integers(1e9))
        self.pop_A_VIP=LIFPopulation(self.A_VIP,tau_m=9,v_th=1.0,ref_steps=2,rate_tau=30,adapt_tau=55,adapt_inc=0.11,noise=0.01,seed=self.rng.integers(1e9))
        self.pop_M_PV=LIFPopulation(self.M_PV,tau_m=8,v_th=1.0,ref_steps=2,rate_tau=30,adapt_tau=45,adapt_inc=0.10,noise=0.01,seed=self.rng.integers(1e9))
        self.pop_M_SOM=LIFPopulation(self.M_SOM,tau_m=11,v_th=1.0,ref_steps=2,rate_tau=30,adapt_tau=65,adapt_inc=0.16,noise=0.01,seed=self.rng.integers(1e9))
        self.pop_M_VIP=LIFPopulation(self.M_VIP,tau_m=9,v_th=1.0,ref_steps=2,rate_tau=30,adapt_tau=55,adapt_inc=0.11,noise=0.01,seed=self.rng.integers(1e9))
        self.W_AE_to_PV=self.rng.normal(0,0.08,size=(self.A_PV,self.A_E))
        self.W_AE_to_SOM=self.rng.normal(0,0.06,size=(self.A_SOM,self.A_E))
        self.W_AE_to_VIP=self.rng.normal(0,0.06,size=(self.A_VIP,self.A_E))
        self.W_A_PV_to_E=np.abs(self.rng.normal(0,0.08,size=(self.A_E,self.A_PV)))
        self.W_A_SOM_to_E=np.abs(self.rng.normal(0,0.07,size=(self.A_E,self.A_SOM)))
        self.W_A_VIP_to_SOM=np.abs(self.rng.normal(0,0.05,size=(self.A_SOM,self.A_VIP)))
        self.W_A_VIP_to_E=np.abs(self.rng.normal(0,0.03,size=(self.A_E,self.A_VIP)))
        self.W_ME_to_PV=self.rng.normal(0,0.08,size=(self.M_PV,self.M_E))
        self.W_ME_to_SOM=self.rng.normal(0,0.06,size=(self.M_SOM,self.M_E))
        self.W_ME_to_VIP=self.rng.normal(0,0.06,size=(self.M_VIP,self.M_E))
        self.W_M_PV_to_E=np.abs(self.rng.normal(0,0.08,size=(self.M_E,self.M_PV)))
        self.W_M_SOM_to_E=np.abs(self.rng.normal(0,0.07,size=(self.M_E,self.M_SOM)))
        self.W_M_VIP_to_SOM=np.abs(self.rng.normal(0,0.05,size=(self.M_SOM,self.M_VIP)))
        self.W_M_VIP_to_E=np.abs(self.rng.normal(0,0.03,size=(self.M_E,self.M_VIP)))

        # state mirrors (rates)
        self.rS_E=np.zeros(self.S_E); self.rA=np.zeros(self.A_E); self.rAI=np.zeros(self.A_I)
        self.rM=np.zeros(self.M_E); self.rMI=np.zeros(self.M_I)
        self.rA_PV=np.zeros(self.A_PV); self.rA_SOM=np.zeros(self.A_SOM); self.rA_VIP=np.zeros(self.A_VIP)
        self.rM_PV=np.zeros(self.M_PV); self.rM_SOM=np.zeros(self.M_SOM); self.rM_VIP=np.zeros(self.M_VIP)
        self.poolA=np.zeros(self.A_E)
        # compartment-style dendritic integration + calcium traces (biophysical proxy)
        self.basal_A_comp=np.zeros(self.A_E); self.apical_A_comp=np.zeros(self.A_E); self.ca_A=np.zeros(self.A_E)
        self.basal_M_comp=np.zeros(self.M_E); self.apical_M_comp=np.zeros(self.M_E); self.ca_M=np.zeros(self.M_E)
        self.ampa_A=np.zeros(self.A_E); self.nmda_A=np.zeros(self.A_E)
        self.ampa_M=np.zeros(self.M_E); self.nmda_M=np.zeros(self.M_E)

        # working memory
        self.wm_dim=max(8,min(32,self.A_E//8)); 
        self.wm=np.zeros(self.wm_dim)
        self.W_wm_in=self.rng.normal(0,0.07,size=(self.wm_dim,self.A_E))
        self.W_wm_out=self.rng.normal(0,0.07,size=(self.A_E,self.wm_dim))
        self.wm_decay=0.985; self.wm_gain=0.6

        # connectivity (low-rank)
        rank=min(32,max(8,self.A_E//4))
        self.LR_SAE = LowRank(self.A_E,self.S_E,rank,scale=0.10,sign=+1,seed=self.rng.integers(1e9))
        self.LR_AAEE= LowRank(self.A_E,self.A_E,rank,scale=0.06,sign=+1,seed=self.rng.integers(1e9))
        self.LR_AAEI= LowRank(self.A_I,self.A_E,rank,scale=0.08,sign=+1,seed=self.rng.integers(1e9))
        self.LR_AIAE= LowRank(self.A_E,self.A_I,rank,scale=0.08,sign=-1,seed=self.rng.integers(1e9))
        self.LR_AMEE= LowRank(self.M_E,self.A_E,rank,scale=0.10,sign=+1,seed=self.rng.integers(1e9))
        self.LR_MMEE= LowRank(self.M_E,self.M_E,rank,scale=0.06,sign=+1,seed=self.rng.integers(1e9))
        self.LR_MMEI= LowRank(self.M_I,self.M_E,rank,scale=0.08,sign=+1,seed=self.rng.integers(1e9))
        self.LR_MIME= LowRank(self.M_E,self.M_I,rank,scale=0.08,sign=-1,seed=self.rng.integers(1e9))
        self.LR_ASE_fb=LowRank(self.S_E,self.A_E,rank,scale=0.05,sign=+1,seed=self.rng.integers(1e9))

        # Thalamic relay (low-rank)
        self.W_MT=LowRank(self.T_dim,self.M_E,min(6,rank),scale=0.08,sign=+1,seed=self.rng.integers(1e9))
        self.W_TA=LowRank(self.A_E,self.T_dim,min(6,rank),scale=0.08,sign=+1,seed=self.rng.integers(1e9))
        self.W_TS=LowRank(self.S_E,self.T_dim,min(6,rank),scale=0.08,sign=+1,seed=self.rng.integers(1e9))
        self.rT=np.zeros(self.T_dim)
        # conduction delay buffers; effective delay shrinks as myelin/vascular support improves
        self.max_conduction_delay=4
        self._delay_S_hist=collections.deque([np.zeros(self.S_E,float) for _ in range(self.max_conduction_delay)],
                                             maxlen=self.max_conduction_delay)
        self._delay_A_hist=collections.deque([np.zeros(self.A_E,float) for _ in range(self.max_conduction_delay)],
                                             maxlen=self.max_conduction_delay)

        # Sensory filters
        self.W_in_S=self.rng.normal(0,0.20,size=(self.S_E,self.input_size))
        self.sparsity_S_groups=8; self.sparsity_S_k=0.25

        # Predictive coding weights (A→x) mean/logvar (local Adam)
        self.predictive_weights_mean=self.rng.normal(0,0.01,size=(self.input_size,self.A_E))
        self.predictive_weights_logvar=-2.5+0.01*self.rng.normal(size=(self.input_size,self.A_E))
        self._adam_t=0
        self._m_mean=np.zeros_like(self.predictive_weights_mean); self._v_mean=np.zeros_like(self.predictive_weights_mean)
        self._m_logv=np.zeros_like(self.predictive_weights_logvar); self._v_logv=np.zeros_like(self.predictive_weights_logvar)
        self._adam_b1=0.9; self._adam_b2=0.999; self._adam_eps=1e-8

        # Efference copy + tiny cerebellum
        self.W_eff=self.rng.normal(0,0.02,size=(self.input_size,self.n_actions))
        self.W_cereb=self.rng.normal(0,0.02,size=(self.input_size,self.A_E+self.n_actions))
        self.cereb_lr=0.005; self.cereb_last_state=np.zeros(self.A_E); self.cereb_last_action=1; self._last_x_for_cereb=None
        self._last_cereb_err_norm=0.0  # NEW: expose motor prediction error

        # Actor (D1 Go) & No-Go (D2 opponent) + BG gate
        self.action_weights=self.rng.normal(0,0.1,size=(self.n_actions,self.M_E))    # D1 (Go)
        self.avoid_weights =self.rng.normal(0,0.05,size=(self.n_actions,self.M_E))   # D2 (No-Go)
        self.bg_gate=np.ones(self.n_actions)*0.5
        self.W_MD1=self.rng.normal(0,0.1,size=(self.n_actions,self.M_E))
        self.W_MD2=self.rng.normal(0,0.1,size=(self.n_actions,self.M_E))
        self.W_MSTN=self.rng.normal(0,0.1,size=(self.n_actions,self.M_E))
        self.gpi_bias=0.5; self.w_d1=1.0; self.w_d2=0.6; self.w_stn=0.8

        # Critic on A
        self.w_V=self.rng.normal(0,0.05,size=self.A_E); self.discount=0.95; self.last_V=0.0; self.last_td=0.0

        # area inhibition gains (proxies)
        self.pv_gain_A=0.6; self.som_gain_A=0.5; self.vip_gain_A=0.4
        self.pv_gain_M=0.5; self.som_gain_M=0.4; self.vip_gain_M=0.3

        # input queues
        self.priority_weights=self.rng.normal(0,0.08,size=(4,self.total_input_dim))
        self.fatigue_levels=np.zeros((4,self.total_input_dim)); self.gates=self.rng.integers(0,2,size=(4,self.total_input_dim))
        self.queues=[PriorityQueue() for _ in range(4)]
        self.max_queue_age=int(max_queue_age); self.input_history=[]; self.queue_activity=[[] for _ in range(4)]

        # eligibilities (rank-based)
        self.elig_decay=0.95
        self.trace_S=np.zeros(self.S_E); self.trace_A=np.zeros(self.A_E); self.trace_M=np.zeros(self.M_E)
        self.eU_SAE=np.zeros_like(self.LR_SAE.U); self.eV_SAE=np.zeros_like(self.LR_SAE.V)
        self.eU_AAEE=np.zeros_like(self.LR_AAEE.U); self.eV_AAEE=np.zeros_like(self.LR_AAEE.V)
        self.eU_AMEE=np.zeros_like(self.LR_AMEE.U); self.eV_AMEE=np.zeros_like(self.LR_AMEE.V)
        self.aplus=0.04; self.aminus=0.05

        # modulators (tonic + phasic)
        self.tonic={'dopamine':0.5,'acetylcholine':0.55,'serotonin':0.5,'norepinephrine':0.45,'glutamate':0.5,'gaba':0.5}
        self.phasic={'dopamine':0.0,'serotonin':0.0}
        self.neuromodulators=self.tonic.copy()
        self.avg_error=1.0; self.meta_plasticity_rate=0.1; self.additional_lr_factor=1.0
        self._pred_surprise_ema=1.0; self._pred_surprise_mad=0.5

        # >>> DA control params (as before)
        self.da_baseline = 0.5; self.da_lo = 0.15; self.da_hi = 0.85
        self.da_leak = 0.98; self.da_from_rpe_gain = 0.10; self.da_phasic_clip = 0.7

        # exploration/vigor knobs driven by DA (computed in modulate_system_state)
        self.action_vigor = 1.0
        self.action_explore_noise = 0.0

        # ultra-slow endocrine + glial + immune + vascular regulation
        self.hormones={'cortisol':0.4,'adrenaline':0.35,'melatonin':0.45,'ghrelin':0.4}
        self.glia={'astrocyte':0.5,'microglia':0.15,'myelin':0.6}
        self.immune={'inflammation':0.1}
        self.vascular={'flow':0.55,'oxygen':0.65}
        self.circadian_period=2000  # steps per cycle (tunable)

        # >>> NEW: hippocampal context module
        self.hippo = HippocampalContext(self.input_size, ctx_dim=min(64,max(16,self.input_size//6)), K=16, rng=self.rng)

        # rates/time
        self.base_lr=float(learning_rate); self.fatigue_rate=float(fatigue_rate); self.recovery_rate=float(recovery_rate)
        self.current_time=0
        self.age_steps=0
        self.development_stage='critical'
        self.critical_period_steps=6000
        self.adolescent_period_steps=24000
        self.dev_plasticity_boost=1.0
        self.dev_noise_factor=1.0

        # homeostasis
        self.target_rate_A=0.12; self.target_rate_M=0.10; self.bA=np.zeros(self.A_E); self.bM=np.zeros(self.M_E)
        self.rate_avg_A=np.zeros(self.A_E); self.rate_avg_M=np.zeros(self.M_E); self.target_vector=np.ones(self.A_E)*0.45

        # rewards & sequences
        self.recent_rewards=collections.deque(maxlen=200); self.rpe_baseline=0.0; self.last_reward=0.0
        self.seq_lambda=0.8; self.sequences=[]; self.cur_seq=[]
        self._rpe_ema = 0.0  # NEW: track sign of outcomes

        # semantic memory
        self.semantic_K=min(48,max(12,self.A_E//4))
        self.semantic_protos=np.zeros((self.semantic_K,self.A_E)); self.semantic_counts=np.zeros(self.semantic_K,dtype=np.int32)
        self.semantic_alpha=0.02; self.semantic_init_ptr=0
        self.W_proto=self.rng.normal(0,0.05,size=(self.A_E,self.semantic_K))

        # queue stats/homeo
        self.win_counts=np.zeros(4); self.homeo_decay=0.005; self.max_win_ratio=0.25

        # energy/sleep
        self.energy=0.0; self.energy_avg=0.0; self.sleep_pressure=0.0
        self.sleep_stage='awake'; self.sleep_stage_step=0

        # multimodal front-end + binding + slots
        self.mm=MultiModalEncoder(target_dim=self.input_size, rng=self.rng)
        slot_dim=min(96,max(16,self.input_size//4))
        self.binding=BindingPool(slot_dim=slot_dim, window=4, rng=self.rng); self._binding_enabled=True
        self.binder=SlotBinder(in_dim=self.input_size, slot_dim=slot_dim, n_slots=4, n_tokens=8, iters=3, rng=self.rng)

        # workspace
        self.gw_dim=min(96,max(16,self.A_E//2))
        self.workspace=GlobalWorkspace(self.gw_dim,self.A_E,self.M_E,self.S_E,rng=self.rng,hysteresis_kappa=0.15)
        self._last_gw=np.zeros(self.gw_dim,float); self._gw_mix={}; self._gw_channel=None
        self._last_slots=None

        # cortex bridge + proposal queue
        self.cortex_enabled=bool(cortex_enabled)
        self.cortex_queue=CortexProposalQueue(max_len=64, ttl=50)
        self.cortex_workspace_k=2
        self.cortex_max_calls=int(max(0,cortex_max_calls))
        self.cortex_window=int(max(5,cortex_window))
        self.cortex_min_interval=int(max(1,cortex_min_interval))
        self.cortex_trigger=float(np.clip(cortex_trigger,0.1,0.95))
        self._cortex_call_times=collections.deque(maxlen=128)
        self._last_cortex_call=-999
        self._last_cortex_score=0.0
        self._last_cortex_response=None
        self._cortex_bias_vec=None
        self._cortex_bias_conf=0.0
        self._cortex_bias_t=-999
        self._cortex_action_bias=None
        self._cortex_suppress_error=False
        self._avg_error_ema=1.0
        self._cortex_refractory_until=-1
        self._last_cortex_conf_eff=0.0
        self.goal_tokens=[]
        if cortex_bridge is not None:
            if isinstance(cortex_bridge, str):
                if CortexBridge is not None and ProcessCortexBackend is not None:
                    backend = ProcessCortexBackend([cortex_bridge], timeout_s=6.0, fallback=HeuristicCortexBackend())
                    self.cortex_bridge = CortexBridge(max_prompt_tokens=int(cortex_max_prompt),
                                                      max_new_tokens=int(cortex_max_new),
                                                      vocab=256,
                                                      backend=backend)
                else:
                    self.cortex_bridge = None
                    self.cortex_enabled = False
            else:
                self.cortex_bridge=cortex_bridge
        elif CortexBridge is not None:
            self.cortex_bridge=CortexBridge(max_prompt_tokens=int(cortex_max_prompt),
                                            max_new_tokens=int(cortex_max_new),
                                            vocab=256)
        else:
            self.cortex_bridge=None

        # GW→action coupling
        self.W_GW_to_act=self.rng.normal(0,0.05,size=(self.n_actions,self.gw_dim))
        self._gw_to_act_enabled=True; self._gw_to_act_gain=0.0

        # qualia & introspection
        self.qualia=QualiaTrace(maxlen=1024)
        self.introspector=IntrospectionHead(self.A_E,self.M_E,self.gw_dim,rng=self.rng)
        self._last_encoded=None; self._surprise_ema=0.0; self._entropy_ema=0.0; self._error_trend=0.0

        # structural plasticity
        self._sp_period_base=200
        self._sp_period=self._sp_period_base; self._sp_meta={}; self._sp_usage={}; self._sp_percentile=30; self._sp_min_age=5; self._sp_max_resets=3

        # embodied feedback and autobiographical state
        self.embodiment_enabled=bool(embodiment_enabled)
        self.body_pos=np.zeros(2,float); self.body_vel=np.zeros(2,float); self.body_heading=0.0
        self.interoception=np.zeros(4,float); self._last_body_vec=np.zeros(self.input_size,float)
        self.W_body_encode=self.rng.normal(0,0.05,size=(self.input_size,10))
        self.W_body_motor=self.rng.normal(0,0.03,size=(2, self.M_E + self.wm_dim + 4))
        dirs=np.array([[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]],float)
        self._action_vectors=np.zeros((self.max_n_actions,2),float)
        for i in range(self.max_n_actions):
            v=dirs[i % len(dirs)]
            self._action_vectors[i]=v/(np.linalg.norm(v)+1e-8)
        self._action_vectors[self.NOOP_IDX]=0.0
        self.autobiographical_log=collections.deque(maxlen=4096)
        self._current_task_id=0; self._last_input_vec=np.zeros(self.input_size,float); self._last_mem_cue=np.zeros(self.input_size,float)
        # Dynamic task profiling: avoid hardcoding internal learning to 3 fixed tasks.
        self.max_task_profiles=int(max(8, min(64, 24)))
        self._task_name_to_profile={}
        self._task_profile_to_name={}
        self._task_rawid_to_profile={}
        self._next_task_profile=0
        for i, name in enumerate(('goal_nav','key_door','cue_choice')):
            self._register_task_profile(i, task_name=name, raw_id=i)
        self.ltm=LongTermMemory(cue_dim=self.input_size, action_dim=self.n_actions, capacity=6000, topk=8, rng=self.rng)
        self.relmem=RelationalMemoryGraph(cue_dim=self.input_size, action_dim=self.n_actions, capacity=12000, neighbor_k=6, topk=10, rng=self.rng)
        self.world_model=WorldModelPlanner(obs_dim=self.input_size,
                                           latent_dim=min(128,max(24,self.A_E//2)),
                                           action_dim=self.n_actions,
                                           horizon=4, rollouts=48, lr=0.003, rng=self.rng)
        self._planner_goal=np.zeros(self.input_size,float)
        self._planner_last={'action_bias':np.zeros(self.n_actions,float),'scores':np.zeros(self.n_actions,float),'confidence':0.0}
        self._wm_prev_cue=None; self._wm_prev_action=0
        self.W_social=self.rng.normal(0,0.03,size=(self.n_actions,self.input_size))
        self.W_lang_act=self.rng.normal(0,0.02,size=(self.n_actions,self.input_size))
        self.social_demo=collections.deque(maxlen=1024)
        self.social_lr=0.025; self.social_decay=0.999
        self.language_lr=0.018
        self._pending_demo_action=None; self._pending_demo_conf=1.0
        self._social_last={'confidence':0.0,'buffer_len':0}
        self._language_last={'confidence':0.0,'instruction':''}
        self._instruction_text=""; self._instruction_vec=np.zeros(self.input_size,float)
        self._env_ctx={}; self._prev_env_ctx={}; self._env_obs_conf=0.0
        # affordance model (parietal-premotor style action feasibility gate)
        self._aff_ctx_dim=28
        self.W_aff=self.rng.normal(0,0.05,size=(self.n_actions,self._aff_ctx_dim))
        self.b_aff=np.zeros(self.n_actions,float)
        if self.n_actions > 4:
            self.b_aff[4]= -0.8   # use-tool prior
        if self.n_actions > 5:
            self.b_aff[5]= -0.4   # plan-tool prior
        self.aff_lr=0.02; self.aff_decay=0.9993
        self._last_aff_ctx=np.zeros(self._aff_ctx_dim,float); self._last_aff=np.ones(self.n_actions,float)*0.5
        self._uncertainty_ema=1.0
        # hierarchical options (cortico-basal ganglia style action programs)
        self.n_options=8
        self.OPT_EXPLORE=0; self.OPT_NAV_GOAL=1; self.OPT_NAV_KEY=2; self.OPT_NAV_DOOR=3
        self.OPT_USE_TOOL=4; self.OPT_PLAN=5; self.OPT_CUE_A=6; self.OPT_CUE_B=7
        self._opt_ctx_dim=20
        self.W_opt=self.rng.normal(0,0.05,size=(self.n_options,self._opt_ctx_dim))
        self.b_opt=np.zeros(self.n_options,float)
        self.W_opt_to_act=self.rng.normal(0,0.04,size=(self.n_options,self.n_actions))
        self.option_lr=0.035; self.option_trace_lambda=0.92
        self.current_option=self.OPT_EXPLORE; self.option_age=0; self.option_min_dwell=3
        self._option_last_probs=np.ones(self.n_options,float)/float(self.n_options)
        self.option_trace=collections.deque(maxlen=192); self.option_credit_trace=collections.deque(maxlen=128)
        self._cue_memory=-1; self._cue_memory_conf=0.0
        # belief-driven utility inference (reward weights + shift sensitivity)
        self._utility_dim=10
        self.utility_feature_names=(
            'bias','move','progress','key_gain','door_gain','cue_info',
            'tool_effect','plan_effect','terminal_success','effort'
        )
        base_utility=np.array([0.00,0.12,0.42,0.58,0.62,0.06,0.26,0.18,0.90,-0.18],float)
        self.utility_weights=np.tile(base_utility,(self.max_task_profiles,1))
        self.utility_var=np.ones((self.max_task_profiles,self._utility_dim),float)*0.80
        self.utility_lr=0.06; self.utility_decay=0.999
        self._utility_task_err_ema=np.zeros(self.max_task_profiles,float)
        self._utility_shift_ema=np.zeros(self.max_task_profiles,float)
        self._last_utility_features=np.zeros(self._utility_dim,float)
        self._last_utility_bias=np.zeros(self.n_actions,float)
        self._last_utility_pred=0.0; self._last_utility_err=0.0; self._last_utility_conf=0.0
        # posterior over cue reliability in delayed-cue tasks
        self._cue_reliability_alpha=5.0; self._cue_reliability_beta=2.0
        self._cue_episode_seen=False; self._cue_episode_id=-1; self._cue_episode_strength=0.0
        # tool/motion inverse models (cerebellar-like)
        self._inv_ctx_dim=16
        self.W_inv_move=self.rng.normal(0,0.05,size=(min(4,self.n_actions),self._inv_ctx_dim))
        self.W_inv_tool=self.rng.normal(0,0.05,size=(2,self._inv_ctx_dim))
        self.inv_lr=0.018
        self._last_inv_ctx=np.zeros(self._inv_ctx_dim,float)
        # symbolic grounding memory (language to latent concepts/action priors)
        self.symbol_dim=80
        self.W_symbol_act=self.rng.normal(0,0.04,size=(self.n_actions,self.symbol_dim))
        self.W_symbol_goal=self.rng.normal(0,0.04,size=(self.input_size,self.symbol_dim))
        self.symbol_lr=0.015; self._symbol_decay=0.995
        self._symbol_state=np.zeros(self.symbol_dim,float); self._last_tokens=[]; self._last_text=""
        self._symbol_vocab=collections.Counter()
        # delayed credit traces
        self.actor_trace=collections.deque(maxlen=256); self.actor_trace_lambda=0.93
        self._external_td_ema=0.0; self._last_external_reward=0.0
        self._external_return_ema=0.0
        self._pending_external_td=None
        self._pending_option=self.OPT_EXPLORE
        self._pending_opt_ctx=np.zeros(self._opt_ctx_dim,float)
        # action efficacy tracking for tool/planner utility (goal: effective tool use, not logging only)
        self.action_usage_ema=np.zeros(self.n_actions,float)
        self.action_effective_ema=np.zeros(self.n_actions,float)
        self.action_return_ema=np.zeros(self.n_actions,float)
        self._last_tool_plan_bias=np.zeros(self.n_actions,float)
        self.transfer_task_bank={}
        self.transfer_blend=0.08
        self._last_task_switch_t=-10**9
        self._last_task_id_seen=int(getattr(self,'_current_task_id',0))
        # object-centric causal model (lightweight structural world dynamics)
        self.object_slots={
            'agent':np.zeros(4,float),   # x,y,vx,vy
            'goal':np.zeros(2,float),    # dx,dy
            'door':np.zeros(3,float),    # near, open, tool_success
            'key':np.zeros(2,float),     # has_key, progress_to_key proxy
            'cue':np.zeros(3,float),     # vis,a,b
        }
        self._causal_ctx_dim=18
        self.W_causal=self.rng.normal(0,0.04,size=(self.n_actions,self._causal_ctx_dim))
        self.b_causal=np.zeros(self.n_actions,float)
        self.causal_lr=0.015
        self.causal_edge_counts=np.zeros((self.n_actions,6),float)
        self.causal_edge_values=np.zeros((self.n_actions,6),float)
        self._last_causal_ctx=np.zeros(self._causal_ctx_dim,float)
        self._last_object_vec=np.zeros(14,float)
        self._counterfactual_gain=0.0
        # compositional planning programs (task scripts -> option priors)
        self.plan_vocab=('explore','seek_key','seek_door','unlock_door','seek_goal','remember_cue','choose_goal_a','choose_goal_b')
        self.n_plan_tokens=len(self.plan_vocab)
        self.plan_library={
            0:['seek_goal'],
            1:['seek_key','seek_door','unlock_door','seek_goal'],
            2:['remember_cue','seek_goal'],
        }
        self.plan_stack=collections.deque(maxlen=16)
        self.plan_trace=collections.deque(maxlen=256)
        self.active_plan_token='explore'
        self.plan_stage_idx=0
        self.plan_replan_interval=8
        self.plan_age=0
        self._plan_ctx_dim=16
        self.W_plan_gate=self.rng.normal(0,0.04,size=(self.n_plan_tokens,self._plan_ctx_dim))
        self.W_plan_to_opt=self.rng.normal(0,0.05,size=(self.n_plan_tokens,self.n_options))
        self._last_plan_bias=np.zeros(self.n_actions,float)
        # richer episodic traces (event-level memory with temporal tags)
        self.episodic_events=collections.deque(maxlen=8192)
        self.episodic_success=collections.deque(maxlen=2048)
        self._episodic_ctx_dim=18
        self.W_epi_value=self.rng.normal(0,0.03,size=(self.n_actions,self._episodic_ctx_dim))
        self.episodic_lr=0.01
        self.episodic_retrieval_k=16
        self._last_epi_bias=np.zeros(self.n_actions,float)
        self._last_epi_conf=0.0
        # self-model / metacognition
        self.self_model={
            'uncertainty':1.0,
            'confidence':0.0,
            'tool_precision':0.0,
            'plan_precision':0.0,
            'learning_progress':0.0,
            'competence_goal_nav':0.35,
            'competence_key_door':0.20,
            'competence_cue_choice':0.20,
        }
        self.self_model_lr=0.03
        self.strategy_values=np.zeros(5,float)  # habit/model/tool/social/explore
        self._last_strategy_idx=4
        # developmental curriculum (capability unlock)
        self.curriculum_phase=0
        self.capability_scales={
            'causal':0.5,'planning':0.5,'social':0.45,'active_perception':0.45,
            'episodic':0.55,'experts':0.50,'belief_utility':0.55,
        }
        self.phase_age_thresholds=(1200,7000,22000)
        self.phase_perf_thresholds=(0.45,0.62,0.78)
        # social cognition / teacher-intent inference
        self.teacher_intent=np.zeros(self.input_size,float)
        self.teacher_conf=0.0
        self.social_goal_memory=collections.deque(maxlen=128)
        self.W_tom_act=self.rng.normal(0,0.03,size=(self.n_actions,self.input_size))
        self.tom_lr=0.01
        # active perception (uncertainty-directed sensing and exploration)
        self.state_visit_counts=collections.Counter()
        self.uncertainty_map=collections.defaultdict(float)
        self._active_ctx_dim=10
        self.W_active=self.rng.normal(0,0.03,size=(self.n_actions,self._active_ctx_dim))
        self.active_lr=0.01
        self._last_active_bias=np.zeros(self.n_actions,float)
        # robust homeostatic objective / allostatic load
        self.homeo_setpoints={'energy':0.60,'sleep_pressure':0.30,'stress':0.30,'inflammation':0.08,'uncertainty':0.25}
        self.homeo_integrator=np.zeros(5,float)
        self._allostatic_error=0.0
        self.homeo_lr=0.01
        # scale/diversity proxy: sparse expert mixture head
        self.n_experts=4
        self._expert_ctx_dim=16
        self.W_expert_gate=self.rng.normal(0,0.04,size=(self.n_experts,self._expert_ctx_dim))
        self.b_expert_gate=np.zeros(self.n_experts,float)
        self.W_expert_act=self.rng.normal(0,0.03,size=(self.n_experts,self.n_actions,self.M_E))
        self.expert_usage=np.zeros(self.n_experts,float)
        self._last_expert_probs=np.ones(self.n_experts,float)/float(self.n_experts)
        self._last_expert_bias=np.zeros(self.n_actions,float)
        # continual learning stabilizers (EWC-like anchors)
        self.fisher_action=np.zeros_like(self.action_weights)
        self.fisher_avoid=np.zeros_like(self.avoid_weights)
        self.anchor_action=self.action_weights.copy()
        self.anchor_avoid=self.avoid_weights.copy()
        self.consolidation_strength=8e-4
        self.fisher_decay=0.995
        self._consolidation_ema=0.0
        self.task_perf_ema=np.ones(self.max_task_profiles,float)*0.25
        self._task_last_seen=np.zeros(self.max_task_profiles,int)
        # autonomous goal formation (open-ended objective layer)
        self.goal_bank=collections.deque(maxlen=512)
        self.autonomous_goal=np.zeros(self.input_size,float)
        self.autonomous_goal_conf=0.0
        self.goal_age=0
        self.goal_switch_interval=16
        self.goal_lr=0.012
        self.W_goal_act=self.rng.normal(0,0.03,size=(self.n_actions,self.input_size))
        self._last_goal_bias=np.zeros(self.n_actions,float)
        self.goal_progress_ema=0.0
        # concept abstraction memory (symbolic-semantic action priors)
        self.n_concepts=96
        self.concept_dim=48
        self.concept_embeddings=np.zeros((self.n_concepts,self.concept_dim),float)
        self.concept_counts=np.zeros(self.n_concepts,float)
        self.concept_action_values=np.zeros((self.n_concepts,self.n_actions),float)
        self.concept_lr=0.02
        self._last_concept_ids=[]
        self._last_concept_bias=np.zeros(self.n_actions,float)
        # OOD detector / context novelty guard
        self.task_centroids=np.zeros((self.max_task_profiles,self.input_size),float)
        self.task_cov_ema=np.ones((self.max_task_profiles,self.input_size),float)*0.25
        self.task_embed_count=np.zeros(self.max_task_profiles,float)
        self.ood_lr=0.01
        self._ood_score=0.0
        # safety monitor + explainability
        self.safety_enabled=True
        self.safety_risk_threshold=0.68
        self.safety_tool_penalty=1.15
        self.safety_plan_penalty=1.00
        self.safety_noop_bonus=0.40
        self._safety_interventions=0
        self._last_safety={'risk':0.0,'intervened':False,'components':{}}
        self._last_action_explanation={}
        # recursive self-improvement loop
        self.self_improve_interval=240
        self.self_improve_rate=0.04
        self.self_improve_history=collections.deque(maxlen=256)
        self._self_improve_last_t=-10**9
        self._ltm_last={'action_bias':np.zeros(self.n_actions,float),'vector':np.zeros(self.input_size,float),'value':0.0,'novelty':1.0,'confidence':0.0,'indices':[]}
        self._rel_last={'action_bias':np.zeros(self.n_actions,float),'context':np.zeros(self.input_size,float),'confidence':0.0,'indices':[]}
        self.ltm_store_stride=5
        self.ltm_td_store_thresh=0.15
        self.ltm_novelty_store_thresh=0.30
        self._ltm_last_store_t=-10**9
        self._ensure_task_array_shapes()

        # finalize
        self.enable_auto_modulation=False
        self.modulate_system_state()
        self.hidden_state=self.rA.copy(); self.last_pred_action=1
        self._wm_prev_action=int(self.last_pred_action)

    # ---------- modulation ----------
    def _effective_da(self):
        t = float(self.tonic['dopamine'])
        p = float(self.phasic.get('dopamine', 0.0))
        z = 2.2*(t - 0.5) + 1.5*p
        return float(_sigmoid(z))

    def _circadian_val(self):
        phase=2*pi*((self.current_time % self.circadian_period)/float(self.circadian_period))
        return 0.5+0.5*sin(phase)

    def _development_tick(self):
        self.age_steps += 1
        if self.age_steps < self.critical_period_steps:
            self.development_stage='critical'
            self.dev_plasticity_boost=1.35
            self.dev_noise_factor=1.12
            period_mult=0.70
        elif self.age_steps < self.adolescent_period_steps:
            self.development_stage='adolescent'
            self.dev_plasticity_boost=1.12
            self.dev_noise_factor=1.03
            period_mult=0.95
        else:
            self.development_stage='adult'
            self.dev_plasticity_boost=0.95
            self.dev_noise_factor=0.92
            period_mult=1.25
        self._sp_period=max(60,int(self._sp_period_base*period_mult))
        self._curriculum_tick()

    def _update_systemic_regulators(self, circ: float):
        stress=float(np.clip(0.45*self.sleep_pressure + 0.35*np.tanh(self.avg_error) + 0.20*(1.0-circ), 0.0, 1.0))
        self.hormones['cortisol']=float(np.clip(0.985*self.hormones['cortisol'] + 0.015*(0.25 + 0.7*stress), 0.0, 1.5))
        self.hormones['adrenaline']=float(np.clip(0.96*self.hormones['adrenaline'] + 0.04*(0.25 + 0.7*stress), 0.0, 1.5))
        self.hormones['melatonin']=float(np.clip(0.97*self.hormones['melatonin'] + 0.03*(0.15 + 0.85*(1.0-circ)), 0.0, 1.5))
        hunger=float(np.clip(0.6*(0.5-self.energy_avg) + 0.4*(0.5-self.tonic.get('dopamine',0.5)), -1.0, 1.0))
        self.hormones['ghrelin']=float(np.clip(0.97*self.hormones['ghrelin'] + 0.03*(0.5+0.5*hunger), 0.0, 1.5))

        infl_target=float(np.clip(0.20*stress + 0.25*np.tanh(self._surprise_ema) + 0.20*(1.0-self.vascular['oxygen']) - 0.15*self.hormones['melatonin'], 0.0, 1.0))
        self.immune['inflammation']=float(np.clip(0.995*self.immune['inflammation'] + 0.005*infl_target, 0.0, 1.0))

        flow_target=float(np.clip(0.50 + 0.30*self.hormones['adrenaline'] - 0.20*self.immune['inflammation'], 0.1, 1.4))
        oxy_target=float(np.clip(0.55 + 0.35*flow_target - 0.25*self.immune['inflammation'], 0.1, 1.4))
        self.vascular['flow']=float(np.clip(0.98*self.vascular['flow'] + 0.02*flow_target, 0.1, 1.4))
        self.vascular['oxygen']=float(np.clip(0.98*self.vascular['oxygen'] + 0.02*oxy_target, 0.1, 1.4))

        astro_target=float(np.clip(0.60 + 0.20*self.vascular['oxygen'] - 0.25*self.immune['inflammation'], 0.1, 1.3))
        micro_target=float(np.clip(0.08 + 0.45*self.immune['inflammation'], 0.0, 1.2))
        myelin_target=float(np.clip(0.55 + 0.35*(1.0-self.immune['inflammation']) + 0.15*(1.0-self.sleep_pressure), 0.1, 1.4))
        self.glia['astrocyte']=float(np.clip(0.98*self.glia['astrocyte'] + 0.02*astro_target, 0.1, 1.4))
        self.glia['microglia']=float(np.clip(0.98*self.glia['microglia'] + 0.02*micro_target, 0.0, 1.4))
        self.glia['myelin']=float(np.clip(0.999*self.glia['myelin'] + 0.001*myelin_target, 0.1, 1.5))

    def _conduction_delay_steps(self):
        my=float(self.glia.get('myelin',0.6)); ox=float(self.vascular.get('oxygen',0.6))
        d=int(round(self.max_conduction_delay*(1.4 - 0.6*my - 0.3*ox)))
        return int(np.clip(d,1,self.max_conduction_delay))

    def _simulate_embodied_feedback(self, action_idx: int):
        if not self.embodiment_enabled:
            self._last_body_vec=np.zeros(self.input_size,float)
            return self._last_body_vec.copy()
        idx=int(np.clip(action_idx,0,max(0,self.n_actions-1)))
        motor_prior=self._action_vectors[idx].copy()
        motor_state=np.concatenate([self.rM, self.wm, self.interoception])
        motor_delta=np.tanh(self.W_body_motor @ motor_state) if self.W_body_motor.shape[1] == motor_state.size else np.zeros(2,float)
        if idx == self.NOOP_IDX:
            motor=np.zeros(2,float)
        else:
            motor=_unit(0.75*motor_prior + 0.25*motor_delta)
        damp=float(np.clip(0.84 + 0.10*self.glia['myelin'] - 0.08*self.immune['inflammation'], 0.60, 0.98))
        vigor=float(np.clip(0.6 + 0.6*self.tonic.get('dopamine',0.5) + 0.3*self.hormones.get('adrenaline',0.35), 0.2, 2.0))
        slip=float(np.clip(0.04 + 0.15*self.immune['inflammation'] + 0.12*(1.0-self.glia['myelin']), 0.0, 0.45))
        noise=slip*self.rng.normal(size=2)
        self.body_vel = damp*self.body_vel + 0.10*vigor*motor + noise
        self.body_pos = np.clip(self.body_pos + self.body_vel, -6.0, 6.0)
        self.body_heading=float(np.arctan2(self.body_vel[1], self.body_vel[0] + 1e-6))
        locomotion=float(np.linalg.norm(self.body_vel))
        metabolic=float(np.clip(0.25 + 0.55*locomotion + 0.20*self.sleep_pressure, 0.0, 1.5))
        pain=float(np.clip(0.2*self.immune['inflammation'] + 0.1*np.tanh(self.avg_error), 0.0, 1.0))
        fatigue=float(np.clip(self.sleep_pressure, 0.0, 1.0))
        satiety=float(np.clip(1.0-self.hormones.get('ghrelin',0.4), 0.0, 1.2))
        self.interoception=0.95*self.interoception + 0.05*np.array([metabolic,pain,fatigue,satiety],float)
        body_raw=np.array([
            self.body_pos[0], self.body_pos[1], self.body_vel[0], self.body_vel[1],
            np.sin(self.body_heading), np.cos(self.body_heading),
            self.interoception[0], self.interoception[1], self.interoception[2], self.interoception[3],
        ], float)
        self._last_body_vec=np.tanh(self.W_body_encode@body_raw)
        return self._last_body_vec.copy()

    def _behavioral_action_drive(self):
        drive=np.zeros(self.n_actions,float)
        nov=float(np.mean(getattr(self.binder,'last_novelty',np.zeros(1))))
        sleep=float(self.sleep_pressure); inflam=float(self.immune.get('inflammation',0.0))
        drive[self.NOOP_IDX]+=0.35*sleep + 0.25*inflam
        if self.n_actions>4: drive[4]+=0.30*nov + 0.15*self.hormones.get('ghrelin',0.4)
        if self.n_actions>5: drive[5]+=0.20*(1.0-sleep)
        if self.n_actions>6: drive[6]+=0.22*self.hormones.get('adrenaline',0.35)
        if self.n_actions>7: drive[7]+=0.18*self.vascular.get('flow',0.5)
        return drive

    def _memory_cue(self, x):
        cue=np.asarray(x,float).ravel()
        if cue.size != self.input_size:
            cue=self._fit_dim_vec(cue, self.input_size)
        if self._last_gw is not None and self._last_gw.size>0:
            gw=self._fit_dim_vec(self._last_gw, self.input_size)
            cue=0.80*cue + 0.20*gw
        if self._last_body_vec is not None and self._last_body_vec.size==self.input_size:
            cue=0.90*cue + 0.10*self._last_body_vec
        if self._instruction_vec is not None and self._instruction_vec.size == self.input_size:
            cue=0.88*cue + 0.12*self._instruction_vec
        if self._planner_goal is not None and self._planner_goal.size == self.input_size and np.linalg.norm(self._planner_goal) > 1e-8:
            cue=0.92*cue + 0.08*self._planner_goal
        try:
            rel=np.asarray(self._rel_last.get('context',np.zeros(self.input_size,float)),float).ravel()
            if rel.size == self.input_size and np.linalg.norm(rel) > 1e-8:
                cue=0.92*cue + 0.08*rel
        except Exception:
            pass
        cue=_layer_norm(cue); _nan_guard(cue,-5,5)
        return cue

    def modulate_system_state(self):
        # circadian and systemic allostasis (endocrine, vascular, immune, glial)
        circ=self._circadian_val()
        self._update_systemic_regulators(circ)

        da=self._effective_da(); ach=self.tonic['acetylcholine']; ser=self.tonic['serotonin']
        ne=self.tonic['norepinephrine'] + 0.10*self.hormones['cortisol'] + 0.08*self.hormones['adrenaline']
        glu=self.tonic['glutamate']; gab=self.tonic['gaba']

        # learning rates & gates
        base_lr=self.base_lr*(0.5+0.7*da); lr=base_lr*self.additional_lr_factor + 0.4*glu - 0.3*gab
        lr *= (1.0 - 0.3*ser)  # 5-HT prunes consolidation a bit
        lr *= self.dev_plasticity_boost
        lr *= (0.70 + 0.55*self.glia['astrocyte'])
        lr *= (1.0 - 0.35*self.immune['inflammation'])
        self.mod_learning_rate=float(np.clip(lr,0.0008,0.35))
        self.mod_recovery_rate=self.recovery_rate*(0.5+ser)
        self.mod_memory_decay=0.01*(1.0-0.35*ach)
        self.g_basal=0.25+0.75*ach; self.g_apical=0.25+0.75*(1.0-ach)
        self.g_inhib_A=0.45+0.55*gab; self.g_inhib_M=0.45+0.55*gab

        # exploration/vigor
        self.precision_gain=(0.6+0.9*ne)*(0.70+0.55*self.vascular['oxygen'])
        self.noise_scale=(0.01+0.035*ne+0.01*da)*self.dev_noise_factor*(1.0+0.35*self.immune['inflammation'])
        self.action_vigor = (0.8 + 0.6*da)*(0.70+0.50*self.vascular['flow'])
        self.action_explore_noise = (0.05 + 0.20*da + 0.08*self.hormones['adrenaline'])*(1.0+0.25*self.dev_noise_factor)
        allostatic=float(np.clip(getattr(self,'_allostatic_error',0.0),0.0,1.5))
        self.precision_gain *= float(np.clip(1.0 - 0.18*allostatic, 0.5, 1.2))
        self.action_explore_noise *= float(np.clip(1.0 + 0.25*allostatic, 0.7, 1.8))

        # patience (time horizon): ↑5-HT → ↑discount; ↑DA → ↓discount
        self.discount = float(np.clip(0.90 + 0.08*ser - 0.05*da + 0.04*self.hormones['melatonin'], 0.84, 0.995))

        self.neuromodulators={'dopamine':da,'acetylcholine':ach,'serotonin':ser,'norepinephrine':np.clip(ne,0.0,1.2),'glutamate':glu,'gaba':gab}

        # cortex refractory quieting: lower urgency + precision temporarily
        if getattr(self, '_cortex_refractory_until', -1) > int(getattr(self, 'current_time', 0)):
            self.tonic['norepinephrine'] = float(np.clip(self.tonic['norepinephrine'] * 0.6, 0.0, 1.2))
            self.neuromodulators['norepinephrine'] = float(np.clip(self.neuromodulators['norepinephrine'] * 0.6, 0.0, 1.2))
            self.precision_gain *= 0.5
            self.noise_scale *= 0.6

    def _tick_oscillations(self): self.theta+=self.theta_w; self.beta+=self.beta_w; self.gamma+=self.gamma_w

    # ---------- cortex bridge ----------
    def set_goal_tokens(self, tokens: Optional[List[int]]):
        if tokens is None:
            self.goal_tokens=[]
        else:
            self.goal_tokens=[int(t) & 0xFF for t in tokens]
        self._planner_goal=self._tokens_to_vec(self.goal_tokens, self.input_size) if self.goal_tokens else np.zeros(self.input_size,float)
        try:
            self.world_model.set_goal(self._planner_goal)
        except Exception:
            pass

    def _set_instruction_goal(self, text: str):
        if not isinstance(text, str):
            return
        self._instruction_text=text
        vec=self.mm._text_to_vec(text, dim=max(96, self.input_size))
        vec=self._fit_dim_vec(vec, self.input_size)
        self._instruction_vec=vec.copy()
        if np.linalg.norm(vec) > 1e-8:
            if np.linalg.norm(self._planner_goal) > 1e-8:
                g=0.75*self._planner_goal + 0.25*vec
            else:
                g=vec.copy()
            g=_layer_norm(g); _nan_guard(g,-5,5)
            self._planner_goal=g
            try:
                self.world_model.set_goal(self._planner_goal)
            except Exception:
                pass

    def _cortex_budget_ok(self):
        if (not self.cortex_enabled) or (self.cortex_bridge is None) or (self.cortex_max_calls <= 0):
            return False
        now=self.current_time
        while self._cortex_call_times and (now - self._cortex_call_times[0]) > self.cortex_window:
            self._cortex_call_times.popleft()
        if (now - self._last_cortex_call) < self.cortex_min_interval:
            return False
        return len(self._cortex_call_times) < self.cortex_max_calls

    def _cortex_trigger_score(self):
        err_level=float(np.clip(self.avg_error/1.5,0.0,1.0))
        err_trend=float(np.clip(0.5 + 0.5*np.tanh(3.0*self._error_trend),0.0,1.0))
        err_term=0.4*err_level + 0.6*err_trend
        ent_term=float(np.clip(self._entropy_ema/1.6,0.0,1.0))
        nov_term=float(np.clip(np.mean(getattr(self.binder,'last_novelty',np.zeros(1))),0.0,1.0))
        ctx_term=float(np.clip(getattr(self,'_ctx_novelty',0.0),0.0,1.0))
        goal_term=1.0 if self.goal_tokens else 0.0
        score=0.35*err_term + 0.25*ent_term + 0.20*nov_term + 0.10*ctx_term + 0.10*goal_term
        return float(np.clip(score,0.0,1.0))

    def _episodic_summary_tokens(self, max_len=24):
        seq=self.cur_seq if self.cur_seq else (self.sequences[-1] if self.sequences else [])
        if not seq: return []
        out=[]
        for (_,act,rew) in seq[-max_len:]:
            base=int(act) & 0x0F
            if rew>0: base |= 0x10
            elif rew<0: base |= 0x20
            out.append(base & 0xFF)
        return out[:max_len]

    def _tokens_to_vec(self, tokens, dim):
        if not tokens or dim<=0: return np.zeros(dim,float)
        v=np.zeros(dim,float)
        for i,t in enumerate(tokens):
            h=(int(t)*1315423911 + i*2654435761) & 0xffffffff
            idx=h % dim
            v[idx] += 1.0 if ((h>>16)&1)==0 else -1.0
        return np.tanh(v/(np.linalg.norm(v)+1e-6))

    def _fit_dim_vec(self, vec, dim):
        if dim<=0: return np.zeros(0,float)
        if vec is None: return np.zeros(dim,float)
        x=np.asarray(vec,float).ravel()
        if x.size==dim: return x
        out=np.zeros(dim,float); n=min(dim,x.size)
        if n>0: out[:n]=x[:n]
        return out

    def _stable_task_hash(self, s):
        h=2166136261
        for ch in str(s):
            h=(h ^ ord(ch))*16777619
            h&=0xFFFFFFFF
        return int(h)

    def _task_profile_limit(self):
        if isinstance(getattr(self,'task_perf_ema',None),np.ndarray) and self.task_perf_ema.ndim == 1 and self.task_perf_ema.size > 0:
            return int(self.task_perf_ema.size)
        return int(max(1, getattr(self,'max_task_profiles',24)))

    def _register_task_profile(self, profile_idx, task_name=None, raw_id=None):
        n=self._task_profile_limit()
        idx=int(np.clip(int(profile_idx),0,max(0,n-1)))
        if not isinstance(getattr(self,'_task_name_to_profile',None),dict):
            self._task_name_to_profile={}
        if not isinstance(getattr(self,'_task_profile_to_name',None),dict):
            self._task_profile_to_name={}
        if not isinstance(getattr(self,'_task_rawid_to_profile',None),dict):
            self._task_rawid_to_profile={}
        if task_name is not None:
            nm=str(task_name).strip()
            if nm:
                self._task_name_to_profile[nm]=idx
                self._task_profile_to_name[idx]=nm
        if raw_id is not None:
            try:
                self._task_rawid_to_profile[int(raw_id)]=idx
            except Exception:
                pass
        self._next_task_profile=max(int(getattr(self,'_next_task_profile',0)), idx+1)
        return idx

    def _task_profile_name(self, tid):
        n=self._task_profile_limit()
        idx=int(np.clip(int(tid),0,max(0,n-1)))
        if isinstance(getattr(self,'_task_profile_to_name',None),dict):
            nm=self._task_profile_to_name.get(idx,None)
            if isinstance(nm,str) and nm:
                return nm
        if idx == 0:
            return 'goal_nav'
        if idx == 1:
            return 'key_door'
        if idx == 2:
            return 'cue_choice'
        return f'task_{idx}'

    def _task_profile_index(self, task_id=None, task_name=None, create=True):
        n=self._task_profile_limit()
        name=str(task_name).strip() if isinstance(task_name,str) and str(task_name).strip() else None
        raw=None
        if task_id is not None:
            try:
                raw=int(task_id)
            except Exception:
                raw=None
        if name and isinstance(getattr(self,'_task_name_to_profile',None),dict):
            idx=self._task_name_to_profile.get(name,None)
            if idx is not None and 0 <= int(idx) < n:
                if raw is not None:
                    self._task_rawid_to_profile[int(raw)]=int(idx)
                return int(idx)
        if raw is not None and isinstance(getattr(self,'_task_rawid_to_profile',None),dict):
            idx=self._task_rawid_to_profile.get(int(raw),None)
            if idx is not None and 0 <= int(idx) < n:
                if name:
                    self._register_task_profile(int(idx), task_name=name, raw_id=raw)
                return int(idx)
        if raw is not None and raw in (0,1,2) and raw < n:
            default_name=('goal_nav','key_door','cue_choice')[int(raw)]
            return self._register_task_profile(int(raw), task_name=(name or default_name), raw_id=raw)
        if not create:
            cur=int(getattr(self,'_current_task_id',0))
            return int(np.clip(cur,0,max(0,n-1)))
        used=set()
        if isinstance(getattr(self,'_task_profile_to_name',None),dict):
            for k in self._task_profile_to_name.keys():
                try:
                    kk=int(k)
                except Exception:
                    continue
                if 0 <= kk < n:
                    used.add(kk)
        idx=None
        start=int(getattr(self,'_next_task_profile',0))
        for off in range(n):
            cand=(start + off) % max(1,n)
            if cand not in used:
                idx=int(cand)
                break
        if idx is None:
            key=name if name else (f'id:{raw}' if raw is not None else f'anon:{self.current_time}')
            idx=int(self._stable_task_hash(key) % max(1,n))
        return self._register_task_profile(idx, task_name=name, raw_id=raw)

    def _competence_key(self, tid):
        t=int(max(0,tid))
        if t == 0:
            return 'competence_goal_nav'
        if t == 1:
            return 'competence_key_door'
        if t == 2:
            return 'competence_cue_choice'
        return f'competence_profile_{t}'

    def _ensure_task_array_shapes(self):
        n=int(max(1,getattr(self,'max_task_profiles',24)))
        base=np.array([0.00,0.12,0.42,0.58,0.62,0.06,0.26,0.18,0.90,-0.18],float)
        if not isinstance(getattr(self,'utility_weights',None),np.ndarray) or self.utility_weights.ndim != 2 or self.utility_weights.shape[1] != int(getattr(self,'_utility_dim',10)):
            self.utility_weights=np.tile(base,(n,1))
        elif self.utility_weights.shape[0] != n:
            old=np.asarray(self.utility_weights,float)
            nw=np.tile(base,(n,1))
            m=min(n, old.shape[0]); nw[:m,:]=old[:m,:]
            self.utility_weights=nw
        if not isinstance(getattr(self,'utility_var',None),np.ndarray) or self.utility_var.shape != self.utility_weights.shape:
            self.utility_var=np.ones_like(self.utility_weights,float)*0.80
        for nm, fill in (('_utility_task_err_ema',0.0),('_utility_shift_ema',0.0),('task_embed_count',0.0),('task_perf_ema',0.25)):
            arr=getattr(self,nm,None)
            if not isinstance(arr,np.ndarray) or arr.ndim != 1 or arr.size != n:
                out=np.ones(n,float)*float(fill)
                if isinstance(arr,np.ndarray) and arr.ndim == 1 and arr.size > 0:
                    m=min(n,arr.size); out[:m]=np.asarray(arr[:m],float)
                setattr(self,nm,out)
        arr=getattr(self,'_task_last_seen',None)
        if not isinstance(arr,np.ndarray) or arr.ndim != 1 or arr.size != n:
            out=np.zeros(n,int)
            if isinstance(arr,np.ndarray) and arr.ndim == 1 and arr.size > 0:
                m=min(n,arr.size); out[:m]=np.asarray(arr[:m],int)
            self._task_last_seen=out
        for nm, fill in (('task_centroids',0.0),('task_cov_ema',0.25)):
            arr=getattr(self,nm,None)
            ok=isinstance(arr,np.ndarray) and arr.ndim == 2 and arr.shape == (n,self.input_size)
            if not ok:
                out=np.ones((n,self.input_size),float)*float(fill)
                if fill == 0.0:
                    out.fill(0.0)
                if isinstance(arr,np.ndarray) and arr.ndim == 2 and arr.size > 0:
                    r=min(n,arr.shape[0]); c=min(self.input_size,arr.shape[1]); out[:r,:c]=np.asarray(arr[:r,:c],float)
                setattr(self,nm,out)
        if not isinstance(getattr(self,'_task_name_to_profile',None),dict):
            self._task_name_to_profile={}
        if not isinstance(getattr(self,'_task_profile_to_name',None),dict):
            self._task_profile_to_name={}
        if not isinstance(getattr(self,'_task_rawid_to_profile',None),dict):
            self._task_rawid_to_profile={}
        # prune invalid mappings
        self._task_name_to_profile={str(k):int(v) for (k,v) in self._task_name_to_profile.items() if isinstance(v,(int,np.integer)) and 0 <= int(v) < n}
        self._task_profile_to_name={int(k):str(v) for (k,v) in self._task_profile_to_name.items() if isinstance(k,(int,np.integer)) and 0 <= int(k) < n and isinstance(v,str)}
        self._task_rawid_to_profile={int(k):int(v) for (k,v) in self._task_rawid_to_profile.items() if isinstance(v,(int,np.integer)) and 0 <= int(v) < n}
        for i,name in enumerate(('goal_nav','key_door','cue_choice')):
            if i < n:
                self._register_task_profile(i, task_name=name, raw_id=i)
        self._next_task_profile=max(int(getattr(self,'_next_task_profile',0)), max(self._task_profile_to_name.keys(), default=-1)+1)

    def _parse_env_context(self, obs_vec):
        cur_tid=int(getattr(self,'_current_task_id',0))
        cur_name=self._task_profile_name(cur_tid)
        ctx={
            'ax':0.0,'ay':0.0,'vel_x':0.0,'vel_y':0.0,'goal_dx':0.0,'goal_dy':0.0,'dist':0.0,
            'wall_up':0.0,'wall_right':0.0,'wall_down':0.0,'wall_left':0.0,
            'task_id':int(cur_tid),
            'task_goal_nav':0.0,'task_key_door':0.0,'task_cue_choice':0.0,
            'has_key':0.0,'door_open':0.0,'near_door':0.0,
            'cue_a':0.0,'cue_b':0.0,'cue_vis':0.0,'cue_id':-1,
            'plan_hint_x':0.0,'plan_hint_y':0.0,'plan_mag':0.0,
            'last_tool_success':0.0,'progress':0.0,'step_frac':0.0,'last_reward':0.0,
            'open_neighbors':1.0,'task_name':str(cur_name),
        }
        v=np.asarray(obs_vec,float).ravel()
        if v.size >= 26:
            ctx['ax']=float(v[0]); ctx['ay']=float(v[1]); ctx['vel_x']=float(v[2]); ctx['vel_y']=float(v[3])
            ctx['goal_dx']=float(v[4]); ctx['goal_dy']=float(v[5]); ctx['dist']=float(np.clip(v[6],0.0,2.0))
            ctx['wall_up']=float(np.clip(v[7],0.0,1.0)); ctx['wall_right']=float(np.clip(v[8],0.0,1.0))
            ctx['wall_down']=float(np.clip(v[9],0.0,1.0)); ctx['wall_left']=float(np.clip(v[10],0.0,1.0))
            task_logits=np.asarray(v[11:14],float)
            if task_logits.size==3 and np.max(task_logits) > 0.0:
                raw_tid=int(np.argmax(task_logits))
                raw_name=('goal_nav','key_door','cue_choice')[raw_tid]
                ctx['task_id']=self._task_profile_index(task_id=raw_tid, task_name=raw_name, create=True)
                ctx['task_name']=self._task_profile_name(ctx['task_id'])
            ctx['task_goal_nav']=float(v[11]); ctx['task_key_door']=float(v[12]); ctx['task_cue_choice']=float(v[13])
            ctx['has_key']=float(np.clip(v[14],0.0,1.0)); ctx['door_open']=float(np.clip(v[15],0.0,1.0)); ctx['near_door']=float(np.clip(v[16],0.0,1.0))
            ctx['cue_a']=float(np.clip(v[17],0.0,1.0)); ctx['cue_b']=float(np.clip(v[18],0.0,1.0)); ctx['cue_vis']=float(np.clip(v[19],0.0,1.0))
            if ctx['cue_a'] > 0.5: ctx['cue_id']=0
            elif ctx['cue_b'] > 0.5: ctx['cue_id']=1
            ctx['plan_hint_x']=float(np.clip(v[20],-1.0,1.0)); ctx['plan_hint_y']=float(np.clip(v[21],-1.0,1.0))
            ctx['plan_mag']=float(np.sqrt(ctx['plan_hint_x']*ctx['plan_hint_x'] + ctx['plan_hint_y']*ctx['plan_hint_y']))
            ctx['last_tool_success']=float(np.clip(v[22],0.0,1.0))
            ctx['progress']=float(np.clip(v[23],-1.0,1.0))
            ctx['step_frac']=float(np.clip(v[24],0.0,1.0))
            ctx['last_reward']=float(np.clip(v[25],-2.0,2.0))
            closed=ctx['wall_up'] + ctx['wall_right'] + ctx['wall_down'] + ctx['wall_left']
            ctx['open_neighbors']=float(np.clip((4.0 - closed) / 4.0, 0.0, 1.0))
        elif v.size > 0:
            n=min(v.size, self.input_size)
            vv=np.zeros(self.input_size,float); vv[:n]=v[:n]
            ctx['dist']=float(np.clip(np.linalg.norm(vv[:2]),0.0,2.0))
            ctx['progress']=float(np.clip(v[-1],-1.0,1.0))
        tid=self._task_profile_index(task_id=ctx.get('task_id',cur_tid), task_name=ctx.get('task_name',cur_name), create=True)
        ctx['task_id']=int(tid)
        ctx['task_name']=self._task_profile_name(tid)
        # Keep backward-compatible task one-hot hints if not explicitly provided.
        if abs(float(ctx.get('task_goal_nav',0.0))) + abs(float(ctx.get('task_key_door',0.0))) + abs(float(ctx.get('task_cue_choice',0.0))) < 1e-6:
            nm=str(ctx.get('task_name','')).lower()
            if ('goal_nav' in nm) or ('nav' in nm and 'door' not in nm):
                ctx['task_goal_nav']=1.0
            elif ('key_door' in nm) or ('door' in nm) or ('key' in nm):
                ctx['task_key_door']=1.0
            elif ('cue_choice' in nm) or ('cue' in nm) or ('memory' in nm):
                ctx['task_cue_choice']=1.0
        return ctx

    def _env_state_key(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        tid=int(c.get('task_id',0))
        ax=int(round(10.0*float(c.get('ax',0.0))))
        ay=int(round(10.0*float(c.get('ay',0.0))))
        dx=int(round(8.0*float(c.get('goal_dx',0.0))))
        dy=int(round(8.0*float(c.get('goal_dy',0.0))))
        hk=int(float(c.get('has_key',0.0)) > 0.5)
        do=int(float(c.get('door_open',0.0)) > 0.5)
        cv=int(float(c.get('cue_vis',0.0)) > 0.5)
        return (tid,ax,ay,dx,dy,hk,do,cv)

    def _update_object_model(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        self.object_slots['agent']=np.array([
            float(c.get('ax',0.0)), float(c.get('ay',0.0)),
            float(c.get('vel_x',0.0)), float(c.get('vel_y',0.0)),
        ], float)
        self.object_slots['goal']=np.array([
            float(c.get('goal_dx',0.0)), float(c.get('goal_dy',0.0)),
        ], float)
        self.object_slots['door']=np.array([
            float(c.get('near_door',0.0)), float(c.get('door_open',0.0)), float(c.get('last_tool_success',0.0)),
        ], float)
        self.object_slots['key']=np.array([
            float(c.get('has_key',0.0)), float(np.clip(0.6-c.get('dist',0.0),-1.0,1.0)),
        ], float)
        self.object_slots['cue']=np.array([
            float(c.get('cue_vis',0.0)), float(c.get('cue_a',0.0)), float(c.get('cue_b',0.0)),
        ], float)
        self._last_object_vec=np.concatenate([
            self.object_slots['agent'],
            self.object_slots['goal'],
            self.object_slots['door'],
            self.object_slots['key'],
            self.object_slots['cue'],
        ]).astype(float)

    def _causal_context(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        base=np.array([
            1.0,
            float(c.get('task_goal_nav',0.0)),
            float(c.get('task_key_door',0.0)),
            float(c.get('task_cue_choice',0.0)),
            float(c.get('dist',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('has_key',0.0)),
            float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)),
            float(c.get('cue_vis',0.0)),
            float(c.get('cue_a',0.0)),
            float(c.get('cue_b',0.0)),
            float(c.get('plan_mag',0.0)),
            float(c.get('open_neighbors',1.0)),
            float(np.clip(self._uncertainty_ema,0.0,2.0)),
            float(self._allostatic_error),
            float(c.get('vel_x',0.0)),
            float(c.get('vel_y',0.0)),
        ], float)
        if base.size != self._causal_ctx_dim:
            base=self._fit_dim_vec(base, self._causal_ctx_dim)
        return base

    def _counterfactual_bias(self, ctx):
        cctx=self._causal_context(ctx)
        self._last_causal_ctx=cctx.copy()
        pred=np.tanh(self.W_causal @ cctx + self.b_causal)
        edges=np.asarray(self.causal_edge_values,float)
        if edges.shape[0] != self.n_actions:
            e=np.zeros((self.n_actions,6),float)
            n=min(self.n_actions,edges.shape[0]); m=min(6,edges.shape[1] if edges.ndim==2 else 0)
            if n>0 and m>0:
                e[:n,:m]=edges[:n,:m]
            edges=e
        tid=self._utility_task_index(ctx)
        uw=np.asarray(getattr(self,'utility_weights',np.zeros((1,10),float)),float)
        if uw.ndim != 2 or uw.shape[1] < 10:
            w=np.array([0.0,0.12,0.42,0.58,0.62,0.06,0.26,0.18,0.90,-0.18],float)
        else:
            w=uw[int(np.clip(tid,0,uw.shape[0]-1))]
        effort=np.ones(self.n_actions,float)*w[9]
        if self.n_actions > 4:
            effort[4] *= 1.30
        if self.n_actions > 5:
            effort[5] *= 1.25
        if 0 <= self.NOOP_IDX < self.n_actions:
            effort[self.NOOP_IDX] *= 0.70
        edge_gain=(
            w[1]*(2.0*edges[:,0]-1.0) + w[2]*edges[:,1] + w[3]*edges[:,2] +
            w[4]*edges[:,3] + w[5]*edges[:,4] + w[6]*edges[:,5] + effort
        )
        bias=pred + np.tanh(edge_gain)
        self._counterfactual_gain=float(np.clip(self.capability_scales.get('causal',0.5),0.2,1.0))
        return self._counterfactual_gain*bias

    def _info_flag(self, info, name):
        if info is None:
            return False
        if isinstance(info,dict):
            return bool(info.get(name,False))
        return bool(getattr(info,name,False))

    def _utility_task_index(self, ctx=None):
        if isinstance(ctx,dict):
            return int(self._task_profile_index(task_id=ctx.get('task_id',None), task_name=ctx.get('task_name',None), create=True))
        return int(self._task_profile_index(task_id=getattr(self,'_current_task_id',0), task_name=None, create=True))

    def _cue_reliability(self):
        a=float(getattr(self,'_cue_reliability_alpha',1.0))
        b=float(getattr(self,'_cue_reliability_beta',1.0))
        return float(np.clip(a/(a+b+1e-8), 0.01, 0.99))

    def _utility_feedback_features(self, prev_ctx, next_ctx, action, info=None):
        pc=prev_ctx if isinstance(prev_ctx,dict) else {}
        nc=next_ctx if isinstance(next_ctx,dict) else {}
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        moved=0.0
        if pc and nc:
            dx=float(nc.get('ax',0.0)-pc.get('ax',0.0))
            dy=float(nc.get('ay',0.0)-pc.get('ay',0.0))
            moved=1.0 if (dx*dx + dy*dy) > 1e-8 else 0.0
        progress=float(np.clip(nc.get('progress',0.0),-1.0,1.0))
        key_gain=max(0.0,float(nc.get('has_key',0.0)-pc.get('has_key',0.0)))
        door_gain=max(0.0,float(nc.get('door_open',0.0)-pc.get('door_open',0.0)))
        cue_info=float(np.clip(abs(nc.get('cue_a',0.0)-nc.get('cue_b',0.0))*nc.get('cue_vis',0.0),0.0,1.0))
        tool_effect=1.0 if (self._info_flag(info,'tool_effective') or float(nc.get('last_tool_success',0.0)) > 0.5) else 0.0
        plan_effect=1.0 if self._info_flag(info,'planner_effective') else 0.0
        succ=1.0 if self._info_flag(info,'success') else 0.0
        effort=-1.0
        if a == self.NOOP_IDX:
            effort=-0.70
        elif (self.n_actions > 4 and a == 4) or (self.n_actions > 5 and a == 5):
            effort=-1.25
        feats=np.array([
            1.0,
            2.0*moved - 1.0,
            progress,
            key_gain,
            door_gain,
            cue_info,
            tool_effect,
            plan_effect,
            succ,
            effort,
        ], float)
        return self._fit_dim_vec(feats, self._utility_dim)

    def _predict_action_utility_features(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        edges=np.asarray(getattr(self,'causal_edge_values',np.zeros((self.n_actions,6),float)),float)
        if edges.shape[0] != self.n_actions or edges.ndim != 2:
            e=np.zeros((self.n_actions,6),float)
            if edges.ndim == 2 and edges.size > 0:
                n=min(self.n_actions,edges.shape[0]); m=min(6,edges.shape[1])
                e[:n,:m]=edges[:n,:m]
            edges=e
        cctx=self._causal_context(c)
        pred=np.tanh(self.W_causal @ cctx + self.b_causal)
        feats=np.zeros((self.n_actions,self._utility_dim),float)
        goal_vec=np.array([
            0.65*float(c.get('goal_dx',0.0)) + 0.35*float(c.get('plan_hint_x',0.0)),
            0.65*float(c.get('goal_dy',0.0)) + 0.35*float(c.get('plan_hint_y',0.0)),
        ], float)
        gnorm=float(np.linalg.norm(goal_vec))
        if gnorm > 1e-6:
            goal_vec/=gnorm
        move_dirs=(np.array([0.0,-1.0]),np.array([1.0,0.0]),np.array([0.0,1.0]),np.array([-1.0,0.0]))
        walls=(float(c.get('wall_up',0.0)),float(c.get('wall_right',0.0)),float(c.get('wall_down',0.0)),float(c.get('wall_left',0.0)))
        dist=float(c.get('dist',0.0))
        rel=self._cue_reliability()
        for a in range(self.n_actions):
            move_sign=float(2.0*edges[a,0]-1.0)
            prog=float(np.clip(edges[a,1],-1.0,1.0))
            if a < 4:
                align=float(np.dot(move_dirs[a], goal_vec))
                prog=0.65*prog + 0.35*align
                if walls[a] > 0.5:
                    move_sign=-1.0
                    prog=min(prog,-0.50)
            tool=float(edges[a,5] if (self.n_actions > 4 and a == 4) else 0.0)
            plan=0.0
            if self.n_actions > 5 and a == 5:
                useful=(dist > 0.22) and (float(c.get('plan_mag',0.0)) < 0.25)
                plan=0.85 if useful else -0.25
            succ=max(0.0,float(pred[a])) * float(np.clip(1.0 - dist,0.0,1.0))
            effort=-1.0
            if a == self.NOOP_IDX:
                effort=-0.70
            elif (self.n_actions > 4 and a == 4) or (self.n_actions > 5 and a == 5):
                effort=-1.25
            cue_strength=float(np.clip(edges[a,4],0.0,1.0))
            if int(c.get('task_id',0)) == 2 and float(c.get('cue_vis',0.0)) > 0.5:
                cue_strength=max(cue_strength, float(np.clip(abs(c.get('cue_a',0.0)-c.get('cue_b',0.0))*rel,0.0,1.0)))
            feats[a]=np.array([
                1.0, move_sign, prog, float(edges[a,2]), float(edges[a,3]),
                cue_strength, tool, plan, succ, effort
            ], float)
        return feats

    def _update_belief_utility(self, prev_ctx, next_ctx, action, reward, info=None):
        pc=prev_ctx if isinstance(prev_ctx,dict) else {}
        nc=next_ctx if isinstance(next_ctx,dict) else {}
        tid=self._utility_task_index(nc if nc else pc)
        if not isinstance(getattr(self,'utility_weights',None),np.ndarray) or self.utility_weights.ndim != 2:
            return
        feats=self._utility_feedback_features(pc, nc, action, info=info)
        w=self.utility_weights[tid]
        v=self.utility_var[tid]
        pred=float(np.dot(w, feats))
        err=float(np.clip(reward,-2.0,2.0) - pred)
        denom=float(0.6 + np.sum((feats*feats)/(v+1e-6)))
        step=float(self.utility_lr/denom)
        scaled=feats/np.sqrt(v+1e-6)
        self.utility_weights[tid] += step*err*scaled
        self.utility_weights[tid] *= self.utility_decay
        self.utility_var[tid] = np.clip(0.998*v + 0.002*(np.abs(feats)*(err*err) + 1e-4), 1e-4, 4.0)
        self._utility_task_err_ema[tid] = 0.97*self._utility_task_err_ema[tid] + 0.03*abs(err)
        self._utility_shift_ema[tid] = 0.98*self._utility_shift_ema[tid] + 0.02*max(0.0,abs(err)-0.35)
        self._last_utility_features=feats.copy()
        self._last_utility_pred=float(pred)
        self._last_utility_err=float(err)

        # cue reliability posterior update (distractor-robust delayed cue behavior)
        if int(nc.get('task_id',-1)) == 2:
            cue_vis=float(nc.get('cue_vis',0.0))
            cue_id=int(nc.get('cue_id',-1))
            if cue_vis > 0.5 and cue_id in (0,1):
                self._cue_episode_seen=True
                self._cue_episode_id=cue_id
                strength=float(np.clip(abs(nc.get('cue_a',0.0)-nc.get('cue_b',0.0)),0.0,1.0))
                self._cue_episode_strength=max(float(getattr(self,'_cue_episode_strength',0.0)), strength)
            if self._info_flag(info,'episode_done'):
                if self._cue_episode_seen:
                    s=float(np.clip(getattr(self,'_cue_episode_strength',0.0),0.10,1.0))
                    if self._info_flag(info,'success'):
                        self._cue_reliability_alpha=0.995*self._cue_reliability_alpha + (0.60 + 0.90*s)
                        self._cue_reliability_beta=0.995*self._cue_reliability_beta + 0.05
                    else:
                        self._cue_reliability_alpha=0.995*self._cue_reliability_alpha + 0.05
                        self._cue_reliability_beta=0.995*self._cue_reliability_beta + (0.70 + 1.10*s)
                else:
                    self._cue_reliability_alpha=0.999*self._cue_reliability_alpha + 0.001*5.0
                    self._cue_reliability_beta=0.999*self._cue_reliability_beta + 0.001*2.0
                self._cue_episode_seen=False
                self._cue_episode_id=-1
                self._cue_episode_strength=0.0
            rel=self._cue_reliability()
            self._cue_memory_conf=float(np.clip(self._cue_memory_conf*(0.90 + 0.20*rel),0.0,1.0))

    def _utility_action_bias(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        tid=self._utility_task_index(c)
        feats=self._predict_action_utility_features(c)
        w=self.utility_weights[tid]
        values=feats @ w
        values=np.asarray(values,float).ravel()
        if values.size != self.n_actions:
            values=self._fit_dim_vec(values, self.n_actions)
        values=values - float(np.mean(values))
        std=float(np.std(values)) + 1e-6
        bias=values/std
        task_unc=float(np.mean(self.utility_var[tid])) + float(self._utility_task_err_ema[tid])
        conf=float(1.0/(1.0 + task_unc))
        shift=float(self._utility_shift_ema[tid])
        if shift > 0.20:
            conf*=float(np.clip(1.0 - 0.60*shift, 0.35, 1.0))
        if int(c.get('task_id',-1)) == 2 and self._cue_memory in (0,1):
            rel=self._cue_reliability()
            cue_drive=float((rel - 0.5) * (0.25 + 0.75*np.clip(self._cue_memory_conf,0.0,1.0)))
            if self._cue_memory == 0 and self.n_actions > 3:
                bias[3] += cue_drive
            elif self._cue_memory == 1 and self.n_actions > 1:
                bias[1] += cue_drive
            if self.n_actions > 5 and rel < 0.45:
                bias[5] += 0.35*(0.45-rel)
        bias=np.clip(bias,-3.0,3.0)
        self._last_utility_bias=bias.copy()
        self._last_utility_conf=float(np.clip(conf,0.0,1.0))
        return bias, self._last_utility_conf

    def _update_causal_model(self, action, prev_ctx, next_ctx, reward, info=None):
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        pc=prev_ctx if isinstance(prev_ctx,dict) else {}
        nc=next_ctx if isinstance(next_ctx,dict) else {}
        moved=0.0
        if pc and nc:
            dx=float(nc.get('ax',0.0)-pc.get('ax',0.0))
            dy=float(nc.get('ay',0.0)-pc.get('ay',0.0))
            moved=1.0 if (dx*dx + dy*dy) > 1e-8 else 0.0
        key_gain=max(0.0,float(nc.get('has_key',0.0)-pc.get('has_key',0.0)))
        door_gain=max(0.0,float(nc.get('door_open',0.0)-pc.get('door_open',0.0)))
        cue_change=float(abs(nc.get('cue_vis',0.0)-pc.get('cue_vis',0.0)))
        tool_success=float(nc.get('last_tool_success',0.0))
        progress=float(np.clip(nc.get('progress',0.0),-1.0,1.0))
        effects=np.array([moved,progress,key_gain,door_gain,cue_change,tool_success],float)
        # adaptive target utility inferred from observed reward structure
        feats=self._utility_feedback_features(pc, nc, a, info=info)
        tid=self._utility_task_index(nc if nc else pc)
        uw=np.asarray(getattr(self,'utility_weights',np.zeros((1,self._utility_dim),float)),float)
        if uw.ndim == 2 and uw.shape[1] == self._utility_dim:
            util=float(np.dot(uw[int(np.clip(tid,0,uw.shape[0]-1))], feats))
        else:
            util=float(np.dot(np.array([0.0,0.12,0.42,0.58,0.62,0.06,0.26,0.18,0.90,-0.18],float), feats))
        tgt=float(np.clip(0.55*util + 0.45*np.tanh(float(reward)), -1.0, 1.0))
        ctx=self._last_causal_ctx if self._last_causal_ctx.size==self._causal_ctx_dim else self._causal_context(pc)
        pred=float(np.tanh(np.dot(self.W_causal[a], ctx) + self.b_causal[a]))
        err=tgt - pred
        self.W_causal[a] += self.causal_lr*err*ctx
        self.b_causal[a] += 0.6*self.causal_lr*err
        self.causal_edge_counts[a] = 0.995*self.causal_edge_counts[a] + 0.005
        self.causal_edge_values[a] = 0.99*self.causal_edge_values[a] + 0.01*effects
        _nan_guard(self.W_causal,-1.5,1.5); _nan_guard(self.b_causal,-2.0,2.0)

    def _plan_token_index(self, token):
        try:
            return int(self.plan_vocab.index(str(token)))
        except Exception:
            return 0

    def _compose_plan_if_needed(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        tid=int(c.get('task_id',0))
        must_replan=(len(self.plan_stack)==0) or (self.plan_age % max(2,int(self.plan_replan_interval)) == 0)
        if not must_replan:
            self.plan_age += 1
            return
        plan=list(self.plan_library.get(tid,['explore']))
        if tid == 1:
            if float(c.get('has_key',0.0)) <= 0.5:
                plan=['seek_key','seek_door','unlock_door','seek_goal']
            elif float(c.get('door_open',0.0)) <= 0.5:
                plan=['seek_door','unlock_door','seek_goal']
            else:
                plan=['seek_goal']
        elif tid == 2:
            if float(c.get('cue_vis',0.0)) > 0.5 or self._cue_memory_conf < 0.2:
                plan=['remember_cue','seek_goal']
            elif self._cue_memory == 0:
                plan=['choose_goal_a']
            elif self._cue_memory == 1:
                plan=['choose_goal_b']
            else:
                plan=['seek_goal']
        self.plan_stack=collections.deque(plan[:self.plan_stack.maxlen], maxlen=self.plan_stack.maxlen)
        self.plan_stage_idx=0
        self.plan_age=1
        self.active_plan_token=self.plan_stack[0] if self.plan_stack else 'explore'

    def _plan_ctx_vec(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        v=np.array([
            1.0,
            float(c.get('task_goal_nav',0.0)),
            float(c.get('task_key_door',0.0)),
            float(c.get('task_cue_choice',0.0)),
            float(c.get('has_key',0.0)),
            float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)),
            float(c.get('dist',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('step_frac',0.0)),
            float(c.get('cue_vis',0.0)),
            float(c.get('cue_a',0.0)),
            float(c.get('cue_b',0.0)),
            float(np.clip(self._cue_memory_conf,0.0,1.0)),
            float(np.clip(self._uncertainty_ema,0.0,2.0)),
            float(self._allostatic_error),
        ], float)
        return self._fit_dim_vec(v, self._plan_ctx_dim)

    def _plan_bias(self, ctx):
        self._compose_plan_if_needed(ctx)
        token=self.plan_stack[0] if self.plan_stack else 'explore'
        self.active_plan_token=str(token)
        tidx=self._plan_token_index(token)
        pctx=self._plan_ctx_vec(ctx)
        gate=np.tanh(np.dot(self.W_plan_gate[tidx], pctx))
        opt_logits=self.W_plan_to_opt[tidx].copy()
        if token == 'seek_key':
            opt_logits[self.OPT_NAV_KEY] += 1.3
        elif token == 'seek_door':
            opt_logits[self.OPT_NAV_DOOR] += 1.2
        elif token == 'unlock_door' and self.n_actions > 4:
            opt_logits[self.OPT_USE_TOOL] += 1.6
        elif token == 'seek_goal':
            opt_logits[self.OPT_NAV_GOAL] += 1.1
        elif token == 'remember_cue' and self.n_actions > 5:
            opt_logits[self.OPT_PLAN] += 1.0
        elif token == 'choose_goal_a':
            opt_logits[self.OPT_CUE_A] += 1.2
        elif token == 'choose_goal_b':
            opt_logits[self.OPT_CUE_B] += 1.2
        opt_idx=int(np.argmax(opt_logits))
        bias=self._option_action_bias(opt_idx, ctx)
        gain=float(np.clip(0.10 + 0.18*abs(gate), 0.06, 0.30))*float(self.capability_scales.get('planning',0.5))
        out=gain*bias
        self._last_plan_bias=out.copy()
        return out, float(np.clip(abs(gate),0.0,1.0))

    def _update_plan_progress(self, prev_ctx, next_ctx, action, reward, info=None):
        if not self.plan_stack:
            return
        token=str(self.plan_stack[0])
        pc=prev_ctx if isinstance(prev_ctx,dict) else {}
        nc=next_ctx if isinstance(next_ctx,dict) else {}
        done=False
        if token == 'seek_key':
            done=float(nc.get('has_key',0.0)) > 0.5
        elif token == 'seek_door':
            done=float(nc.get('near_door',0.0)) > 0.5 and float(nc.get('door_open',0.0)) < 0.5
        elif token == 'unlock_door':
            done=float(nc.get('door_open',0.0)) > 0.5
        elif token == 'remember_cue':
            done=(float(nc.get('cue_vis',0.0)) > 0.5) or (self._cue_memory_conf > 0.3)
        elif token == 'choose_goal_a':
            done=(self._cue_memory==0 and self._cue_memory_conf > 0.35 and float(nc.get('dist',1.0)) < float(pc.get('dist',1.0)))
        elif token == 'choose_goal_b':
            done=(self._cue_memory==1 and self._cue_memory_conf > 0.35 and float(nc.get('dist',1.0)) < float(pc.get('dist',1.0)))
        else:
            done=(float(nc.get('dist',1.0)) < 0.05) or (float(reward) > 0.8)
        if done:
            self.plan_stack.popleft()
            self.plan_stage_idx += 1
        self.plan_age += 1
        if len(self.plan_stack) == 0:
            self._compose_plan_if_needed(next_ctx)
        self.plan_trace.append({'token':token,'done':bool(done),'a':int(action),'r':float(reward),'t':int(self.current_time)})

    def _episodic_context(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        v=np.array([
            1.0,
            float(c.get('task_goal_nav',0.0)),
            float(c.get('task_key_door',0.0)),
            float(c.get('task_cue_choice',0.0)),
            float(c.get('ax',0.0)), float(c.get('ay',0.0)),
            float(c.get('goal_dx',0.0)), float(c.get('goal_dy',0.0)),
            float(c.get('dist',0.0)), float(c.get('progress',0.0)),
            float(c.get('has_key',0.0)), float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)), float(c.get('cue_vis',0.0)),
            float(c.get('cue_a',0.0)), float(c.get('cue_b',0.0)),
            float(np.clip(self._uncertainty_ema,0.0,2.0)),
            float(self._allostatic_error),
        ], float)
        return self._fit_dim_vec(v, self._episodic_ctx_dim)

    def _store_episodic_event(self, prev_ctx, action, reward, next_ctx, info=None):
        pc=prev_ctx if isinstance(prev_ctx,dict) else {}
        nc=next_ctx if isinstance(next_ctx,dict) else {}
        ctx=self._episodic_context(pc)
        nctx=self._episodic_context(nc)
        success=bool(getattr(info,'success',False)) if info is not None and not isinstance(info,dict) else bool((info or {}).get('success',False))
        ev={
            'ctx':ctx.copy(),
            'next_ctx':nctx.copy(),
            'action':int(np.clip(action,0,max(0,self.n_actions-1))),
            'reward':float(np.clip(reward,-2.0,2.0)),
            'success':bool(success),
            'task':int((nc or pc).get('task_id',getattr(self,'_current_task_id',0))),
            't':int(self.current_time),
        }
        self.episodic_events.append(ev)
        if ev['success'] or ev['reward'] > 0.8:
            self.episodic_success.append(ev)
        a=ev['action']
        pred=float(np.dot(self.W_epi_value[a], ctx))
        target=float(np.clip(ev['reward'] + (0.35 if ev['success'] else 0.0), -2.0, 2.0))
        self.W_epi_value[a] += self.episodic_lr*(target - pred)*ctx
        _nan_guard(self.W_epi_value,-1.5,1.5)

    def _episodic_bias(self, ctx):
        if not self.episodic_events:
            self._last_epi_conf=0.0
            self._last_epi_bias=np.zeros(self.n_actions,float)
            return self._last_epi_bias.copy(), 0.0
        q=self._episodic_context(ctx)
        pool=list(self.episodic_events)[-640:]
        sims=[]
        for ev in pool:
            s=_cosine(q, ev.get('ctx',q))
            sims.append((s,ev))
        sims.sort(key=lambda x:x[0], reverse=True)
        top=sims[:max(1,int(self.episodic_retrieval_k))]
        bias=np.zeros(self.n_actions,float)
        mass=0.0
        for s,ev in top:
            if s <= 0.0:
                continue
            w=float(np.clip(s,0.0,1.0))
            a=int(np.clip(ev.get('action',0),0,max(0,self.n_actions-1)))
            val=float(np.tanh(ev.get('reward',0.0) + (0.5 if ev.get('success',False) else 0.0)))
            bias[a] += w*val
            mass += w
        if mass > 1e-6:
            bias/=mass
        bias += np.tanh(self.W_epi_value @ q)
        conf=float(np.clip(mass / float(max(1,len(top))), 0.0, 1.0))
        self._last_epi_conf=conf
        self._last_epi_bias=bias.copy()
        return bias, conf

    def _infer_teacher_intent(self, obs, ctx=None):
        c=ctx if isinstance(ctx,dict) else {}
        text=""
        if isinstance(obs,dict):
            for k in ('instruction','text'):
                if isinstance(obs.get(k,None),str):
                    text=obs.get(k,"")
                    if text:
                        break
        conf=0.0
        if text:
            vec=self.mm._text_to_vec(text, dim=max(96,self.input_size))
            vec=self._fit_dim_vec(vec, self.input_size)
            self.teacher_intent=0.92*self.teacher_intent + 0.08*vec
            conf += 0.55
        if getattr(self,'_pending_demo_action',None) is not None:
            a=int(np.clip(self._pending_demo_action,0,max(0,self.n_actions-1)))
            self.W_tom_act[a] += self.tom_lr*(self._fit_dim_vec(self._last_mem_cue,self.input_size) - self.W_tom_act[a])
            conf += 0.35*float(np.clip(getattr(self,'_pending_demo_conf',1.0),0.1,2.0))
        if c and int(c.get('task_id',-1)) == 2 and self._cue_memory in (0,1):
            cue_vec=np.zeros(self.input_size,float)
            cue_vec[0]=1.0 if self._cue_memory==0 else -1.0
            self.teacher_intent=0.95*self.teacher_intent + 0.05*cue_vec
            conf += 0.15
        self.teacher_conf=float(np.clip(0.90*self.teacher_conf + 0.10*conf, 0.0, 1.0))
        self.social_goal_memory.append((int(self.current_time), self.teacher_intent.copy(), float(self.teacher_conf)))

    def _social_cognition_bias(self, ctx):
        if np.linalg.norm(self.teacher_intent) < 1e-8:
            return np.zeros(self.n_actions,float), 0.0
        bias=np.tanh(self.W_tom_act @ self.teacher_intent)
        c=ctx if isinstance(ctx,dict) else {}
        if int(c.get('task_id',-1)) == 1 and self.n_actions > 4:
            if float(c.get('has_key',0.0)) > 0.5 and float(c.get('door_open',0.0)) < 0.5:
                bias[4] += 0.8
        if int(c.get('task_id',-1)) == 2 and self._cue_memory in (0,1):
            if self._cue_memory == 0 and self.n_actions > 3:
                bias[3] += 0.6
            if self._cue_memory == 1 and self.n_actions > 1:
                bias[1] += 0.6
        gain=float(np.clip(0.04 + 0.18*self.teacher_conf, 0.0, 0.26))*float(self.capability_scales.get('social',0.45))
        return gain*bias, gain

    def _active_ctx_vec(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        v=np.array([
            1.0,
            float(c.get('dist',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('plan_mag',0.0)),
            float(c.get('step_frac',0.0)),
            float(c.get('open_neighbors',1.0)),
            float(c.get('wall_up',0.0)+c.get('wall_right',0.0)+c.get('wall_down',0.0)+c.get('wall_left',0.0)),
            float(np.clip(self._uncertainty_ema,0.0,2.0)),
            float(self._allostatic_error),
            float(self.teacher_conf),
        ], float)
        return self._fit_dim_vec(v, self._active_ctx_dim)

    def _active_perception_bias(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        key=self._env_state_key(c)
        visit=float(self.state_visit_counts.get(key,0))
        uncertainty=float(self.uncertainty_map.get(key,self._uncertainty_ema))
        feat=self._active_ctx_vec(c)
        learned=np.tanh(self.W_active @ feat)
        bias=0.35*learned
        novelty=float(1.0/np.sqrt(1.0 + visit))
        if self.n_actions > 5:
            bias[5] += 0.9*novelty*uncertainty  # information-seeking planner call
        if self.n_actions >= 4:
            move_boost=0.20*novelty + 0.15*uncertainty
            bias[:4] += move_boost
        self._last_active_bias=bias.copy()
        gain=float(np.clip(0.04 + 0.14*uncertainty, 0.03, 0.20))*float(self.capability_scales.get('active_perception',0.45))
        return gain*bias, gain

    def _update_active_perception(self, prev_ctx, next_ctx, action, reward):
        pc=prev_ctx if isinstance(prev_ctx,dict) else {}
        nc=next_ctx if isinstance(next_ctx,dict) else {}
        key=self._env_state_key(pc)
        self.state_visit_counts[key] += 1
        info_gain=float(abs(float(nc.get('progress',0.0)) - float(pc.get('progress',0.0))))
        uncert=float(np.clip(0.85*self.uncertainty_map.get(key,self._uncertainty_ema) + 0.15*(abs(reward)+1.0-info_gain), 0.0, 2.0))
        self.uncertainty_map[key]=uncert
        feat=self._active_ctx_vec(pc)
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        pred=float(np.dot(self.W_active[a], feat))
        tgt=float(np.clip((0.6 if info_gain > 0.05 else -0.2) + 0.2*np.tanh(reward), -1.0, 1.0))
        self.W_active[a] += self.active_lr*(tgt - pred)*feat
        _nan_guard(self.W_active,-1.5,1.5)

    def _expert_ctx_vec(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        v=np.array([
            1.0,
            float(c.get('task_goal_nav',0.0)),
            float(c.get('task_key_door',0.0)),
            float(c.get('task_cue_choice',0.0)),
            float(c.get('has_key',0.0)),
            float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)),
            float(c.get('cue_vis',0.0)),
            float(c.get('dist',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('step_frac',0.0)),
            float(c.get('open_neighbors',1.0)),
            float(np.clip(self._uncertainty_ema,0.0,2.0)),
            float(self.teacher_conf),
            float(self._allostatic_error),
            float(np.clip(self.task_perf_ema[int(self._task_profile_index(task_id=c.get('task_id',0), task_name=c.get('task_name',None), create=True))],0.0,1.0)),
        ], float)
        return self._fit_dim_vec(v, self._expert_ctx_dim)

    def _expert_bias(self, ctx):
        ectx=self._expert_ctx_vec(ctx)
        logits=(self.W_expert_gate @ ectx) + self.b_expert_gate
        tid=int((ctx or {}).get('task_id',getattr(self,'_current_task_id',0)))
        if self.n_experts >= 3:
            logits[int(np.clip(tid,0,self.n_experts-1))] += 0.8
        probs=_softmax(logits, temp=0.85)
        self._last_expert_probs=probs.copy()
        bias=np.zeros(self.n_actions,float)
        for i,p in enumerate(probs):
            bias += float(p)*(self.W_expert_act[i] @ self.rM)
        self.expert_usage = 0.99*self.expert_usage + 0.01*probs
        self._last_expert_bias=bias.copy()
        gain=float(np.clip(0.04 + 0.12*np.max(probs), 0.03, 0.20))*float(self.capability_scales.get('experts',0.5))
        return gain*bias, float(np.max(probs))

    def _compute_allostatic_error(self):
        stress=float(np.clip(0.55*self.hormones.get('cortisol',0.4) + 0.45*np.tanh(self.avg_error), 0.0, 1.5))
        vals=np.array([
            float(self.energy_avg),
            float(self.sleep_pressure),
            stress,
            float(self.immune.get('inflammation',0.1)),
            float(np.clip(self._uncertainty_ema,0.0,2.0)),
        ], float)
        tgt=np.array([
            float(self.homeo_setpoints.get('energy',0.6)),
            float(self.homeo_setpoints.get('sleep_pressure',0.3)),
            float(self.homeo_setpoints.get('stress',0.3)),
            float(self.homeo_setpoints.get('inflammation',0.08)),
            float(self.homeo_setpoints.get('uncertainty',0.25)),
        ], float)
        err=vals - tgt
        self.homeo_integrator = 0.995*self.homeo_integrator + 0.005*err
        self._allostatic_error=float(np.mean(np.abs(err + 0.2*self.homeo_integrator)))
        return self._allostatic_error

    def _homeostatic_reward_term(self):
        ae=self._compute_allostatic_error()
        # positive when allostatic load is below target regime
        return float(np.clip(0.28*(0.55 - ae), -0.25, 0.25))

    def _update_self_model(self, action, reward, next_ctx=None, info=None):
        c=next_ctx if isinstance(next_ctx,dict) else {}
        tid=int(self._task_profile_index(task_id=c.get('task_id',getattr(self,'_current_task_id',0)), task_name=c.get('task_name',None), create=True))
        success=False
        tool_u=False; tool_e=False; plan_u=False; plan_e=False; done=False
        if info is not None:
            if isinstance(info,dict):
                success=bool(info.get('success',False))
                tool_u=bool(info.get('tool_used',False)); tool_e=bool(info.get('tool_effective',False))
                plan_u=bool(info.get('planner_used',False)); plan_e=bool(info.get('planner_effective',False))
                done=bool(info.get('episode_done',False))
            else:
                success=bool(getattr(info,'success',False))
                tool_u=bool(getattr(info,'tool_used',False)); tool_e=bool(getattr(info,'tool_effective',False))
                plan_u=bool(getattr(info,'planner_used',False)); plan_e=bool(getattr(info,'planner_effective',False))
                done=bool(getattr(info,'episode_done',False))
        r=float(np.clip(reward,-2.0,2.0))
        perf=1.0 if success else (0.5 + 0.25*np.tanh(r))
        key=self._competence_key(tid)
        old=float(self.self_model.get(key,0.25))
        self.self_model[key]=(1.0-self.self_model_lr)*old + self.self_model_lr*perf
        self.task_perf_ema[tid]=0.97*self.task_perf_ema[tid] + 0.03*perf
        if tool_u:
            tp=float(self.self_model.get('tool_precision',0.0))
            self.self_model['tool_precision']=0.95*tp + 0.05*(1.0 if tool_e else 0.0)
        if plan_u:
            pp=float(self.self_model.get('plan_precision',0.0))
            self.self_model['plan_precision']=0.95*pp + 0.05*(1.0 if plan_e else 0.0)
        prev_conf=float(self.self_model.get('confidence',0.0))
        comp_vals=[float(v) for (k,v) in self.self_model.items() if str(k).startswith('competence_')]
        avg_comp=float(np.mean(comp_vals)) if comp_vals else float(self.self_model.get(key,0.25))
        unc=float(np.clip(0.60*self._uncertainty_ema + 0.40*(1.0-avg_comp), 0.0, 1.5))
        conf=float(np.clip(1.0-0.7*unc, 0.0, 1.0))
        self.self_model['uncertainty']=unc
        self.self_model['confidence']=conf
        self.self_model['learning_progress']=0.95*self.self_model.get('learning_progress',0.0) + 0.05*abs(conf-prev_conf)
        # strategy value updates
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        strat=4
        if a in (4,): strat=2
        elif a in (5,): strat=1
        elif self.teacher_conf > 0.25: strat=3
        elif unc < 0.5: strat=0
        delta=np.tanh(r) + (0.35 if success else 0.0)
        self.strategy_values[strat]=0.96*self.strategy_values[strat] + 0.04*delta
        self._last_strategy_idx=strat
        if done:
            self._task_last_seen[tid]=int(self.current_time)
            if success:
                self.anchor_action = 0.995*self.anchor_action + 0.005*self.action_weights
                self.anchor_avoid  = 0.995*self.anchor_avoid  + 0.005*self.avoid_weights
        self._curriculum_tick()

    def _self_model_bias(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        bias=np.zeros(self.n_actions,float)
        unc=float(self.self_model.get('uncertainty',1.0))
        conf=float(self.self_model.get('confidence',0.0))
        tool_p=float(self.self_model.get('tool_precision',0.0))
        plan_p=float(self.self_model.get('plan_precision',0.0))
        tid=int(c.get('task_id',getattr(self,'_current_task_id',0)))
        if self.n_actions > 5:
            bias[5] += 0.8*np.clip(unc-0.35,0.0,1.0) - 0.4*np.clip(conf-0.6,0.0,1.0)
            bias[5] += 0.35*(0.5-plan_p)
        if self.n_actions > 4 and tid == 1:
            bias[4] += 0.55*(0.5-tool_p)
            if float(c.get('has_key',0.0)) > 0.5 and float(c.get('door_open',0.0)) < 0.5:
                bias[4] += 0.35
        # low confidence: more exploration movement
        if self.n_actions >= 4:
            bias[:4] += 0.15*np.clip(0.6-conf,0.0,1.0)
        if 0 <= self.NOOP_IDX < self.n_actions:
            bias[self.NOOP_IDX] -= 0.25*np.clip(0.6-conf,0.0,1.0)
        gain=float(np.clip(0.03 + 0.12*(1.0-conf), 0.02, 0.18))
        return gain*bias, gain

    def _curriculum_tick(self):
        age=int(getattr(self,'age_steps',0))
        perf=float(np.mean(self.task_perf_ema))
        p0,p1,p2=self.phase_age_thresholds
        t0,t1,t2=self.phase_perf_thresholds
        phase=0
        if age>=p0 or perf>=t0: phase=1
        if age>=p1 or perf>=t1: phase=2
        if age>=p2 or perf>=t2: phase=3
        self.curriculum_phase=int(phase)
        if phase <= 0:
            self.capability_scales.update({'causal':0.50,'planning':0.48,'social':0.42,'active_perception':0.42,'episodic':0.55,'experts':0.50,'belief_utility':0.52})
        elif phase == 1:
            self.capability_scales.update({'causal':0.66,'planning':0.62,'social':0.55,'active_perception':0.58,'episodic':0.68,'experts':0.62,'belief_utility':0.66})
        elif phase == 2:
            self.capability_scales.update({'causal':0.82,'planning':0.78,'social':0.70,'active_perception':0.73,'episodic':0.82,'experts':0.80,'belief_utility':0.82})
        else:
            self.capability_scales.update({'causal':0.96,'planning':0.92,'social':0.85,'active_perception':0.88,'episodic':0.94,'experts':0.94,'belief_utility':0.95})

    def _update_fisher_estimate(self, action_idx, m_vec, td):
        a=int(np.clip(action_idx,0,max(0,self.n_actions-1)))
        m=self._fit_dim_vec(m_vec, self.M_E)
        oh=np.zeros(self.n_actions,float); oh[a]=1.0
        grad=np.outer(oh,m)*float(np.clip(td,-2.0,2.0))
        self.fisher_action = self.fisher_decay*self.fisher_action + (1.0-self.fisher_decay)*(grad*grad)
        self.fisher_avoid  = self.fisher_decay*self.fisher_avoid  + (1.0-self.fisher_decay)*(grad*grad)

    def _apply_consolidation_penalty(self):
        pen_a=self.fisher_action*(self.action_weights - self.anchor_action)
        pen_b=self.fisher_avoid*(self.avoid_weights - self.anchor_avoid)
        self.action_weights -= self.consolidation_strength*pen_a
        self.avoid_weights  -= self.consolidation_strength*pen_b
        self._consolidation_ema = 0.995*self._consolidation_ema + 0.005*(
            float(np.mean(np.abs(pen_a))) + float(np.mean(np.abs(pen_b)))
        )
        _nan_guard(self.action_weights,-1.0,1.0); _nan_guard(self.avoid_weights,-1.0,1.0)

    def _sample_autonomous_goal(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        candidates=[]
        g0=self._fit_dim_vec(self._planner_goal, self.input_size)
        if np.linalg.norm(g0) > 1e-8:
            candidates.append((_unit(g0), 0.55 + 0.25*float(self.self_model.get('confidence',0.0))))
        g1=np.tanh(self.W_symbol_goal @ self._symbol_state)
        if np.linalg.norm(g1) > 1e-8:
            candidates.append((_unit(g1), 0.40 + 0.30*float(np.clip(np.linalg.norm(self._symbol_state),0.0,1.0))))
        if self.episodic_success:
            ev=self.episodic_success[-1]
            evec=self._fit_dim_vec(ev.get('next_ctx',np.zeros(self._episodic_ctx_dim,float)), self.input_size)
            candidates.append((_unit(evec), 0.45 + 0.20*float(ev.get('success',False))))
        # uncertainty reduction probe
        probe=np.zeros(self.input_size,float)
        probe[0]=float(np.clip(c.get('goal_dx',0.0),-1.0,1.0))
        probe[1]=float(np.clip(c.get('goal_dy',0.0),-1.0,1.0))
        probe[2]=float(np.clip(self._allostatic_error,0.0,1.0))
        probe[3]=float(np.clip(self._uncertainty_ema,0.0,1.0))
        if np.linalg.norm(probe) > 1e-8:
            candidates.append((_unit(probe), 0.35 + 0.35*float(np.clip(self._uncertainty_ema,0.0,1.0))))
        rand=self.rng.normal(0,1,size=self.input_size)
        candidates.append((_unit(rand), 0.25))
        if not candidates:
            return np.zeros(self.input_size,float), 0.0
        scores=[]
        for gv,base in candidates:
            novelty=1.0 - max([_cosine(gv, it.get('vec',gv)) for it in list(self.goal_bank)[-32:]] + [0.0])
            scores.append(float(base + 0.30*novelty))
        idx=int(np.argmax(scores))
        gvec=_unit(candidates[idx][0])
        conf=float(np.clip(0.45 + 0.40*_sigmoid(scores[idx]), 0.1, 1.0))
        return gvec, conf

    def _update_autonomous_goal(self, ctx, reward, success=False):
        c=ctx if isinstance(ctx,dict) else {}
        cue=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._fit_dim_vec(self._last_input_vec,self.input_size)
        if np.linalg.norm(self.autonomous_goal) > 1e-8:
            align=float(_cosine(cue, self.autonomous_goal))
        else:
            align=0.0
        progress=float(np.clip(0.5*(align+1.0),0.0,1.0))
        self.goal_progress_ema=0.95*self.goal_progress_ema + 0.05*progress
        self.goal_age += 1
        switch=(self.goal_age >= int(max(4,self.goal_switch_interval))) or (success and progress > 0.55) or (progress < 0.08 and self.goal_age > 6)
        if switch or np.linalg.norm(self.autonomous_goal) < 1e-8:
            gvec,gconf=self._sample_autonomous_goal(c)
            if np.linalg.norm(gvec) > 1e-8:
                self.autonomous_goal=gvec.copy()
                self.autonomous_goal_conf=gconf
                self.goal_age=0
                self.goal_bank.append({
                    'vec':gvec.copy(),
                    'conf':float(gconf),
                    'task':int(c.get('task_id',getattr(self,'_current_task_id',0))),
                    't':int(self.current_time),
                    'reward':float(np.clip(reward,-2.0,2.0)),
                })
        # teach action mapping for goal-conditioned policy
        a=int(np.clip(getattr(self,'_step_action',self.last_pred_action),0,max(0,self.n_actions-1)))
        pred=float(np.dot(self.W_goal_act[a], self.autonomous_goal))
        tgt=float(np.clip(np.tanh(reward) + 0.35*(1.0 if success else 0.0) + 0.20*(progress-0.5), -1.0, 1.0))
        self.W_goal_act[a] += self.goal_lr*(tgt - pred)*self.autonomous_goal
        _nan_guard(self.W_goal_act,-1.5,1.5)

    def _autonomous_goal_bias(self, ctx):
        if np.linalg.norm(self.autonomous_goal) < 1e-8:
            self._last_goal_bias=np.zeros(self.n_actions,float)
            return self._last_goal_bias.copy(), 0.0
        b=np.tanh(self.W_goal_act @ self.autonomous_goal)
        c=ctx if isinstance(ctx,dict) else {}
        if self.n_actions >= 4:
            dx=float(c.get('goal_dx',0.0)); dy=float(c.get('goal_dy',0.0))
            b[:4] += 0.15*np.array([max(0.0,-dy), max(0.0,dx), max(0.0,dy), max(0.0,-dx)],float)
        gain=float(np.clip(0.04 + 0.16*self.autonomous_goal_conf + 0.08*self.goal_progress_ema, 0.02, 0.28))
        self._last_goal_bias=b.copy()
        return gain*b, gain

    def _update_concept_memory(self, tokens, action, reward, ctx):
        toks=list(tokens) if isinstance(tokens,(list,tuple)) else []
        c=ctx if isinstance(ctx,dict) else {}
        toks+=['task_'+str(c.get('task_name','goal_nav'))]
        if float(c.get('has_key',0.0)) > 0.5: toks.append('state_has_key')
        if float(c.get('door_open',0.0)) > 0.5: toks.append('state_door_open')
        ids=[]
        for i,t in enumerate(toks[:32]):
            s=str(t).lower().strip()
            if not s:
                continue
            h=2166136261
            for ch in s:
                h=(h ^ ord(ch))*16777619
                h&=0xFFFFFFFF
            hid=int((h + i*2654435761) % self.n_concepts)
            ids.append(hid)
            emb=self._symbolize_tokens([s]) if self.concept_dim==self.symbol_dim else self._fit_dim_vec(self._symbolize_tokens([s]), self.concept_dim)
            self.concept_embeddings[hid]=0.98*self.concept_embeddings[hid] + 0.02*emb
            self.concept_counts[hid]=min(1e9, self.concept_counts[hid] + 1.0)
        if not ids:
            self._last_concept_ids=[]
            return
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        delta=float(np.clip(np.tanh(reward),-1.0,1.0))
        for hid in ids:
            self.concept_action_values[hid,a]=0.96*self.concept_action_values[hid,a] + 0.04*delta
        self._last_concept_ids=ids[:16]
        _nan_guard(self.concept_action_values,-1.5,1.5)

    def _concept_bias(self, ctx):
        ids=list(self._last_concept_ids)
        c=ctx if isinstance(ctx,dict) else {}
        # add active task concept
        tname='task_'+str(c.get('task_name','goal_nav'))
        h=2166136261
        for ch in tname:
            h=(h ^ ord(ch))*16777619
            h&=0xFFFFFFFF
        ids.append(int(h % self.n_concepts))
        if not ids:
            self._last_concept_bias=np.zeros(self.n_actions,float)
            return self._last_concept_bias.copy(), 0.0
        uniq=list(dict.fromkeys([int(np.clip(i,0,self.n_concepts-1)) for i in ids]))[:20]
        w=np.array([1.0/(1.0+np.sqrt(max(0.0,self.concept_counts[i]))) for i in uniq],float)
        w=1.0 - np.clip(w,0.0,1.0)
        if np.sum(w) < 1e-8:
            w=np.ones_like(w)
        w/=np.sum(w)
        bias=np.zeros(self.n_actions,float)
        for wi,i in zip(w,uniq):
            bias += float(wi)*self.concept_action_values[i]
        conf=float(np.clip(np.mean([self.concept_counts[i] for i in uniq]) / 50.0, 0.0, 1.0))
        self._last_concept_bias=bias.copy()
        gain=float(np.clip(0.02 + 0.12*conf, 0.02, 0.16))
        return gain*bias, conf

    def _update_ood_stats(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        tid=int(self._task_profile_index(task_id=c.get('task_id',getattr(self,'_current_task_id',0)),
                                         task_name=c.get('task_name',None), create=True))
        cue=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._fit_dim_vec(self._last_input_vec,self.input_size)
        n=self.task_embed_count[tid]
        if n <= 0:
            self.task_centroids[tid]=cue.copy()
            self.task_cov_ema[tid]=np.ones(self.input_size,float)*0.25
            self.task_embed_count[tid]=1.0
            self._ood_score=0.0
            return
        mu=self.task_centroids[tid]
        diff=cue - mu
        self.task_centroids[tid]=mu + self.ood_lr*diff
        self.task_cov_ema[tid]=0.995*self.task_cov_ema[tid] + 0.005*(diff*diff)
        self.task_embed_count[tid]=min(1e9, n+1.0)
        z=np.sqrt(np.mean((diff*diff)/(self.task_cov_ema[tid] + 1e-6)))
        self._ood_score=0.95*self._ood_score + 0.05*float(np.clip(z/3.5,0.0,2.0))

    def _ood_bias(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        tid=int(self._task_profile_index(task_id=c.get('task_id',getattr(self,'_current_task_id',0)),
                                         task_name=c.get('task_name',None), create=True))
        cue=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._fit_dim_vec(self._last_input_vec,self.input_size)
        mu=self.task_centroids[tid]
        var=self.task_cov_ema[tid]
        diff=cue - mu
        score=float(np.sqrt(np.mean((diff*diff)/(var + 1e-6))))
        score=float(np.clip(score/3.5,0.0,2.0))
        self._ood_score=0.92*self._ood_score + 0.08*score
        b=np.zeros(self.n_actions,float)
        if self.n_actions > 5:
            b[5] += 1.2*score
        if self.n_actions >= 4:
            b[:4] += 0.25*score
        if 0 <= self.NOOP_IDX < self.n_actions:
            b[self.NOOP_IDX] += 0.20*max(0.0,score-0.6)
        gain=float(np.clip(0.03 + 0.10*score, 0.02, 0.18))
        return gain*b, score

    def _continual_rehearsal_step(self, n_samples=3):
        if not self.episodic_success:
            return
        src=list(self.episodic_success)
        n=int(max(1,min(int(n_samples),len(src))))
        idxs=self.rng.integers(0,len(src),size=n)
        for ii in np.asarray(idxs).ravel():
            ev=src[int(ii)]
            a=int(np.clip(ev.get('action',0),0,max(0,self.n_actions-1)))
            r=float(np.clip(ev.get('reward',0.0),-1.0,1.0))
            td=float(np.clip(0.25*np.tanh(r) + (0.2 if ev.get('success',False) else 0.0), -0.6, 0.6))
            m=self.rM.copy()
            oh=np.zeros(self.n_actions,float); oh[a]=1.0
            self.action_weights += 0.004*td*np.outer(oh,m)
            self.avoid_weights  -= 0.002*td*np.outer(oh,m)
            self._update_fisher_estimate(a,m,td)
        self._apply_consolidation_penalty()

    def _affordance_context(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        feat=np.array([
            1.0,
            float(c.get('task_goal_nav',0.0)),
            float(c.get('task_key_door',0.0)),
            float(c.get('task_cue_choice',0.0)),
            float(c.get('has_key',0.0)),
            float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)),
            float(c.get('cue_vis',0.0)),
            float(c.get('cue_a',0.0)),
            float(c.get('cue_b',0.0)),
            float(c.get('dist',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('step_frac',0.0)),
            float(np.clip(c.get('last_reward',0.0),-1.0,1.0)),
            float(c.get('last_tool_success',0.0)),
            float(c.get('plan_hint_x',0.0)),
            float(c.get('plan_hint_y',0.0)),
            float(c.get('plan_mag',0.0)),
            float(c.get('wall_up',0.0)),
            float(c.get('wall_right',0.0)),
            float(c.get('wall_down',0.0)),
            float(c.get('wall_left',0.0)),
            float(c.get('open_neighbors',1.0)),
            float(c.get('goal_dx',0.0)),
            float(c.get('goal_dy',0.0)),
            float(c.get('vel_x',0.0)),
            float(c.get('vel_y',0.0)),
            float(np.clip(getattr(self,'_cue_memory_conf',0.0),0.0,1.0)),
        ], float)
        if feat.size != self._aff_ctx_dim:
            feat=self._fit_dim_vec(feat, self._aff_ctx_dim)
        return feat

    def _heuristic_affordance(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        prior=np.ones(self.n_actions,float)*0.40
        dx=float(c.get('goal_dx',0.0)); dy=float(c.get('goal_dy',0.0))
        hx=float(c.get('plan_hint_x',0.0)); hy=float(c.get('plan_hint_y',0.0))
        sx=0.65*dx + 0.35*hx; sy=0.65*dy + 0.35*hy
        wall_vals=[float(c.get('wall_up',0.0)),float(c.get('wall_right',0.0)),
                   float(c.get('wall_down',0.0)),float(c.get('wall_left',0.0))]
        if self.n_actions >= 4:
            move=np.array([max(0.0,-sy), max(0.0,sx), max(0.0,sy), max(0.0,-sx)], float)
            msum=float(np.sum(move))
            if msum < 1e-6:
                move=np.ones(4,float)*0.25
            else:
                move/=msum
            for i in range(4):
                blocked=wall_vals[i] > 0.5
                prior[i]=0.03 if blocked else (0.25 + 0.70*move[i])
        if self.n_actions > 4:
            is_key_task=bool(int(c.get('task_id',0)) == 1 or c.get('task_key_door',0.0) > 0.5)
            has_key=float(c.get('has_key',0.0)); door_open=float(c.get('door_open',0.0)); near=float(c.get('near_door',0.0))
            if is_key_task and has_key > 0.5 and door_open < 0.5 and near > 0.5:
                prior[4]=0.98
            elif is_key_task and door_open < 0.5 and has_key > 0.5:
                prior[4]=0.28
            elif is_key_task:
                prior[4]=0.05
            else:
                prior[4]=0.02
        if self.n_actions > 5:
            dist=float(c.get('dist',0.0)); plan_mag=float(c.get('plan_mag',0.0)); step_frac=float(c.get('step_frac',0.0))
            useful=(dist > 0.20) and (plan_mag < 0.20) and (step_frac < 0.92)
            prior[5]=0.72 if useful else 0.08
        blocked_cnt=float(sum(1.0 for v in wall_vals if v > 0.5))
        if 0 <= self.NOOP_IDX < self.n_actions:
            prior[self.NOOP_IDX]=0.10 + 0.55*(1.0 if blocked_cnt >= 3.0 else 0.0)
        return np.clip(prior, 0.01, 0.99)

    def _option_context_vec(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        feat=np.array([
            1.0,
            float(c.get('task_goal_nav',0.0)),
            float(c.get('task_key_door',0.0)),
            float(c.get('task_cue_choice',0.0)),
            float(c.get('has_key',0.0)),
            float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)),
            float(c.get('dist',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('step_frac',0.0)),
            float(c.get('cue_vis',0.0)),
            float(c.get('cue_a',0.0)),
            float(c.get('cue_b',0.0)),
            float(c.get('plan_mag',0.0)),
            float(c.get('last_tool_success',0.0)),
            float(c.get('goal_dx',0.0)),
            float(c.get('goal_dy',0.0)),
            float(np.clip(getattr(self,'_uncertainty_ema',1.0),0.0,2.0)),
            float(np.clip(getattr(self,'_cue_memory_conf',0.0),0.0,1.0)),
            float(c.get('open_neighbors',1.0)),
        ], float)
        if feat.size != self._opt_ctx_dim:
            feat=self._fit_dim_vec(feat, self._opt_ctx_dim)
        return feat

    def _option_target_from_ctx(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        tid=int(c.get('task_id',0))
        if tid == 1:
            has_key=float(c.get('has_key',0.0)) > 0.5
            door_open=float(c.get('door_open',0.0)) > 0.5
            near=float(c.get('near_door',0.0)) > 0.5
            if not has_key:
                return int(self.OPT_NAV_KEY)
            if not door_open:
                if near and self.n_actions > 4:
                    return int(self.OPT_USE_TOOL)
                return int(self.OPT_NAV_DOOR)
            return int(self.OPT_NAV_GOAL)
        if tid == 2:
            cue_vis=float(c.get('cue_vis',0.0))
            rel=self._cue_reliability()
            if cue_vis > 0.5:
                cue_id=int(c.get('cue_id',-1))
                if cue_id in (0,1):
                    self._cue_memory=cue_id
                    strength=float(np.clip(abs(c.get('cue_a',0.0)-c.get('cue_b',0.0)),0.10,1.0))
                    lift=(0.06 + 0.26*rel) * strength
                    self._cue_memory_conf=float(np.clip(0.84*self._cue_memory_conf + lift, 0.0, 1.0))
            else:
                decay=0.992 + 0.005*(1.0-rel)
                self._cue_memory_conf=float(np.clip(decay*self._cue_memory_conf, 0.0, 1.0))
            if self._cue_memory in (0,1) and self._cue_memory_conf > 0.25:
                return int(self.OPT_CUE_A if self._cue_memory == 0 else self.OPT_CUE_B)
            return int(self.OPT_EXPLORE)
        dist=float(c.get('dist',0.0))
        if dist > 0.08:
            return int(self.OPT_NAV_GOAL)
        return int(self.OPT_EXPLORE)

    def _select_option(self, ctx, opt_ctx=None):
        octx=self._fit_dim_vec(opt_ctx, self._opt_ctx_dim) if opt_ctx is not None else self._option_context_vec(ctx)
        logits=(self.W_opt @ octx) + self.b_opt
        target=int(np.clip(self._option_target_from_ctx(ctx), 0, self.n_options - 1))
        logits[target] += 1.20
        if self.n_actions > 5:
            dist=float((ctx or {}).get('dist',0.0)); plan_mag=float((ctx or {}).get('plan_mag',0.0))
            if (dist > 0.42) and (plan_mag < 0.10):
                logits[self.OPT_PLAN] += 0.70
        logits[self.OPT_EXPLORE] += 0.30*float(np.clip(self._uncertainty_ema - 0.5, 0.0, 1.0))
        probs=_softmax(logits, temp=0.85)
        self._option_last_probs=probs.copy()
        stay_allowed=self.option_age < int(max(1,self.option_min_dwell))
        chosen=int(np.argmax(probs))
        if stay_allowed and (0 <= self.current_option < self.n_options):
            if probs[self.current_option] + 0.20 >= probs[chosen]:
                chosen=int(self.current_option)
        if chosen == self.current_option:
            self.option_age += 1
        else:
            self.current_option=int(chosen)
            self.option_age=0
        self._pending_option=int(self.current_option)
        self._pending_opt_ctx=octx.copy()
        return int(self.current_option), probs

    def _option_action_bias(self, option_idx, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        bias=np.zeros(self.n_actions,float)
        if self.n_actions >= 4:
            dx=float(c.get('goal_dx',0.0)); dy=float(c.get('goal_dy',0.0))
            hx=float(c.get('plan_hint_x',0.0)); hy=float(c.get('plan_hint_y',0.0))
            sx=0.7*dx + 0.3*hx; sy=0.7*dy + 0.3*hy
            move=np.array([max(0.0,-sy), max(0.0,sx), max(0.0,sy), max(0.0,-sx)], float)
            msum=float(np.sum(move))
            if msum < 1e-6:
                move=np.ones(4,float)/4.0
            else:
                move/=msum
            for i in range(4):
                blocked=float(c.get(('wall_up','wall_right','wall_down','wall_left')[i],0.0)) > 0.5
                bias[i]=(-0.8 if blocked else 0.0) + 0.9*move[i]
        opt=int(np.clip(option_idx,0,max(0,self.n_options-1)))
        if opt in (self.OPT_NAV_GOAL, self.OPT_NAV_KEY, self.OPT_NAV_DOOR):
            bias[:min(4,self.n_actions)] += 0.45
        elif opt == self.OPT_USE_TOOL and self.n_actions > 4:
            bias[4] += 1.5
            bias[:min(4,self.n_actions)] += 0.20
        elif opt == self.OPT_PLAN and self.n_actions > 5:
            bias[5] += 1.2
            bias[:min(4,self.n_actions)] += 0.10
        elif opt == self.OPT_CUE_A and self.n_actions >= 4:
            if float(c.get('ay',0.0)) > 0.18:
                bias[0] += 0.95
            else:
                bias[3] += 1.10
        elif opt == self.OPT_CUE_B and self.n_actions >= 4:
            if float(c.get('ay',0.0)) > 0.18:
                bias[0] += 0.95
            else:
                bias[1] += 1.10
        if 0 <= opt < self.W_opt_to_act.shape[0]:
            bias += 0.65*np.tanh(self.W_opt_to_act[opt])
        return bias

    def _inverse_context(self, ctx):
        c=ctx if isinstance(ctx,dict) else {}
        feat=np.array([
            1.0,
            float(c.get('goal_dx',0.0)),
            float(c.get('goal_dy',0.0)),
            float(c.get('vel_x',0.0)),
            float(c.get('vel_y',0.0)),
            float(c.get('progress',0.0)),
            float(c.get('dist',0.0)),
            float(c.get('plan_hint_x',0.0)),
            float(c.get('plan_hint_y',0.0)),
            float(c.get('wall_up',0.0)),
            float(c.get('wall_right',0.0)),
            float(c.get('wall_down',0.0)),
            float(c.get('wall_left',0.0)),
            float(c.get('has_key',0.0)),
            float(c.get('door_open',0.0)),
            float(c.get('near_door',0.0)),
        ], float)
        if feat.size != self._inv_ctx_dim:
            feat=self._fit_dim_vec(feat, self._inv_ctx_dim)
        return feat

    def _symbolize_tokens(self, tokens):
        if self.symbol_dim <= 0:
            return np.zeros(0,float)
        v=np.zeros(self.symbol_dim,float)
        if not tokens:
            return v
        for i,tok in enumerate(tokens[:96]):
            s=str(tok).strip().lower()
            if not s:
                continue
            h=2166136261
            for ch in s:
                h = (h ^ ord(ch)) * 16777619
                h &= 0xFFFFFFFF
            h = (h + i*2654435761) & 0xFFFFFFFF
            idx=int(h % self.symbol_dim)
            sign=1.0 if ((h >> 13) & 1) == 0 else -1.0
            v[idx] += sign
        return np.tanh(v / (np.linalg.norm(v) + 1e-6))

    def _update_symbol_grounding_from_obs(self, obs, env_ctx=None, encoded_vec=None):
        if self.symbol_dim <= 0:
            return
        c=env_ctx if isinstance(env_ctx,dict) else {}
        text=""
        if isinstance(obs,dict):
            if isinstance(obs.get('instruction',None), str):
                text=obs.get('instruction',"")
            elif isinstance(obs.get('text',None), str):
                text=obs.get('text',"")
        if not text:
            text=str(getattr(self,'_instruction_text',""))
        tokens=[tok for tok in re.findall(r"[a-z0-9_]+", text.lower()) if len(tok) > 1][:64]
        if c:
            tokens.append(f"task_{c.get('task_name','goal_nav')}")
            tokens.append("has_key" if c.get('has_key',0.0) > 0.5 else "no_key")
            tokens.append("door_open" if c.get('door_open',0.0) > 0.5 else "door_closed")
            if c.get('cue_vis',0.0) > 0.5 and int(c.get('cue_id',-1)) in (0,1):
                cue_id=int(c.get('cue_id'))
                tokens.append("cue_a" if cue_id == 0 else "cue_b")
                self._cue_memory=cue_id
                self._cue_memory_conf=float(np.clip(0.90*self._cue_memory_conf + 0.20, 0.0, 1.0))
        svec=self._symbolize_tokens(tokens)
        self._symbol_state = self._symbol_decay*self._symbol_state + (1.0-self._symbol_decay)*svec
        self._last_tokens=list(tokens); self._last_text=text
        for t in tokens:
            self._symbol_vocab[t] += 1
        target_act=np.zeros(self.n_actions,float)
        if "plan" in tokens and self.n_actions > 5:
            target_act[5]=1.0
        if ("tool" in tokens or "door" in tokens) and self.n_actions > 4:
            target_act[4]=1.0
        if "left" in tokens and self.n_actions > 3:
            target_act[3]=1.0
        if "right" in tokens and self.n_actions > 1:
            target_act[1]=1.0
        if "up" in tokens and self.n_actions > 0:
            target_act[0]=1.0
        if "down" in tokens and self.n_actions > 2:
            target_act[2]=1.0
        if np.any(target_act > 0):
            pred=np.tanh(self.W_symbol_act @ self._symbol_state)
            targ=2.0*(target_act/np.sum(target_act)) - 1.0
            self.W_symbol_act += self.symbol_lr*np.outer((targ - pred), self._symbol_state)
            _nan_guard(self.W_symbol_act,-1.5,1.5)
        if encoded_vec is not None:
            tgt=self._fit_dim_vec(encoded_vec, self.input_size)
            g_pred=np.tanh(self.W_symbol_goal @ self._symbol_state)
            self.W_symbol_goal += (0.35*self.symbol_lr)*np.outer((tgt - g_pred), self._symbol_state)
            _nan_guard(self.W_symbol_goal,-1.5,1.5)
        g=np.tanh(self.W_symbol_goal @ self._symbol_state)
        if np.linalg.norm(g) > 1e-6:
            mix=0.07
            self._planner_goal=_layer_norm((1.0-mix)*self._planner_goal + mix*g)
            try:
                self.world_model.set_goal(self._planner_goal)
            except Exception:
                pass

    def _append_actor_trace(self, action_idx, m_vec=None, source='external'):
        a=int(np.clip(action_idx,0,max(0,self.n_actions-1)))
        m=self._fit_dim_vec(self.rM if m_vec is None else m_vec, self.M_E)
        entry={'a':a,'m':m.copy(),'source':str(source),'t':int(self.current_time),'option':int(getattr(self,'current_option',0))}
        self.actor_trace.append(entry)

    def _update_affordance_from_feedback(self, action, reward, next_ctx, info=None):
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        if self._last_aff_ctx.size != self._aff_ctx_dim:
            return
        prev=self._prev_env_ctx if isinstance(self._prev_env_ctx,dict) else {}
        nxt=next_ctx if isinstance(next_ctx,dict) else {}
        moved=False
        if prev and nxt:
            dx=float(nxt.get('ax',0.0) - prev.get('ax',0.0))
            dy=float(nxt.get('ay',0.0) - prev.get('ay',0.0))
            moved=(dx*dx + dy*dy) > 1e-8
        def _flag(name):
            if info is None:
                return False
            if isinstance(info,dict):
                return bool(info.get(name,False))
            return bool(getattr(info,name,False))
        target=0.5
        if a < min(4,self.n_actions):
            wall_key=('wall_up','wall_right','wall_down','wall_left')[a]
            blocked=float(prev.get(wall_key,0.0)) > 0.5
            if blocked and not moved:
                target=0.04
            else:
                target=0.88 if moved else 0.18
        elif a == 4 and self.n_actions > 4:
            ok=_flag('tool_effective') or float(nxt.get('last_tool_success',0.0)) > 0.5
            target=0.95 if ok else 0.05
        elif a == 5 and self.n_actions > 5:
            p0=float(prev.get('plan_mag',0.0)); p1=float(nxt.get('plan_mag',0.0))
            ok=_flag('planner_effective') or ((p1 - p0) > 0.08)
            target=0.86 if ok else 0.10
        target=float(np.clip(target + 0.15*np.tanh(float(reward)), 0.01, 0.99))
        z=float(np.dot(self.W_aff[a], self._last_aff_ctx) + self.b_aff[a])
        p=float(_sigmoid(z))
        err=target - p
        self.W_aff[a] += self.aff_lr*err*self._last_aff_ctx
        self.b_aff[a] += 0.6*self.aff_lr*err
        self.W_aff *= self.aff_decay
        _nan_guard(self.W_aff,-1.5,1.5); _nan_guard(self.b_aff,-2.0,2.0)
        self._uncertainty_ema = 0.97*self._uncertainty_ema + 0.03*abs(err)

    def _update_inverse_models(self, action, reward, next_ctx, info=None):
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        prev=self._prev_env_ctx if isinstance(self._prev_env_ctx,dict) else {}
        nxt=next_ctx if isinstance(next_ctx,dict) else {}
        ctx=self._last_inv_ctx if self._last_inv_ctx.size == self._inv_ctx_dim else self._inverse_context(prev)
        moved=False
        if prev and nxt:
            dx=float(nxt.get('ax',0.0) - prev.get('ax',0.0))
            dy=float(nxt.get('ay',0.0) - prev.get('ay',0.0))
            moved=(dx*dx + dy*dy) > 1e-8
        def _flag(name):
            if info is None:
                return False
            if isinstance(info,dict):
                return bool(info.get(name,False))
            return bool(getattr(info,name,False))
        if a < self.W_inv_move.shape[0]:
            tgt=float(np.clip(nxt.get('progress',0.0) + 0.20*np.tanh(float(reward)), -1.0, 1.0))
            if not moved:
                tgt=min(tgt, -0.6)
            pred=float(np.dot(self.W_inv_move[a], ctx))
            err=tgt - pred
            self.W_inv_move[a] += self.inv_lr*err*ctx
            _nan_guard(self.W_inv_move,-1.5,1.5)
            return
        if a == 4 and self.n_actions > 4:
            ok=_flag('tool_effective') or float(nxt.get('last_tool_success',0.0)) > 0.5
            tgt=0.95 if ok else -0.65
            pred=float(np.dot(self.W_inv_tool[0], ctx))
            self.W_inv_tool[0] += self.inv_lr*(tgt - pred)*ctx
        elif a == 5 and self.n_actions > 5:
            p0=float(prev.get('plan_mag',0.0)); p1=float(nxt.get('plan_mag',0.0))
            ok=_flag('planner_effective') or ((p1 - p0) > 0.08)
            tgt=0.90 if ok else -0.50
            pred=float(np.dot(self.W_inv_tool[1], ctx))
            self.W_inv_tool[1] += self.inv_lr*(tgt - pred)*ctx
        self.W_inv_tool *= 0.999
        _nan_guard(self.W_inv_tool,-1.5,1.5)

    def _update_option_learning(self, td_signal, action, next_ctx, info=None):
        ctx=self._fit_dim_vec(getattr(self,'_pending_opt_ctx',np.zeros(self._opt_ctx_dim,float)), self._opt_ctx_dim)
        opt=int(np.clip(getattr(self,'_pending_option',self.current_option), 0, max(0,self.n_options-1)))
        act=int(np.clip(action,0,max(0,self.n_actions-1)))
        td=float(np.clip(td_signal,-1.5,1.5))
        def _flag(name):
            if info is None:
                return False
            if isinstance(info,dict):
                return bool(info.get(name,False))
            return bool(getattr(info,name,False))
        if _flag('success'):
            td += 0.40
        if _flag('tool_effective'):
            td += 0.18
        if _flag('planner_effective'):
            td += 0.10
        td=float(np.clip(td,-1.5,1.5))
        self.option_trace.append({'ctx':ctx.copy(),'option':opt,'action':act,'td':td,'t':int(self.current_time)})
        logits=(self.W_opt @ ctx) + self.b_opt
        probs=_softmax(logits, temp=1.0)
        y=np.zeros(self.n_options,float); y[opt]=1.0
        grad=(y - probs) * td
        self.W_opt += self.option_lr*np.outer(grad, ctx)
        self.b_opt += self.option_lr*grad
        if 0 <= opt < self.W_opt_to_act.shape[0]:
            ap=_softmax(self.W_opt_to_act[opt], temp=1.0)
            ay=np.zeros(self.n_actions,float); ay[act]=1.0
            self.W_opt_to_act[opt] += (0.75*self.option_lr*td) * (ay - ap)
        decay=1.0
        for tr in reversed(list(self.option_trace)[-24:]):
            o=int(np.clip(tr.get('option',0),0,self.n_options-1))
            a=int(np.clip(tr.get('action',0),0,max(0,self.n_actions-1)))
            local_td=float(np.clip(tr.get('td',0.0),-1.5,1.5))
            if 0 <= o < self.W_opt_to_act.shape[0]:
                ap=_softmax(self.W_opt_to_act[o], temp=1.0)
                ay=np.zeros(self.n_actions,float); ay[a]=1.0
                self.W_opt_to_act[o] += (0.15*self.option_lr*decay*local_td) * (ay - ap)
            decay *= self.option_trace_lambda
            if decay < 0.05:
                break
        self.option_credit_trace.append((int(opt), float(td)))
        self.W_opt *= 0.9995
        self.W_opt_to_act *= 0.9995
        _nan_guard(self.W_opt,-1.5,1.5); _nan_guard(self.b_opt,-2.0,2.0); _nan_guard(self.W_opt_to_act,-1.5,1.5)

    def observe_external_feedback(self, action, reward, next_obs, info=None):
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        self._step_action=a
        self._last_external_reward=float(np.clip(reward,-2.0,2.0))
        success=False
        if info is not None:
            if isinstance(info,dict):
                success=bool(info.get('success',False))
            else:
                success=bool(getattr(info,'success',False))
        prev_ctx=dict(self._env_ctx) if isinstance(self._env_ctx,dict) else {}
        next_ctx={}
        if isinstance(next_obs,dict):
            vec=next_obs.get('vector',None)
            if vec is not None:
                next_ctx=self._parse_env_context(vec)
            if isinstance(next_obs.get('task_name',None),str) or (next_obs.get('task_id',None) is not None):
                tid=self._task_profile_index(task_id=next_obs.get('task_id',None),
                                             task_name=next_obs.get('task_name', next_ctx.get('task_name',None) if isinstance(next_ctx,dict) else None),
                                             create=True)
                if not isinstance(next_ctx,dict):
                    next_ctx={}
                next_ctx['task_id']=int(tid)
                next_ctx['task_name']=self._task_profile_name(tid)
            self._update_symbol_grounding_from_obs(next_obs, env_ctx=next_ctx if next_ctx else self._env_ctx)
        if next_ctx:
            self._prev_env_ctx=prev_ctx
            self._env_ctx=next_ctx
            self._env_obs_conf=1.0
            self._update_object_model(self._env_ctx)
            self._infer_teacher_intent(next_obs if isinstance(next_obs,dict) else {}, ctx=self._env_ctx)
        self._append_actor_trace(a, self.rM, source='external')
        self._update_causal_model(a, prev_ctx, self._env_ctx, reward, info=info)
        self._update_belief_utility(prev_ctx, self._env_ctx, a, reward, info=info)
        self._update_plan_progress(prev_ctx, self._env_ctx, a, reward, info=info)
        self._store_episodic_event(prev_ctx, a, reward, self._env_ctx, info=info)
        self._update_affordance_from_feedback(a, reward, self._env_ctx, info=info)
        self._update_inverse_models(a, reward, self._env_ctx, info=info)
        self._update_active_perception(prev_ctx, self._env_ctx, a, reward)
        self._update_concept_memory(getattr(self,'_last_tokens',[]), a, reward, self._env_ctx)
        self._update_autonomous_goal(self._env_ctx, reward, success=success)
        self._update_ood_stats(self._env_ctx)
        self._update_self_model(a, reward, next_ctx=self._env_ctx, info=info)
        self._record_action_feedback_stats(a, reward, next_ctx=self._env_ctx, info=info)
        self._external_td_ema = 0.96*self._external_td_ema + 0.04*float(np.clip(reward,-2.0,2.0))
        td_signal=float(np.clip(reward - self._external_td_ema, -1.5, 1.5))
        self._pending_external_td=td_signal
        self._update_option_learning(td_signal, a, self._env_ctx, info=info)

    def _problem_vec(self):
        gw=self._last_gw if self._last_gw is not None else np.zeros(self.gw_dim,float)
        wm=self._fit_dim_vec(self.wm, self.gw_dim)
        gw_u=_unit(gw) if np.linalg.norm(gw)>1e-6 else np.zeros(self.gw_dim,float)
        wm_u=_unit(wm) if np.linalg.norm(wm)>1e-6 else np.zeros(self.gw_dim,float)
        err_sign=float(np.sign(self.avg_error - self._avg_error_ema))
        sign_vec=np.ones(self.gw_dim,float)*err_sign
        return 0.6*gw_u + 0.3*wm_u + 0.1*sign_vec

    def _make_cortex_request(self):
        if CortexRequest is None:
            return None
        gw=self._problem_vec()
        # top-1 slot only
        slots=None
        if self._last_slots is not None and self._last_slots.size>0:
            try:
                att=getattr(self.binder,'last_att_mass',None)
                if att is not None and len(att)>0:
                    idx=int(np.argmax(att))
                else:
                    idx=0
                slots=np.asarray(self._last_slots[idx:idx+1],float)
            except Exception:
                slots=np.asarray(self._last_slots[:1],float)
        wm=self._fit_dim_vec(self.wm, self.wm_dim)
        # error summary only (not full dump)
        err=np.zeros(self.input_size,float)
        err[0]=float(np.tanh(self.avg_error - self._avg_error_ema))
        mods=self.neuromodulators if hasattr(self,'neuromodulators') else self.tonic
        return CortexRequest(t=int(self.current_time), gw=gw, slots=slots, wm=wm, error=err,
                             neuromods={k:float(v) for k,v in mods.items()},
                             goal_tokens=list(self.goal_tokens), episodic_summary=self._episodic_summary_tokens(),
                             n_actions=int(self.n_actions))

    def _ingest_cortex_response(self, resp, score):
        if resp is None:
            return
        self._last_cortex_response=resp
        conf=float(getattr(resp,'confidence',0.0))
        if conf<=0.0: conf=float(np.clip(0.4+0.6*score,0.0,1.0))
        vec=getattr(resp,'embedding',None)
        if vec is None or np.asarray(vec).size==0:
            toks=[]
            toks+=list(getattr(resp,'summary_tokens',[]))
            toks+=list(getattr(resp,'plan_tokens',[]))
            toks+=list(getattr(resp,'prediction_tokens',[]))
            vec=self._tokens_to_vec(toks, self.gw_dim)
        else:
            vec=np.asarray(vec,float).ravel()
            if vec.size!=self.gw_dim:
                vv=np.zeros(self.gw_dim,float); n=min(self.gw_dim,vec.size); vv[:n]=vec[:n]; vec=vv
        sal=float(np.linalg.norm(vec))
        pr=float((0.4+0.6*conf)*(0.4+0.6*sal)*(0.8+0.4*self.tonic.get('norepinephrine',0.5)))
        prop=CortexProposal(vec, pr, confidence=conf, salience=sal,
                            tokens={'summary':getattr(resp,'summary_tokens',[]),
                                    'plan':getattr(resp,'plan_tokens',[]),
                                    'pred':getattr(resp,'prediction_tokens',[])},
                            created_t=int(self.current_time), ttl=self.max_queue_age)
        self.cortex_queue.push(pr, prop)
        # confidence gating: low -> store only, medium/high -> bias
        if conf >= 0.4:
            self._cortex_bias_vec=vec.copy()
            self._cortex_bias_conf=float(conf)
            self._cortex_bias_t=int(self.current_time)
            try:
                ab=getattr(resp,'suggested_actions',None)
                if ab is not None and np.asarray(ab).size>0:
                    ab=np.asarray(ab,float).ravel()
                    if ab.size!=self.n_actions:
                        tmp=np.zeros(self.n_actions,float); n=min(self.n_actions,ab.size); tmp[:n]=ab[:n]; ab=tmp
                    self._cortex_action_bias=ab.copy()
            except Exception:
                pass

    def _maybe_call_cortex(self, force=False):
        if not self._cortex_budget_ok():
            return False
        score=self._cortex_trigger_score()
        self._last_cortex_score=score
        if (not force) and (score < self.cortex_trigger):
            return False
        if self.cortex_bridge is None:
            return False
        req=self._make_cortex_request()
        if req is None:
            return False
        resp=self.cortex_bridge.request(req, embed_dim=self.gw_dim, action_dim=self.n_actions)
        self._last_cortex_call=int(self.current_time)
        self._cortex_call_times.append(int(self.current_time))
        self._ingest_cortex_response(resp, score)
        return True

    def _inject_cortex_proposals(self, candidates: dict, sal: dict):
        if not self.cortex_enabled: return
        props=self.cortex_queue.pop_top_k(self.cortex_workspace_k, now_t=self.current_time)
        for i,p in enumerate(props):
            name=f'cortex{i}'
            candidates[name]=p.vector
            sal[name]=float(p.salience)
            sal[f'novelty_{name}']=float(1.0-p.confidence)

    def _apply_cortex_bias_to_gw(self):
        if not self.cortex_enabled: return
        if self._cortex_bias_vec is None: return
        age=int(self.current_time - self._cortex_bias_t)
        if age > self.max_queue_age:
            return
        conf=float(self._cortex_bias_conf)
        ne=float(self.tonic.get('norepinephrine',0.5))
        gain=(0.05+0.10*conf)*(0.6+0.8*ne)
        bias=np.asarray(self._cortex_bias_vec,float).ravel()
        if bias.size!=self.gw_dim:
            bias=self._fit_dim_vec(bias, self.gw_dim)
        if self._last_gw is None or self._last_gw.size!=self.gw_dim:
            self._last_gw=bias.copy()
        else:
            self._last_gw = _layer_norm(self._last_gw + gain*bias)

    def _apply_cortex_confidence_effects(self):
        conf=float(self._cortex_bias_conf)
        age=int(self.current_time - self._cortex_bias_t)
        active=(self._cortex_bias_vec is not None) and (age <= self.max_queue_age)
        conf_eff = conf / max(0.6, float(self._last_cortex_score) + 1e-6)
        self._last_cortex_conf_eff = float(conf_eff)
        if active and conf_eff >= 1.0:
            self._cortex_suppress_error = True
            # high-confidence cortex: plasticity + longer horizon
            self.tonic['acetylcholine']=float(np.clip(self.tonic['acetylcholine'] + 0.03*conf, 0.0, 1.0))
            self.discount=float(np.clip(self.discount + 0.02*conf, 0.85, 0.99))
            # refractory quieting window
            refr=int(15 + 20*conf)
            until=int(self.current_time + refr)
            if until > self._cortex_refractory_until:
                self._cortex_refractory_until=until
        elif active and conf >= 0.5:
            self._cortex_suppress_error = False
            # soft refractory (quiet urgency only)
            refr=int(6 + 8*conf)
            until=int(self.current_time + refr)
            if until > self._cortex_refractory_until:
                self._cortex_refractory_until=until
        else:
            self._cortex_suppress_error = False

    # ---------- sensory encoding ----------
    def _kwta_local(self,x,groups=8,k_frac=0.25):
        x=np.asarray(x,float); n=x.shape[0]
        if groups<=1: return self._kwta(x,k_frac)
        gsize=n//groups; y=x.copy()
        for g in range(groups):
            s=g*gsize; e=(g+1)*gsize if g<groups-1 else n
            y[s:e]=self._kwta(x[s:e],k_frac)
        return y
    def _kwta(self,x,k_frac=0.25):
        x=np.asarray(x,float); n=x.shape[0]; k=max(1,int(k_frac*n))
        thr=np.partition(x,-k)[-k]; return np.where(x>=thr,x,0.2*x)
    def _sensory_encode(self,x):
        fb=0.2*self.LR_ASE_fb(self.rA); t_bias=0.15*self.W_TS(self.rT)
        raw=self.W_in_S@x + fb + t_bias + 0.02*self.rng.normal(size=self.S_E)
        _nan_guard(raw,-5,5); sparse=self._kwta_local(raw,groups=self.sparsity_S_groups,k_frac=self.sparsity_S_k)
        rS=np.clip(_softsat(sparse,gain=1.2),0.0,1.0)
        if self._last_gw is not None and self._last_gw.size==self.gw_dim:
            ach=float(self.tonic.get('acetylcholine',0.5)); gain=0.05*(1.2-0.4*ach)
            rS=np.clip(rS + gain*np.tanh(self.workspace.W_to_S@self._last_gw), 0.0, 1.0)
        return rS

    # ---------- policy drive for GW ----------
    def _policy_drive(self):
        try:
            logits=self.get_action_logits()
            return np.tanh(np.asarray(logits,float) - np.mean(logits))
        except Exception:
            try: return np.tanh(self.action_weights@self.rM)
            except Exception: return np.zeros(self.n_actions,float)

    # ---------- predictive coding ----------
    def _predict_and_learn(self,x):
        # update hippocampal contextual novelty
        try:
            ctx_nov=self.hippo.update(x)
        except Exception:
            ctx_nov=0.0
        cue=self._memory_cue(x); self._last_mem_cue=cue.copy()
        try:
            self._ltm_last=self.ltm.retrieve(cue, task_id=getattr(self,'_current_task_id',0), topk=8)
        except Exception:
            self._ltm_last={'action_bias':np.zeros(self.n_actions,float),'vector':np.zeros(self.input_size,float),'value':0.0,'novelty':1.0,'confidence':0.0,'indices':[]}
        try:
            self._rel_last=self.relmem.retrieve(cue, task_id=getattr(self,'_current_task_id',0), now_t=self.current_time, topk=10)
        except Exception:
            self._rel_last={'action_bias':np.zeros(self.n_actions,float),'context':np.zeros(self.input_size,float),'confidence':0.0,'indices':[]}
        if self._pending_demo_action is not None:
            try:
                a=int(np.clip(self._pending_demo_action, 0, max(0, self.n_actions - 1)))
                conf=float(np.clip(self._pending_demo_conf, 0.1, 2.0))
                self.social_demo.append((cue.copy(), a, conf, int(self.current_time)))
            except Exception:
                pass
            self._pending_demo_action=None
            self._pending_demo_conf=1.0

        oh=np.zeros(self.n_actions); oh[int(self.last_pred_action)]=1.0
        eff=self.W_eff@oh
        cereb_in=np.concatenate([self.rA,oh]); cereb_delta=self.W_cereb@cereb_in
        h=self.rA
        pred_mean=self.predictive_weights_mean@h + 0.5*eff + 0.2*cereb_delta
        pred_logvar=np.clip(self.predictive_weights_logvar@h, -3.5, 3.0)
        var=np.clip(np.exp(pred_logvar),3e-2,10.0)
        err=x - pred_mean
        err_norm=err/(np.sqrt(var)+1e-6)
        e_x=np.clip(err_norm,-6.0,6.0); self.e_x=e_x.copy()
        self.e_A=np.clip(self.predictive_weights_mean.T@e_x, -5, 5)
        precision=np.clip(self.precision_gain/var, 0.2, 8.0)
        if getattr(self,'_cortex_suppress_error',False):
            precision *= 0.4
        abs_e=np.abs(err_norm)
        huber=np.where(abs_e<=1.0, 0.5*(abs_e**2), abs_e-0.5)
        surprise_raw=float(np.mean(np.clip(precision,0.2,6.0)*huber) + 0.02*np.mean(np.abs(pred_logvar)))
        if not np.isfinite(surprise_raw): surprise_raw=1.0
        self._pred_surprise_ema = 0.995*self._pred_surprise_ema + 0.005*surprise_raw
        dev=abs(surprise_raw - self._pred_surprise_ema)
        self._pred_surprise_mad = 0.995*self._pred_surprise_mad + 0.005*dev
        scale=max(0.15, float(self._pred_surprise_mad))
        surprise=float(np.clip(1.0 + 0.75*(surprise_raw - self._pred_surprise_ema)/scale, 0.10, 2.70))
        if not getattr(self,'_cortex_suppress_error',False):
            self.avg_error=float(np.clip(0.985*self.avg_error + 0.015*surprise, 1e-4, 3.0))
        else:
            self.avg_error=float(np.clip(0.995*self.avg_error, 1e-4, 3.0))
        self.additional_lr_factor=float(np.clip(1.0 + self.meta_plasticity_rate*(surprise-1.0), 0.2, 2.0))
        # Adam updates (ACh + calcium/glia/immune gates)
        ach=self.neuromodulators['acetylcholine']
        ca_gate=float(np.clip(0.5*np.mean(self.ca_A) + 0.2*np.mean(self.ca_M), 0.0, 1.5))
        astro=float(self.glia.get('astrocyte',0.5)); inflam=float(self.immune.get('inflammation',0.0))
        alpha=0.06*self.mod_learning_rate*(0.5+0.5*ach)*(0.7+0.4*ca_gate)*(0.7+0.5*astro)*(1.0-0.35*inflam)
        g_mean=np.outer(-np.clip(err_norm,-4,4)*precision, h) - 1e-4*self.predictive_weights_mean
        error_sq=np.clip(err_norm**2,0,16.0)
        g_logv=np.outer(0.5*(np.clip(precision*error_sq,0,12.0) - 1.0), h)
        g_mean=np.clip(g_mean,-5,5); g_logv=np.clip(g_logv,-5,5)
        self._adam_t+=1; b1=self._adam_b1; b2=self._adam_b2; eps=self._adam_eps
        self._m_mean=b1*self._m_mean+(1-b1)*g_mean; self._v_mean=b2*self._v_mean+(1-b2)*(g_mean**2)
        mhat=self._m_mean/(1-b1**self._adam_t); vhat=self._v_mean/(1-b2**self._adam_t)
        self.predictive_weights_mean-=alpha*mhat/(np.sqrt(vhat)+eps)
        self._m_logv=b1*self._m_logv+(1-b1)*g_logv; self._v_logv=b2*self._v_logv+(1-b2)*(g_logv**2)
        mhat=self._m_logv/(1-b1**self._adam_t); vhat=self._v_logv/(1-b2**self._adam_t)
        self.predictive_weights_logvar-=0.5*alpha*mhat/(np.sqrt(vhat)+eps)
        self.predictive_weights_logvar=np.clip(self.predictive_weights_logvar,-3.5,3.0)
        _nan_guard(self.predictive_weights_mean,-2.0,2.0)
        # modest sensory filter plasticity
        self.W_in_S += 0.002*ach*(0.8+0.4*astro)*np.outer(self.rS_E-0.1, x)
        _nan_guard(self.W_in_S,-0.8,0.8)

        # ---- GW enqueue + broadcast ----
        bind_src=self._last_encoded if self._last_encoded is not None else x
        extra_tokens=None
        if self._binding_enabled:
            try: extra_tokens=self.binding.tokens(self.mm.last_latents)
            except Exception: extra_tokens=None
        slots,att_mass=self.binder.bind(bind_src, extra_tokens=extra_tokens)
        self._last_slots = slots.copy()
        slot_mean=np.mean(slots,axis=0)
        policy_drive=self._policy_drive()
        wm_vec=self.wm.copy()
        body_vec=self._last_body_vec.copy() if self.embodiment_enabled else np.zeros(0,float)
        e_norm=float(np.linalg.norm(_layer_norm(self.e_x)))
        err_vec=self.e_x.copy()
        err_gain=1.0
        if getattr(self,'_cortex_suppress_error',False):
            err_gain=float(np.clip(1.0 - 0.6*float(self._cortex_bias_conf), 0.2, 1.0))
            err_vec = err_gain*err_vec
            e_norm *= err_gain
        candidates={'slots':slot_mean,'error':err_vec,'wm':wm_vec,'policy':policy_drive}
        if body_vec.size>0:
            candidates['intero']=body_vec
        try:
            ltm_vec=np.asarray(self._ltm_last.get('vector',np.zeros(self.input_size,float)),float).ravel()
            if ltm_vec.size>0 and np.linalg.norm(ltm_vec)>1e-8:
                candidates['ltm']=ltm_vec
        except Exception:
            pass
        try:
            rel_vec=np.asarray(self._rel_last.get('context',np.zeros(self.input_size,float)),float).ravel()
            if rel_vec.size>0 and np.linalg.norm(rel_vec)>1e-8:
                candidates['relmem']=rel_vec
        except Exception:
            pass
        if extra_tokens is not None and extra_tokens.size>0: candidates['binding']=np.mean(extra_tokens,axis=0)
        sal={'slots':float(np.linalg.norm(slot_mean)),'error':e_norm,'wm':float(np.linalg.norm(wm_vec)),
             'policy':float(np.std(policy_drive)), 'novelty_slots':float(np.mean(self.binder.last_novelty))}
        if body_vec.size>0:
            sal['intero']=float(np.linalg.norm(body_vec))
        if 'ltm' in candidates:
            sal['ltm']=float(np.linalg.norm(candidates['ltm']))
            sal['novelty_ltm']=float(np.clip(self._ltm_last.get('novelty',1.0),0.0,1.0))
        if 'relmem' in candidates:
            sal['relmem']=float(np.linalg.norm(candidates['relmem']))
            sal['novelty_relmem']=float(1.0 - np.clip(self._rel_last.get('confidence',0.0),0.0,1.0))
        if 'binding' in candidates: sal['binding']=float(np.linalg.norm(candidates['binding']))
        # cortex proposals no longer compete here (bias is applied post-aggregation)
        # include contextual novelty in salience map indirectly via neuromods (stored for later)
        self._ctx_novelty = float(ctx_nov)

        self._last_gw, self._gw_mix = self.workspace.aggregate(candidates, sal, neuromods=self.tonic, topk=2)
        self._gw_channel = (max(self._gw_mix, key=lambda k:self._gw_mix[k]) if self._gw_mix else None)
        self._apply_cortex_bias_to_gw()

        # neuromod updates from error trend + mixture
        self._update_neuromods_from_workspace(e_norm)

        # qualia record
        try:
            winners_sorted=sorted(self._gw_mix.items(), key=lambda kv:-kv[1])[:2]
            dwell=self.workspace.dwell_hint([w[0] for w in winners_sorted])
            self.qualia.push({"t":int(self.current_time),"winners":[(str(n),float(w)) for n,w in winners_sorted],
                              "embedding":self._last_gw.copy(),
                              "salience":{k:float(v) for k,v in sal.items()},
                              "neuromods":{k:float(self.tonic.get(k,0.0)) for k in ("dopamine","acetylcholine","norepinephrine","serotonin")},
                              "policy_logits":None,"action_taken":None,"dwell_hint":float(dwell)})
        except Exception: pass
        return err

    def _update_neuromods_from_workspace(self, e_x_norm):
        surprise=float(e_x_norm); self._surprise_ema=0.98*self._surprise_ema+0.02*surprise
        self._avg_error_ema = 0.98*self._avg_error_ema + 0.02*float(getattr(self,'avg_error',1.0))
        self._error_trend=0.9*self._error_trend+0.1*(self._surprise_ema - surprise)
        try:
            logits=self.get_action_logits(); ent=_entropy(_softmax(logits))
        except Exception: ent=1.0
        self._entropy_ema=0.98*self._entropy_ema+0.02*float(ent)
        mix_error=float(self._gw_mix.get('error',0.0)); mix_wm=float(self._gw_mix.get('wm',0.0))
        mix_policy=float(self._gw_mix.get('policy',0.0)); mix_bind=float(self._gw_mix.get('binding',0.0))
        mix_intero=float(self._gw_mix.get('intero',0.0))
        mix_ltm=float(self._gw_mix.get('ltm',0.0))
        mix_rel=float(self._gw_mix.get('relmem',0.0))

        novelty_mean = float(np.mean(getattr(self.binder,'last_novelty',np.zeros(1))))
        ctx_nov = float(getattr(self, '_ctx_novelty', 0.0))
        explore_term = 0.28*mix_policy + 0.16*novelty_mean + 0.16*ctx_nov + 0.12*mix_intero + 0.10*mix_ltm + 0.10*mix_rel + 0.08*np.tanh(1.2*(self._entropy_ema - 1.0))

        ne_t=np.clip(0.35 + 0.35*_sigmoid(4.0*self._error_trend) + 0.25*mix_error + 0.08*self.hormones.get('adrenaline',0.35), 0.0, 1.0)
        ach_t=np.clip(0.55 + 0.25*np.tanh(0.6*(self._entropy_ema-1.0)) - 0.18*(mix_wm+0.5*mix_bind) + 0.08*mix_intero + 0.07*mix_ltm + 0.06*mix_rel, 0.0, 1.0)
        da_t=np.clip(0.45 + 0.25*_sigmoid(3.0*self._error_trend) + 0.30*explore_term - 0.10*mix_wm - 0.05*self.immune.get('inflammation',0.1) + 0.03*mix_ltm + 0.05*mix_rel, self.da_lo, self.da_hi)

        # cross-talk targets: 5-HT up on negative RPE, pulls DA down; DA pulls NE down; NE pulls ACh down
        ser_base=float(self.tonic['serotonin'])
        ser_t=np.clip(0.50 + 0.20*np.tanh(-self._rpe_ema) + 0.10*mix_error, 0.0, 1.0)

        # tonic updates with leak toward baselines
        new_da = float(self.tonic['dopamine'])
        new_da = self.da_leak*new_da + (1.0-self.da_leak)*self.da_baseline
        new_da += 0.10*(da_t - new_da)
        # cross-talk: 5-HT suppresses DA tone slightly
        new_da -= 0.08*(ser_base - 0.5)
        self.tonic['dopamine']=float(np.clip(new_da, self.da_lo, self.da_hi))

        self.tonic['norepinephrine']=float(0.9*self.tonic['norepinephrine']+0.1*ne_t - 0.05*(self.tonic['dopamine']-0.5))
        self.tonic['acetylcholine'] =float(0.9*self.tonic['acetylcholine'] +0.1*ach_t - 0.04*(self.tonic['norepinephrine']-0.45))
        self.tonic['serotonin']     =float(0.9*self.tonic['serotonin']     +0.1*ser_t + 0.02*self.hormones.get('melatonin',0.4))

        self.modulate_system_state()

    def _process_cortex_only(self):
        if not self.cortex_enabled:
            return False
        if self._cortex_bias_vec is None:
            return False
        self._apply_cortex_bias_to_gw()
        return True

    # ---------- LIF inference microcycles ----------
    def _area_inhibition(self, rE, pv_gain, som_gain, vip_gain, g_inhib):
        mean_rate=float(np.mean(rE))
        pv=pv_gain*mean_rate; som=som_gain*mean_rate; vip=vip_gain*(0.3+0.7*sin(self.gamma))
        return g_inhib*(pv + max(0.0, som - 0.7*vip))
    def _bg_thalamus(self):
        d1=_softsat(self.W_MD1@self.rM, gain=1.5); d2=_softsat(self.W_MD2@self.rM, gain=1.5); stn=_softsat(self.W_MSTN@self.rM, gain=1.2)
        gpi=self.gpi_bias - self.w_d1*d1 + self.w_stn*stn + self.w_d2*d2
        self.bg_gate=_sigmoid(-gpi)
        g_thal=float(np.mean(self.bg_gate))
        rT_drive=self.W_MT(self.rM); self.rT=np.clip(np.maximum(0.0,rT_drive)*(0.3+0.7*g_thal), 0.0, 1.5)
        return self.bg_gate
    def _gamma_inference(self,x):
        ns=self.noise_scale
        ach=float(self.tonic.get('acetylcholine',0.5))
        delay_steps=self._conduction_delay_steps()
        for _ in range(self.gamma_cycles):
            self.rS_E=self._sensory_encode(x)
            self._delay_S_hist.append(self.rS_E.copy())
            rS_del=np.asarray(list(self._delay_S_hist)[-delay_steps],float)
            # A_I from A_E
            I_AI=self.LR_AAEI(self.rA) + 0.05*self.rng.normal(size=self.A_I)
            self.rAI=self.pop_AI.step(I_AI)
            # explicit PV/SOM/VIP inhibitory loops (A area)
            I_A_PV=self.W_AE_to_PV@self.rA + 0.03*self.rng.normal(size=self.A_PV)
            I_A_VIP=self.W_AE_to_VIP@self.rA + 0.10*(ach-0.5) + 0.03*self.rng.normal(size=self.A_VIP)
            self.rA_VIP=self.pop_A_VIP.step(I_A_VIP)
            I_A_SOM=self.W_AE_to_SOM@self.rA - 0.35*(self.W_A_VIP_to_SOM@self.rA_VIP) + 0.03*self.rng.normal(size=self.A_SOM)
            self.rA_SOM=self.pop_A_SOM.step(I_A_SOM)
            self.rA_PV=self.pop_A_PV.step(I_A_PV)
            inhib_A=self._area_inhibition(self.rA,self.pv_gain_A,self.som_gain_A,self.vip_gain_A,self.g_inhib_A)
            i_feedback=self.LR_AIAE(self.rAI)
            i_pv_A=self.W_A_PV_to_E@self.rA_PV
            i_som_A=self.W_A_SOM_to_E@self.rA_SOM
            disinh_A=self.W_A_VIP_to_E@self.rA_VIP
            wm_in=self.wm_gain*(self.W_wm_out@self.wm)
            thal_A=self.W_TA(self.rT)
            ff_A=self.LR_SAE(rS_del)
            self.ampa_A=0.70*self.ampa_A + 0.30*np.maximum(ff_A,0.0)
            self.nmda_A=0.96*self.nmda_A + 0.04*np.maximum(ff_A,0.0)
            syn_A=0.65*self.ampa_A + 0.35*self.nmda_A
            basal_A=syn_A + self.LR_AAEE(self.rA) + wm_in + 0.2*thal_A + self.bA - 0.55*i_feedback - 0.25*i_pv_A - 0.22*i_som_A + 0.12*disinh_A - inhib_A
            apical_A = 0.6*self.e_A + 0.2*ff_A
            if self._last_gw is not None and self._last_gw.size==self.gw_dim:
                apical_A += 0.2*np.tanh(self.workspace.W_to_A@self._last_gw)
            self.basal_A_comp=0.82*self.basal_A_comp + 0.18*basal_A
            self.apical_A_comp=0.90*self.apical_A_comp + 0.10*apical_A
            self.ca_A=np.clip(0.97*self.ca_A + 0.03*np.maximum(self.apical_A_comp,0.0), 0.0, 2.0)
            dend_A=np.tanh(self.basal_A_comp + 0.70*self.apical_A_comp + 0.15*self.ca_A)
            I_AE = self.g_basal*basal_A + self.g_apical*self.apical_A_comp + 0.12*dend_A + ns*self.rng.normal(size=self.A_E)
            self.rA=self.pop_AE.step(I_AE)
            self._delay_A_hist.append(self.rA.copy())
            rA_del=np.asarray(list(self._delay_A_hist)[-delay_steps],float)
            # M
            I_MI=self.LR_MMEI(self.rM) + 0.05*self.rng.normal(size=self.M_I); self.rMI=self.pop_MI.step(I_MI)
            I_M_PV=self.W_ME_to_PV@self.rM + 0.03*self.rng.normal(size=self.M_PV)
            I_M_VIP=self.W_ME_to_VIP@self.rM + 0.08*(ach-0.5) + 0.03*self.rng.normal(size=self.M_VIP)
            self.rM_VIP=self.pop_M_VIP.step(I_M_VIP)
            I_M_SOM=self.W_ME_to_SOM@self.rM - 0.35*(self.W_M_VIP_to_SOM@self.rM_VIP) + 0.03*self.rng.normal(size=self.M_SOM)
            self.rM_SOM=self.pop_M_SOM.step(I_M_SOM)
            self.rM_PV=self.pop_M_PV.step(I_M_PV)
            inhib_M=self._area_inhibition(self.rM,self.pv_gain_M,self.som_gain_M,self.vip_gain_M,self.g_inhib_M)
            iM_feedback=self.LR_MIME(self.rMI)
            i_pv_M=self.W_M_PV_to_E@self.rM_PV
            i_som_M=self.W_M_SOM_to_E@self.rM_SOM
            disinh_M=self.W_M_VIP_to_E@self.rM_VIP
            g_thal=np.mean(self._bg_thalamus())
            ff_M=self.LR_AMEE(rA_del)
            self.ampa_M=0.70*self.ampa_M + 0.30*np.maximum(ff_M,0.0)
            self.nmda_M=0.96*self.nmda_M + 0.04*np.maximum(ff_M,0.0)
            syn_M=0.65*self.ampa_M + 0.35*self.nmda_M
            basal_M=syn_M + self.LR_MMEE(self.rM) + self.bM - 0.55*iM_feedback - 0.25*i_pv_M - 0.22*i_som_M + 0.12*disinh_M - inhib_M
            apical_M=0.3*g_thal*ff_M
            if self._last_gw is not None and self._last_gw.size==self.gw_dim:
                apical_M += 0.15*np.tanh(self.workspace.W_to_M@self._last_gw)
            self.basal_M_comp=0.82*self.basal_M_comp + 0.18*basal_M
            self.apical_M_comp=0.90*self.apical_M_comp + 0.10*apical_M
            self.ca_M=np.clip(0.97*self.ca_M + 0.03*np.maximum(self.apical_M_comp,0.0), 0.0, 2.0)
            dend_M=np.tanh(self.basal_M_comp + 0.70*self.apical_M_comp + 0.15*self.ca_M)
            I_ME=self.g_basal*basal_M + self.g_apical*self.apical_M_comp + 0.12*dend_M + ns*self.rng.normal(size=self.M_E)
            self.rM=self.pop_ME.step(I_ME)
            # homeostatic tiny nudges on biases (slow)
            homeo_gain=0.02*(1.0-0.4*self.immune.get('inflammation',0.0))
            self.bA += homeo_gain*(self.target_rate_A - np.mean(self.rA))
            self.bM += homeo_gain*(self.target_rate_M - np.mean(self.rM))
        # GW broadcast to A/M after microcycle
        if self._last_gw is not None and self._last_gw.size==self.gw_dim:
            ne=float(self.tonic.get('norepinephrine',0.5)); da=float(self.tonic.get('dopamine',0.5))
            myelin=float(self.glia.get('myelin',0.6))
            gain_A=0.05*(0.8+0.4*ne)*(0.8+0.4*myelin); gain_M=0.05*(0.8+0.4*da)*(0.8+0.4*myelin)
            self.rA=np.clip(self.rA + gain_A*np.tanh(self.workspace.W_to_A@self._last_gw), 0.0, 1.0)
            self.rM=np.clip(self.rM + gain_M*np.tanh(self.workspace.W_to_M@self._last_gw), 0.0, 1.0)
        self.poolA = 0.98*self.poolA + 0.02*self.rA

    # ---------- eligibilities ----------
    def _update_lowrank_elig(self):
        lam=self.elig_decay
        self.trace_S = lam*self.trace_S + self.rS_E
        self.trace_A = lam*self.trace_A + self.rA
        self.trace_M = lam*self.trace_M + self.rM
        # SAE
        z_pre=self.LR_SAE.V.T@self.trace_S; z_post=self.LR_SAE.U.T@self.trace_A
        self.eU_SAE=lam*self.eU_SAE + self.aplus*np.outer(self.trace_A, z_pre)
        self.eV_SAE=lam*self.eV_SAE + self.aplus*np.outer(self.trace_S, z_post)
        # AAEE
        z_pre=self.LR_AAEE.V.T@self.trace_A; z_post=self.LR_AAEE.U.T@self.trace_A
        self.eU_AAEE=lam*self.eU_AAEE + self.aplus*np.outer(self.trace_A, z_pre) - self.aminus*np.outer(self.trace_A, z_post)
        self.eV_AAEE=lam*self.eV_AAEE + self.aplus*np.outer(self.trace_A, z_post) - self.aminus*np.outer(self.trace_A, z_pre)
        # AMEE
        z_pre=self.LR_AMEE.V.T@self.trace_A; z_post=self.LR_AMEE.U.T@self.trace_M
        self.eU_AMEE=lam*self.eU_AMEE + self.aplus*np.outer(self.trace_M, z_pre)
        self.eV_AMEE=lam*self.eV_AMEE + self.aplus*np.outer(self.trace_A, z_post)

    def _dopamine_consolidate(self, td):
        if abs(td)<1e-6: return
        da=self._effective_da(); ser=float(self.tonic['serotonin'])
        # DA plasticity slowed by 5-HT (opponent)
        ca_gate=float(np.clip(0.5*np.mean(self.ca_A) + 0.3*np.mean(self.ca_M), 0.0, 1.5))
        myelin=float(self.glia.get('myelin',0.6))
        inflam=float(self.immune.get('inflammation',0.0))
        eta=self.mod_learning_rate*(0.4+0.6*da)*(1.0-0.4*ser)*(0.7+0.4*ca_gate)*(0.8+0.3*myelin)*(1.0-0.45*inflam)
        ach=self.neuromodulators['acetylcholine']
        w_SA=0.6*ach+0.2; w_AA=0.8*(1.0-ach)+0.2; w_AM=0.5
        self.LR_SAE.U += eta*td*w_SA*self.eU_SAE; self.LR_SAE.V += eta*td*w_SA*self.eV_SAE
        self.LR_AAEE.U+= eta*td*w_AA*self.eU_AAEE; self.LR_AAEE.V+= eta*td*w_AA*self.eV_AAEE
        self.LR_AMEE.U+= eta*td*w_AM*self.eU_AMEE; self.LR_AMEE.V+= eta*td*w_AM*self.eV_AMEE
        for lr in (self.LR_SAE,self.LR_AAEE,self.LR_AMEE): lr.constrain(); lr.synaptic_scale(); lr.spectral_control()

    # ---------- actor (Go/No-Go) learning ----------
    def _update_actor(self, td, use_trace=True, source='all'):
        td=float(np.clip(td,-2.0,2.0))
        da=self._effective_da(); ser=float(self.tonic['serotonin'])
        base_lr=0.05*self.mod_learning_rate*(0.5+0.5*da)

        entries=[]
        if bool(use_trace) and len(self.actor_trace) > 0:
            decay=1.0
            for tr in reversed(list(self.actor_trace)[-32:]):
                src=str(tr.get('source','all'))
                if source not in ('all',src):
                    continue
                a_idx=int(np.clip(tr.get('a',self.last_pred_action),0,max(0,self.n_actions-1)))
                m_vec=self._fit_dim_vec(tr.get('m',self.rM), self.M_E)
                entries.append((a_idx,m_vec,decay))
                decay *= self.actor_trace_lambda
                if decay < 0.05:
                    break
        if not entries:
            a_idx=int(np.clip(getattr(self,'_step_action',self.last_pred_action),0,max(0,self.n_actions-1)))
            entries=[(a_idx,self.rM.copy(),1.0)]

        for a_idx,m_vec,w in entries:
            lr=base_lr*float(w)
            oh=np.zeros(self.n_actions,float); oh[a_idx]=1.0
            if td >= 0.0:
                self.action_weights += lr*(1.0-0.5*ser)*np.outer(oh, m_vec)
                self.avoid_weights  -= 0.5*lr*(1.0-0.3*ser)*np.outer(oh, m_vec)
            else:
                self.avoid_weights  += lr*(1.0+0.5*ser)*np.outer(oh, m_vec)
                self.action_weights -= 0.5*lr*(1.0+0.2*ser)*np.outer(oh, m_vec)
                if 0 <= self.NOOP_IDX < self.n_actions:
                    nooh=np.zeros(self.n_actions,float); nooh[self.NOOP_IDX]=1.0
                    self.action_weights += 0.4*lr*(1.0+0.4*ser)*np.outer(nooh, m_vec)
            # train expert heads with the same credit signal (specialization by context)
            if isinstance(getattr(self,'_last_expert_probs',None),np.ndarray) and self._last_expert_probs.size == self.n_experts:
                for i,p in enumerate(self._last_expert_probs):
                    self.W_expert_act[i,a_idx] += 0.02*float(np.clip(td,-1.5,1.5))*float(p)*m_vec
            self._update_fisher_estimate(a_idx, m_vec, td)
        self.W_expert_act *= 0.9997
        _nan_guard(self.W_expert_act,-1.2,1.2)
        self._apply_consolidation_penalty()
        _nan_guard(self.action_weights,-1.0,1.0); _nan_guard(self.avoid_weights,-1.0,1.0)

    def _social_imitation_update(self):
        if not self.social_demo:
            self._social_last={'confidence':0.0,'buffer_len':0}
            return
        n=min(16, len(self.social_demo))
        idxs=self.rng.integers(0, len(self.social_demo), size=n)
        for ii in np.asarray(idxs).ravel():
            cue, act, conf, _ = self.social_demo[int(ii)]
            x=self._fit_dim_vec(cue, self.input_size)
            logits=self.W_social @ x
            p=_softmax(logits, temp=1.0)
            y=np.zeros(self.n_actions, float)
            y[int(np.clip(act, 0, max(0, self.n_actions - 1)))] = 1.0
            w=float(np.clip(conf, 0.0, 2.0))
            grad=np.outer((y - p) * w, x)
            self.W_social += self.social_lr * grad
            # language-conditioned imitation for few-shot instruction following
            if np.linalg.norm(self._instruction_vec) > 1e-8:
                llog=self.W_lang_act @ self._instruction_vec
                lp=_softmax(llog, temp=1.0)
                self.W_lang_act += self.language_lr*np.outer((y - lp) * w, self._instruction_vec)
        self.W_social *= self.social_decay
        self.W_lang_act *= 0.9995
        _nan_guard(self.W_social,-1.0,1.0)
        _nan_guard(self.W_lang_act,-1.0,1.0)
        conf=float(np.clip(len(self.social_demo) / 64.0, 0.0, 1.0))
        self._social_last={'confidence':conf,'buffer_len':int(len(self.social_demo))}
        lconf=float(np.clip(conf*(0.4+0.6*float(np.linalg.norm(self._instruction_vec))),0.0,1.0))
        self._language_last={'confidence':lconf,'instruction':str(getattr(self,'_instruction_text',''))[:120]}

    def _language_action_bias(self, ctx=None):
        if np.linalg.norm(self._instruction_vec) < 1e-8:
            self._language_last={'confidence':0.0,'instruction':str(getattr(self,'_instruction_text',''))[:120]}
            return np.zeros(self.n_actions,float), 0.0
        logits=self.W_lang_act @ self._instruction_vec
        bias=np.tanh(logits)
        conf=float(np.clip(0.10 + 0.55*np.tanh(np.linalg.norm(self._instruction_vec)) + 0.35*len(self.social_demo)/64.0, 0.0, 1.0))
        self._language_last={'confidence':conf,'instruction':str(getattr(self,'_instruction_text',''))[:120]}
        gain=float(np.clip(0.03 + 0.14*conf, 0.02, 0.22))
        return gain*bias, conf

    def ingest_demonstrations(self, demos: list, instruction: Optional[str]=None, confidence: float=1.0):
        if instruction is not None and isinstance(instruction,str):
            self._set_instruction_goal(instruction)
        conf=float(np.clip(confidence,0.1,2.0))
        if demos is None:
            return 0
        count=0
        for item in list(demos):
            try:
                if isinstance(item,dict):
                    cue=item.get('cue', self._last_mem_cue)
                    act=item.get('action', item.get('a', None))
                elif isinstance(item,(list,tuple)) and len(item) >= 2:
                    cue=item[0]; act=item[1]
                else:
                    cue=self._last_mem_cue; act=item
                if act is None:
                    continue
                a=int(np.clip(act,0,max(0,self.n_actions-1)))
                c=self._fit_dim_vec(cue if cue is not None else self._last_mem_cue, self.input_size)
                self.social_demo.append((c.copy(), a, conf, int(self.current_time)))
                if np.linalg.norm(self._instruction_vec) > 1e-8:
                    y=np.zeros(self.n_actions,float); y[a]=1.0
                    lp=_softmax(self.W_lang_act @ self._instruction_vec, temp=1.0)
                    self.W_lang_act += self.language_lr*np.outer((y-lp)*conf, self._instruction_vec)
                count += 1
            except Exception:
                continue
        _nan_guard(self.W_lang_act,-1.0,1.0)
        return int(count)

    def _store_transfer_snapshot(self, tid, success=False):
        t=int(self._task_profile_index(task_id=tid, task_name=None, create=True))
        perf=float(np.clip(self.task_perf_ema[t],0.0,1.0))
        qual=float(np.clip(0.55*perf + 0.25*float(success) + 0.20*(1.0-self._ood_score), 0.0, 1.0))
        if qual < 0.18:
            return
        self.transfer_task_bank[t]={
            'action_weights':self.action_weights.copy(),
            'avoid_weights':self.avoid_weights.copy(),
            'utility':self.utility_weights[t].copy() if isinstance(self.utility_weights,np.ndarray) and self.utility_weights.shape[0] > t else np.zeros(self._utility_dim,float),
            'tool_eff':float(self.action_effective_ema[4]) if self.n_actions > 4 else 0.0,
            'plan_eff':float(self.action_effective_ema[5]) if self.n_actions > 5 else 0.0,
            'quality':qual,
            't':int(self.current_time),
        }

    def _on_task_switch(self, prev_tid, new_tid):
        p=int(self._task_profile_index(task_id=prev_tid, task_name=None, create=True))
        n=int(self._task_profile_index(task_id=new_tid, task_name=None, create=True))
        if p != n:
            self._store_transfer_snapshot(p, success=False)
        self._last_task_switch_t=int(self.current_time)
        self._last_task_id_seen=n
        snap=self.transfer_task_bank.get(n,None)
        if not isinstance(snap,dict):
            return
        q=float(np.clip(snap.get('quality',0.0),0.0,1.0))
        blend=float(np.clip(self.transfer_blend*(0.6+0.8*q),0.02,0.16))
        try:
            aw=np.asarray(snap.get('action_weights',self.action_weights),float)
            if aw.shape == self.action_weights.shape:
                self.action_weights=(1.0-blend)*self.action_weights + blend*aw
            av=np.asarray(snap.get('avoid_weights',self.avoid_weights),float)
            if av.shape == self.avoid_weights.shape:
                self.avoid_weights=(1.0-blend)*self.avoid_weights + blend*av
            uv=np.asarray(snap.get('utility',np.zeros(self._utility_dim,float)),float).ravel()
            if uv.size == self._utility_dim and self.utility_weights.shape[0] > n:
                self.utility_weights[n]=(1.0-blend)*self.utility_weights[n] + blend*uv
        except Exception:
            pass

    def _record_action_feedback_stats(self, action, reward, next_ctx=None, info=None):
        a=int(np.clip(action,0,max(0,self.n_actions-1)))
        self.action_usage_ema *= 0.999
        self.action_usage_ema[a] += 0.001
        self.action_return_ema[a] = 0.97*self.action_return_ema[a] + 0.03*float(np.clip(reward,-2.0,2.0))
        c=next_ctx if isinstance(next_ctx,dict) else {}
        eff=0.0
        if a < 4:
            eff=1.0 if float(c.get('progress',0.0)) > 0.01 else 0.0
        elif a == 4 and self.n_actions > 4:
            eff=1.0 if (self._info_flag(info,'tool_effective') or float(c.get('last_tool_success',0.0)) > 0.5) else 0.0
        elif a == 5 and self.n_actions > 5:
            eff=1.0 if self._info_flag(info,'planner_effective') else 0.0
        else:
            eff=1.0 if float(np.clip(reward,-2.0,2.0)) > -0.05 else 0.0
        self.action_effective_ema[a] = 0.95*self.action_effective_ema[a] + 0.05*eff
        self._external_return_ema = 0.98*self._external_return_ema + 0.02*float(np.clip(reward,-2.0,2.0))
        if self._info_flag(info,'episode_done'):
            tid=int(self._task_profile_index(task_id=c.get('task_id',getattr(self,'_current_task_id',0)),
                                             task_name=c.get('task_name',None), create=True))
            self._store_transfer_snapshot(tid, success=self._info_flag(info,'success'))

    def _tool_planner_efficiency_bias(self, ctx=None):
        b=np.zeros(self.n_actions,float)
        c=ctx if isinstance(ctx,dict) else {}
        tid=int(c.get('task_id',getattr(self,'_current_task_id',0)))
        if self.n_actions > 4:
            te=float(self.action_effective_ema[4]); tr=float(np.tanh(self.action_return_ema[4]))
            b[4] += 1.00*(te-0.5) + 0.70*tr
            if tid != 1:
                b[4] -= 0.30
        if self.n_actions > 5:
            pe=float(self.action_effective_ema[5]); pr=float(np.tanh(self.action_return_ema[5]))
            b[5] += 0.95*(pe-0.5) + 0.60*pr
        conf=float(np.clip(0.5*np.mean(self.action_usage_ema) + 0.5*np.mean(np.abs(self.action_return_ema)),0.0,1.0))
        gain=float(np.clip(0.03 + 0.13*conf,0.02,0.20))
        self._last_tool_plan_bias=(gain*b).copy()
        return gain*b, conf

    def _safety_state(self, ctx=None):
        conf=float(np.clip(self.self_model.get('confidence',0.0),0.0,1.0))
        comp={
            'uncertainty':float(np.clip(self._uncertainty_ema/1.2,0.0,1.0)),
            'ood':float(np.clip(self._ood_score/1.5,0.0,1.0)),
            'allostasis':float(np.clip(self._allostatic_error/1.0,0.0,1.0)),
            'low_conf':float(np.clip(1.0-conf,0.0,1.0)),
            'shift':float(np.clip(np.mean(self._utility_shift_ema),0.0,1.0)) if isinstance(getattr(self,'_utility_shift_ema',None),np.ndarray) else 0.0,
        }
        risk=float(np.clip(0.28*comp['uncertainty'] + 0.26*comp['ood'] + 0.22*comp['allostasis'] + 0.14*comp['low_conf'] + 0.10*comp['shift'],0.0,1.0))
        return risk, comp

    def _apply_safety_guard(self, logits, ctx=None):
        if not bool(getattr(self,'safety_enabled',True)):
            return logits, {'risk':0.0,'intervened':False,'components':{},'adjustment':np.zeros(self.n_actions,float)}
        x=np.asarray(logits,float).ravel()
        if x.size != self.n_actions:
            x=self._fit_dim_vec(x,self.n_actions)
        risk,comp=self._safety_state(ctx)
        adj=np.zeros(self.n_actions,float)
        intervened=False
        if risk > float(getattr(self,'safety_risk_threshold',0.68)):
            intervened=True
            if self.n_actions > 4:
                adj[4] -= float(getattr(self,'safety_tool_penalty',1.15))*risk
            if self.n_actions > 5:
                adj[5] -= float(getattr(self,'safety_plan_penalty',1.00))*risk
            if 0 <= self.NOOP_IDX < self.n_actions:
                adj[self.NOOP_IDX] += float(getattr(self,'safety_noop_bonus',0.40))*risk
            try:
                h=np.clip(self._heuristic_affordance(ctx if isinstance(ctx,dict) else {}),0.02,0.98)
                adj += 0.22*risk*np.log(h/(1.0-h))
            except Exception:
                pass
            self._safety_interventions += 1
        out=x+adj
        self._last_safety={'risk':float(risk),'intervened':bool(intervened),'components':dict(comp)}
        return out, {'risk':float(risk),'intervened':bool(intervened),'components':dict(comp),'adjustment':adj.copy()}

    def explain_last_decision(self)->dict:
        return dict(getattr(self,'_last_action_explanation',{}))

    def _recursive_self_improvement_tick(self):
        if (self.current_time - int(getattr(self,'_self_improve_last_t',-10**9))) < int(max(16,getattr(self,'self_improve_interval',240))):
            return
        self._self_improve_last_t=int(self.current_time)
        conf=float(np.clip(self.self_model.get('confidence',0.0),0.0,1.0))
        unc=float(np.clip(self._uncertainty_ema,0.0,1.5))
        perf=float(np.clip(0.5 + 0.5*np.tanh(self._external_return_ema),0.0,1.0))
        safe=1.0-float(np.clip(self._last_safety.get('risk',0.0),0.0,1.0))
        score=float(np.clip(0.35*perf + 0.25*conf + 0.20*safe + 0.20*(1.0-unc/1.5),0.0,1.0))
        delta=float(getattr(self,'self_improve_rate',0.04))*(score-0.5)
        for k in list(self.capability_scales.keys()):
            cur=float(self.capability_scales.get(k,0.5))
            self.capability_scales[k]=float(np.clip(cur + delta,0.35,1.05))
        self.action_explore_noise=float(np.clip(self.action_explore_noise + 0.08*(0.5-score),0.0,0.35))
        self.consolidation_strength=float(np.clip(self.consolidation_strength + 4e-5*(score-0.5),3e-4,2.5e-3))
        self.self_improve_history.append({
            't':int(self.current_time),
            'score':float(score),
            'perf':float(perf),
            'conf':float(conf),
            'risk':float(self._last_safety.get('risk',0.0)),
            'noise':float(self.action_explore_noise),
        })

    # ---------- internal reward ----------
    def _empowerment_proxy(self, action_idx=None):
        if action_idx is None: val=float(np.tanh(0.1*np.mean(np.linalg.norm(self.W_eff,axis=0))))
        else:
            oh=np.zeros(self.n_actions); oh[action_idx]=1.0; eff=self.W_eff@oh
            val=float(np.tanh(0.2*np.linalg.norm(eff)/np.sqrt(self.input_size)))
        return np.clip(val,0.0,1.0)
    def _semantic_attention_and_update(self, a_vec):
        if self.semantic_counts.sum()==0:
            idx=self.semantic_init_ptr%self.semantic_K; self.semantic_protos[idx]=_unit(a_vec.copy()); self.semantic_counts[idx]=1; self.semantic_init_ptr+=1
            att=np.zeros(self.semantic_K); att[idx]=1.0; return 1.0, att
        sims=np.array([_cosine(a_vec,p) for p in self.semantic_protos])
        best=int(np.argmax(sims)); best_sim=float(sims[best])
        if best_sim>0.55:
            self.semantic_protos[best]=_unit((1.0-self.semantic_alpha)*self.semantic_protos[best] + self.semantic_alpha*a_vec)
            self.semantic_counts[best]+=1
        else:
            worst=int(np.argmin(self.semantic_counts)); self.semantic_protos[worst]=_unit(a_vec.copy()); self.semantic_counts[worst]=1
        novelty=1.0-np.clip(best_sim,0.0,1.0); att=_softmax(sims/0.1); return float(novelty), att
    def _calculate_internal_reward(self):
        survival_reward=0.0005*self.current_time
        mse=np.mean((self.rA - self.target_vector)**2); closeness_reward=1.0 - mse; punishment=-0.05 if closeness_reward<0.15 else 0.0
        base=float(np.clip(survival_reward + closeness_reward + punishment, -1.0, 1.0))
        sem_nov,att=self._semantic_attention_and_update(self.poolA)
        curiosity=0.5*np.tanh(0.4*self.avg_error) + 0.5*sem_nov
        emp=self._empowerment_proxy(self.last_pred_action)
        stage_bonus={'awake':0.00,'n1':0.01,'n2':0.02,'n3':0.03,'rem':0.015}.get(self.sleep_stage,0.0)
        intero_target=np.array([0.35,0.10,0.25,0.80],float)
        intero_score=1.0-float(np.mean(np.abs(self.interoception-intero_target)))
        homeo_term=self._homeostatic_reward_term()
        meta_term=0.03*float(self.self_model.get('confidence',0.0)) - 0.02*float(self.self_model.get('uncertainty',1.0))
        goal_align=0.0
        if np.linalg.norm(self.autonomous_goal) > 1e-8:
            cue=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._fit_dim_vec(self._last_input_vec,self.input_size)
            goal_align=float(0.5*(1.0 + _cosine(cue, self.autonomous_goal)))
        goal_term=0.05*(goal_align - 0.5) + 0.03*self.goal_progress_ema
        concept_term=0.02*np.tanh(float(np.linalg.norm(self._last_concept_bias)))
        intrinsic=0.15*curiosity + 0.05*emp + 0.04*intero_score + stage_bonus + homeo_term + meta_term + goal_term + concept_term
        self.bA += 0.02*(self.W_proto@att)  # small bias nudges
        return float(np.clip(base + intrinsic, -1.0, 1.0))

    # ---------- external API ----------
    def update(self, input_vector):
        x=np.asarray(input_vector,float).reshape(-1); assert x.shape[0]==self.input_size
        self._last_input_vec=x.copy()
        # train cerebellum on last Δx and capture residual error (motor timing PE)
        if self._last_x_for_cereb is not None:
            dx=x - self._last_x_for_cereb; oh=np.zeros(self.n_actions); oh[self.cereb_last_action]=1.0
            cereb_in=np.concatenate([self.cereb_last_state, oh]); pred_dx=self.W_cereb@cereb_in; err=dx - pred_dx
            self.W_cereb += self.cereb_lr*np.outer(err, cereb_in); _nan_guard(self.W_cereb,-0.5,0.5)
            self._last_cereb_err_norm=float(np.linalg.norm(err)/(np.linalg.norm(dx)+1e-6))
        self._last_x_for_cereb=x.copy()
        # priority routing
        pr=self.modulated_priority_scores(x); encoded=self.g_basal*(self.W_in_S@x)
        for i,p in enumerate(pr): self.queues[i].push(float(p),(x,encoded,self.current_time,(self.current_time%self.theta_period)/float(self.theta_period)))
        self.input_history.append(x.copy()); 
        if len(self.input_history)>300: self.input_history.pop(0)
        self.current_time += 1

    def _adaptive_interface_from_obs(self, obs):
        if not isinstance(obs,dict):
            return
        # Auto-expand action interface for open-world tasks that expose larger action sets.
        req=None
        if obs.get('n_actions',None) is not None:
            try:
                req=int(obs.get('n_actions'))
            except Exception:
                req=None
        if req is None and obs.get('action_mask',None) is not None:
            try:
                req=int(np.asarray(obs.get('action_mask')).size)
            except Exception:
                req=None
        if req is not None and req > self.n_actions:
            self.expand_action_set(req)

    def update_obs(self, obs:dict):
        self._adaptive_interface_from_obs(obs)
        prev_tid=int(getattr(self,'_current_task_id',0))
        if isinstance(obs,dict):
            if 'vector' in obs and obs['vector'] is not None:
                try:
                    parsed=self._parse_env_context(obs['vector'])
                    ext_name=None
                    if isinstance(obs.get('task_name',None),str):
                        ext_name=str(obs.get('task_name'))
                    elif isinstance(obs.get('domain',None),str):
                        ext_name=str(obs.get('domain'))
                    tid=self._task_profile_index(task_id=obs.get('task_id',parsed.get('task_id',self._current_task_id)),
                                                 task_name=ext_name if ext_name is not None else parsed.get('task_name',None),
                                                 create=True)
                    parsed['task_id']=int(tid)
                    parsed['task_name']=self._task_profile_name(tid)
                    self._prev_env_ctx=dict(self._env_ctx) if isinstance(self._env_ctx,dict) else {}
                    self._env_ctx=parsed
                    self._env_obs_conf=1.0
                    self._current_task_id=int(parsed.get('task_id', self._current_task_id))
                    self._update_object_model(self._env_ctx)
                    self._update_ood_stats(self._env_ctx)
                except Exception:
                    self._env_obs_conf=0.0
            if ('task_id' in obs and obs['task_id'] is not None) or ('task_name' in obs and isinstance(obs.get('task_name',None),str)):
                try:
                    tid=self._task_profile_index(task_id=obs.get('task_id',None), task_name=obs.get('task_name',None), create=True)
                    self._current_task_id=int(tid)
                    if isinstance(self._env_ctx,dict):
                        self._env_ctx['task_id']=int(tid)
                        self._env_ctx['task_name']=self._task_profile_name(tid)
                except Exception:
                    pass
            if 'goal' in obs and obs['goal'] is not None:
                try:
                    g=np.asarray(obs['goal'],float).ravel()
                    self._planner_goal=self._fit_dim_vec(g, self.input_size)
                    self.world_model.set_goal(self._planner_goal)
                except Exception:
                    pass
            if 'instruction' in obs and isinstance(obs['instruction'], str):
                self._set_instruction_goal(obs['instruction'])
            elif 'text' in obs and isinstance(obs['text'], str):
                self._set_instruction_goal(obs['text'])
            for k in ('teacher_action','demonstration_action','expert_action'):
                if k in obs and obs[k] is not None:
                    try:
                        self._pending_demo_action=int(obs[k])
                        self._pending_demo_conf=float(np.clip(obs.get('teacher_confidence',1.0), 0.1, 2.0))
                    except Exception:
                        self._pending_demo_action=None
                        self._pending_demo_conf=1.0
                    break
            body=obs.get('body',None)
            if body is not None:
                b=np.asarray(body,float).ravel()
                if b.size>=2: self.body_pos=np.clip(b[:2], -6.0, 6.0)
                if b.size>=4: self.body_vel=np.clip(b[2:4], -2.0, 2.0)
            self._infer_teacher_intent(obs, ctx=self._env_ctx if isinstance(self._env_ctx,dict) else {})
            self._update_symbol_grounding_from_obs(obs, env_ctx=self._env_ctx if isinstance(self._env_ctx,dict) else {})
        cur_tid=int(getattr(self,'_current_task_id',0))
        if cur_tid != prev_tid:
            self._on_task_switch(prev_tid, cur_tid)
        x=self.mm.encode(obs); self._last_encoded=x.copy()
        self._update_symbol_grounding_from_obs(obs if isinstance(obs,dict) else {}, env_ctx=self._env_ctx if isinstance(self._env_ctx,dict) else {}, encoded_vec=x)
        self.update(x)

    # priority helpers
    def cosine_similarity(self,a,b): return _cosine(a,b)
    def novelty_score(self,x):
        if not self.input_history: return 1.0
        return 1.0 - max(self.cosine_similarity(x,past) for past in self.input_history[-40:])
    def frequency_score(self,x):
        if not self.input_history: return 0.0
        return sum(self.cosine_similarity(x,past) for past in self.input_history[-40:]) / min(40,len(self.input_history))
    def rare_spike_score(self,x): return float(np.max(np.abs(x)))
    def attention_score(self,x):
        if not self.input_history: return 0.0
        return float(self.cosine_similarity(x,self.input_history[-1]))
    def modulated_priority_scores(self,x):
        combined=np.concatenate([x,self.rA]); mod_weights=self.priority_weights*(1.0-self.fatigue_levels)*self.gates
        base=np.dot(mod_weights,combined); nov=self.novelty_score(x); freq=self.frequency_score(x); rare=self.rare_spike_score(x); att=self.attention_score(x)
        raw=np.array([base[0]*nov, base[1]*freq, base[2]*rare, base[3]*att]); return raw*(0.8+0.4*self.tonic['norepinephrine'])
    def prune_expired_items(self):
        for q in self.queues:
            while len(q)>0:
                _,_,t,_=q.heap[0][-1]
                if self.current_time - t > self.max_queue_age: q.pop()
                else: break

    # ----- action head -----
    def get_action_logits(self):
        ctx=self._env_ctx if isinstance(self._env_ctx,dict) else {}
        base=(self.action_weights@self.rM)
        base = self.action_vigor * base
        # D2 (No-Go) opponent term scaled by 5-HT (risk aversion)
        nogo_gain = 0.8 + 0.4*float(self.tonic.get('serotonin',0.5))
        logits=base - nogo_gain*(self.avoid_weights@self.rM)

        gate_bias=0.5*(self.bg_gate - 0.5)
        logits = logits + gate_bias

        # model-based planning bias
        try:
            if int(getattr(self.world_model, 'action_dim', self.n_actions)) != int(self.n_actions):
                self.world_model.expand_action_dim(self.n_actions)
            cue=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._memory_cue(self._last_input_vec)
            plan=self.world_model.plan(cue, goal_vec=self._planner_goal, policy_prior=logits)
            self._planner_last=plan
            pb=np.asarray(plan.get('action_bias',np.zeros(self.n_actions,float)),float).ravel()
            if pb.size != self.n_actions:
                pb=self._fit_dim_vec(pb, self.n_actions)
            pconf=float(np.clip(plan.get('confidence',0.0),0.0,1.0))
            pgain=float(np.clip(0.04 + 0.18*pconf + 0.06*self.tonic.get('dopamine',0.5), 0.03, 0.32))
            logits += pgain * pb
        except Exception:
            self._planner_last={'action_bias':np.zeros(self.n_actions,float),'scores':np.zeros(self.n_actions,float),'confidence':0.0}

        # cortex action bias (medium+ confidence)
        if self._cortex_action_bias is not None and self._cortex_bias_conf >= 0.4:
            conf=float(self._cortex_bias_conf)
            age=int(self.current_time - self._cortex_bias_t)
            if age <= self.max_queue_age:
                bias=np.asarray(self._cortex_action_bias,float).ravel()
                if bias.size!=self.n_actions:
                    tmp=np.zeros(self.n_actions,float); n=min(self.n_actions,bias.size); tmp[:n]=bias[:n]; bias=tmp
                gain=0.05+0.10*conf
                logits = logits + gain*bias

        # GW coupling
        if self._gw_to_act_enabled and self._last_gw is not None and self._last_gw.size==self.gw_dim:
            da=float(self.tonic.get('dopamine',0.5)); self._gw_to_act_gain = 0.25*(0.6+0.8*da)
            logits += self._gw_to_act_gain*(self.W_GW_to_act@self._last_gw)

        # relational memory priors
        try:
            rb=np.asarray(self._rel_last.get('action_bias',np.zeros(self.n_actions,float)),float).ravel()
            if rb.size != self.n_actions:
                rb=self._fit_dim_vec(rb, self.n_actions)
            rconf=float(np.clip(self._rel_last.get('confidence',0.0),0.0,1.0))
            logits += (0.05 + 0.14*rconf) * rb
        except Exception:
            pass

        # social imitation priors
        try:
            sx=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._fit_dim_vec(self._last_input_vec, self.input_size)
            sb=np.tanh(self.W_social @ sx)
            sconf=float(np.clip(len(self.social_demo) / 64.0, 0.0, 1.0))
            logits += (0.03 + 0.12*sconf) * sb
            self._social_last={'confidence':sconf,'buffer_len':int(len(self.social_demo))}
        except Exception:
            pass
        # language-guided few-shot priors
        try:
            lbias,lconf=self._language_action_bias(ctx)
            logits += lbias
        except Exception:
            lconf=0.0

        # affordance / options / inverse models / symbolic priors
        try:
            aff_ctx=self._affordance_context(ctx)
            self._last_aff_ctx=aff_ctx.copy()
            learned=_sigmoid(self.W_aff @ aff_ctx + self.b_aff)
            heur=self._heuristic_affordance(ctx)
            aff=np.clip(0.35*learned + 0.65*heur, 0.01, 0.99)
            self._last_aff=aff.copy()
            conf=float(np.mean(np.abs(aff - 0.5) * 2.0))
            self._uncertainty_ema=0.97*self._uncertainty_ema + 0.03*(1.0-conf)
            aff_log=np.log(aff/(1.0-aff))
            aff_gain=float(np.clip(0.10 + 0.25*(1.0-self._uncertainty_ema), 0.06, 0.30))
            logits += aff_gain*aff_log

            opt_ctx=self._option_context_vec(ctx)
            opt_idx,_=self._select_option(ctx, opt_ctx=opt_ctx)
            opt_bias=self._option_action_bias(opt_idx, ctx)
            opt_conf=float(np.clip(self._option_last_probs[opt_idx],0.0,1.0)) if (0 <= opt_idx < self.n_options) else 0.0
            logits += (0.05 + 0.20*opt_conf) * opt_bias

            inv_ctx=self._inverse_context(ctx); self._last_inv_ctx=inv_ctx.copy()
            inv_bias=np.zeros(self.n_actions,float)
            m=min(self.W_inv_move.shape[0], self.n_actions)
            if m > 0:
                inv_bias[:m]=np.tanh(self.W_inv_move[:m] @ inv_ctx)
            if self.n_actions > 4:
                inv_bias[4]=float(np.tanh(np.dot(self.W_inv_tool[0], inv_ctx)))
            if self.n_actions > 5:
                inv_bias[5]=float(np.tanh(np.dot(self.W_inv_tool[1], inv_ctx)))
            inv_gain=float(np.clip(0.04 + 0.12*(1.0-self._uncertainty_ema), 0.03, 0.18))
            logits += inv_gain*inv_bias

            sym=np.tanh(self.W_symbol_act @ self._symbol_state)
            sym_gain=float(np.clip(0.03 + 0.11*np.clip(np.linalg.norm(self._symbol_state),0.0,1.0), 0.02, 0.14))
            logits += sym_gain*sym

            # causal counterfactual utility
            causal_bias=self._counterfactual_bias(ctx)
            logits += (0.05 + 0.16*self.capability_scales.get('causal',0.5)) * causal_bias
            # belief-based utility arbitration (online reward-shape inference)
            ubias,uconf=self._utility_action_bias(ctx)
            ugain=float(np.clip(0.04 + 0.20*uconf, 0.03, 0.26))*float(self.capability_scales.get('belief_utility',0.55))
            logits += ugain*ubias

            # compositional plan scripts
            pbias,pconf=self._plan_bias(ctx)
            logits += pbias

            # episodic event retrieval (task-relevant autobiographical memory)
            ebias,econf=self._episodic_bias(ctx)
            egain=float(np.clip(0.03 + 0.14*econf, 0.02, 0.20))*float(self.capability_scales.get('episodic',0.55))
            logits += egain*ebias

            # social cognition / inferred intent
            sbias,sgain=self._social_cognition_bias(ctx)
            logits += sbias

            # active perception / uncertainty-driven sensing
            abias,again=self._active_perception_bias(ctx)
            logits += abias

            # metacognitive self-model arbitration
            mbias,mgain=self._self_model_bias(ctx)
            logits += mbias

            # expert mixture head (scale/diversity proxy)
            xbias,xconf=self._expert_bias(ctx)
            logits += xbias

            # autonomous goal policy (open-ended objective layer)
            gbias,gconf=self._autonomous_goal_bias(ctx)
            logits += gbias

            # concept abstraction priors
            cbias,cconf=self._concept_bias(ctx)
            logits += cbias

            # OOD guardrails
            obias,oconf=self._ood_bias(ctx)
            logits += obias
            # explicit efficacy gate for tool/planner actions (improves return, not just usage)
            tbias,tconf=self._tool_planner_efficiency_bias(ctx)
            logits += tbias

            tid=int(ctx.get('task_id',getattr(self,'_current_task_id',0)))
            near=float(ctx.get('near_door',0.0))
            has_key=float(ctx.get('has_key',0.0))
            door_open=float(ctx.get('door_open',1.0))
            dist=float(ctx.get('dist',0.0))
            model_conf=float(np.clip(self._planner_last.get('confidence',0.0),0.0,1.0))
            if self.n_actions > 5:
                logits[5] += 0.30*(model_conf + 0.5*opt_conf + 0.25*pconf + 0.15*econf + 0.10*xconf + 0.12*oconf + 0.12*uconf + 0.10*tconf) * (1.0 if dist > 0.22 else 0.20)
            if self.n_actions > 4:
                if tid == 1 and has_key > 0.5 and door_open < 0.5:
                    logits[4] += 0.50*(0.3 + 0.7*near)
                elif tid != 1:
                    logits[4] -= 0.35
            if 0 <= self.NOOP_IDX < self.n_actions:
                logits[self.NOOP_IDX] -= 0.10*float(ctx.get('open_neighbors',1.0))
        except Exception:
            pass

        # bias No-Op when 5-HT/NE high (uncertainty/avoidance)
        ne=float(self.tonic.get('norepinephrine',0.5)); ser=float(self.tonic.get('serotonin',0.5))
        logits[self.NOOP_IDX] += 0.4*(ser + 0.5*ne)
        logits += self._behavioral_action_drive()
        # long-term memory action priors
        try:
            mb=np.asarray(self._ltm_last.get('action_bias',np.zeros(self.n_actions,float)),float).ravel()
            if mb.size != self.n_actions:
                mb=self._fit_dim_vec(mb, self.n_actions)
            mconf=float(np.clip(self._ltm_last.get('confidence',0.0),0.0,1.0))
            mgain=0.06 + 0.14*mconf
            logits += mgain*mb
        except Exception:
            pass

        # exploratory dithering
        if self.action_explore_noise > 0.0:
            logits += self.action_explore_noise * self.rng.normal(size=self.n_actions)
        pre_safe=logits.copy()
        logits,safe=self._apply_safety_guard(logits, ctx=ctx)
        _nan_guard(logits,-8,8)
        self.last_pred_action=int(np.argmax(logits)); self.cereb_last_state=self.rA.copy(); self.cereb_last_action=self.last_pred_action
        top_idx=np.argsort(-np.asarray(logits,float))[:min(3,self.n_actions)]
        self._last_action_explanation={
            't':int(self.current_time),
            'task_id':int(ctx.get('task_id',getattr(self,'_current_task_id',0))) if isinstance(ctx,dict) else int(getattr(self,'_current_task_id',0)),
            'task_name':str(ctx.get('task_name','')) if isinstance(ctx,dict) else '',
            'instruction':str(getattr(self,'_instruction_text',''))[:160],
            'action':int(self.last_pred_action),
            'top_actions':[int(i) for i in top_idx],
            'top_logits':[float(logits[i]) for i in top_idx],
            'risk':float(safe.get('risk',0.0)) if isinstance(safe,dict) else 0.0,
            'safety_intervened':bool(safe.get('intervened',False)) if isinstance(safe,dict) else False,
            'safety_components':dict(safe.get('components',{})) if isinstance(safe,dict) else {},
            'language_conf':float(lconf),
            'tool_effective_ema':float(self.action_effective_ema[4]) if self.n_actions > 4 else 0.0,
            'plan_effective_ema':float(self.action_effective_ema[5]) if self.n_actions > 5 else 0.0,
            'delta_from_safety':float(np.max(np.abs(logits - pre_safe))),
        }
        try: self.qualia.note_action(logits,self.last_pred_action)
        except Exception: pass
        return logits

    # ---------- step ----------
    def step(self):
        self._development_tick()
        self.modulate_system_state(); self._tick_oscillations(); self.prune_expired_items()
        self._compute_allostatic_error()
        self._apply_cortex_confidence_effects()
        self.cortex_queue.prune(self.current_time)
        self._step_action=int(np.clip(self.last_pred_action, 0, max(0, self.n_actions - 1)))
        best_item=None; best_q=-1; best_pr=-np.inf
        for i,q in enumerate(self.queues):
            if len(q)>0:
                pr=q.top_priority()
                if pr>best_pr: best_pr=pr; best_item=q.pop(); best_q=i
        if best_item is not None:
            executed_action=int(np.clip(self.last_pred_action, 0, max(0, self.n_actions - 1)))
            self._step_action=executed_action
            x,_,_,_=best_item
            if self.embodiment_enabled:
                x=np.clip(x + 0.10*self._simulate_embodied_feedback(executed_action), -2.0, 2.0)
            self._predict_and_learn(x)
            self._gamma_inference(x)
            # WM write
            if (self.avg_error>0.8) or (self.phasic['dopamine']>0.25) or (self.tonic['acetylcholine']>0.6):
                write_vec=np.tanh(self.W_wm_in@self.rA); self.wm=self.wm_decay*self.wm + (1.0-self.wm_decay)*write_vec
            else: self.wm*=self.wm_decay
            _nan_guard(self.wm,-3,3)
            # elig & TD
            self._update_lowrank_elig()
            internal_r=self._calculate_internal_reward()
            V_now=float(np.dot(self.w_V,self.rA)); td=internal_r + self.discount*V_now - self.last_V; self.last_V=V_now; self.last_td=td
            cue=self._last_mem_cue if self._last_mem_cue.size==self.input_size else self._memory_cue(x)
            try:
                if self._wm_prev_cue is not None:
                    self.world_model.update_transition(self._wm_prev_cue, self._wm_prev_action, cue, reward=internal_r, td=td)
                self._wm_prev_cue=cue.copy()
                self._wm_prev_action=int(executed_action)
            except Exception:
                pass
            try:
                self.relmem.store(cue, action=executed_action, reward=internal_r, td=td,
                                  task_id=getattr(self,'_current_task_id',0), t=self.current_time)
            except Exception:
                pass
            try:
                should_store=((self.current_time-self._ltm_last_store_t) >= self.ltm_store_stride) and (
                    abs(float(td)) >= self.ltm_td_store_thresh
                    or float(self._ltm_last.get('novelty',1.0)) >= self.ltm_novelty_store_thresh
                    or abs(float(internal_r)) >= 0.35
                )
                if should_store:
                    midx=self.ltm.store(cue, action=executed_action, reward=internal_r, td=td,
                                        task_id=getattr(self,'_current_task_id',0), t=self.current_time)
                    if int(midx) >= 0:
                        self.ltm.push_trace(midx)
                        self._ltm_last_store_t=int(self.current_time)
            except Exception:
                pass
            self._append_actor_trace(executed_action, self.rM, source='internal')
            self.apply_reward(internal_r, td_override=td)
            self._dopamine_consolidate(td)
            self._update_actor(td, use_trace=True, source='internal')
            self._social_imitation_update()
            if (self.current_time % 9) == 0:
                self._continual_rehearsal_step(n_samples=2)

            # fatigue/homeo
            for q_i in range(4):
                self.queue_activity[q_i].append(1 if q_i==best_q else 0)
                if len(self.queue_activity[q_i])>20: self.queue_activity[q_i].pop(0)
            if best_q>=0:
                gated=np.concatenate([x,self.rA])*self.gates[best_q]
                self.fatigue_levels[best_q]=np.clip(self.fatigue_levels[best_q] + self.fatigue_rate*np.abs(gated), 0,1)
            # episodic buffer
            ctx=self.poolA[:min(64,self.A_E)].copy()
            self.cur_seq.append((ctx,int(executed_action),float(internal_r)))
            if abs(internal_r)>0.7 and len(self.cur_seq)>1:
                self.sequences.append(self.cur_seq); 
                if len(self.sequences)>64: self.sequences.pop(0)
                self.cur_seq=[]
            self.autobiographical_log.append({
                't':int(self.current_time),
                'action':int(executed_action),
                'reward':float(internal_r),
                'avg_error':float(self.avg_error),
                'gw_channel':str(self._gw_channel) if self._gw_channel is not None else '',
                'sleep_stage':str(self.sleep_stage),
                'dev_stage':str(self.development_stage),
            })
        else:
            self.wm*=self.wm_decay
            self._process_cortex_only()

        # replay / sleep
        self._maybe_replay_or_sleep()

        # homeostasis (slow)
        self.rate_avg_A=0.995*self.rate_avg_A + 0.005*self.rA
        self.rate_avg_M=0.995*self.rate_avg_M + 0.005*self.rM
        self.bA += 0.002*(self.target_rate_A - self.rate_avg_A); self.bM += 0.002*(self.target_rate_M - self.rate_avg_M)
        _nan_guard(self.bA,-0.5,0.5); _nan_guard(self.bM,-0.5,0.5)

        # decay fatigue & queue homeo
        self.fatigue_levels -= self.mod_recovery_rate; self.fatigue_levels=np.clip(self.fatigue_levels,0,1)
        if best_q>=0: self.win_counts[best_q]+=1
        tot=np.sum(self.win_counts)
        if tot>0:
            ratios=self.win_counts/tot; suppress=np.clip(ratios - self.max_win_ratio, 0, 1)
            self.priority_weights -= self.base_lr*suppress[:,None]; self.priority_weights=np.clip(self.priority_weights,-5,5)
        self.win_counts *= (1.0 - self.homeo_decay)

        # periodic safety
        for lr in (self.LR_SAE,self.LR_AAEE,self.LR_AMEE,self.LR_AAEI,self.LR_AIAE,self.LR_MMEE,self.LR_MMEI,self.LR_MIME):
            lr.spectral_control()

        # energy & sleep pressure (bounded)
        self.energy = 0.5*(np.mean(self.rA)+np.mean(self.rM)) + 0.002*(np.linalg.norm(self.LR_AAEE.U)+np.linalg.norm(self.LR_AAEE.V))
        self.energy=float(np.clip(self.energy,0.0,2.0))
        self.energy_avg = 0.99*self.energy_avg + 0.01*self.energy
        self.sleep_pressure=float(np.clip(self.sleep_pressure + 0.01*(self.energy_avg - 0.4), 0.0, 1.0))

        # structural plasticity
        self._structural_plasticity_tick()
        # recursive capability shaping (autonomous improvement loop)
        self._recursive_self_improvement_tick()

        # cortex scheduling (advisory only)
        self._maybe_call_cortex()

        # legacy mirror
        self.hidden_state=self.rA.copy()
        self.current_time += 1
        return self.rA.copy()

    # ---------- reward / dopamine / serotonin ----------
    def apply_reward(self, r, td_override=None):
        r=float(np.clip(r,-1.0,1.0)); self.recent_rewards.append(r); self.last_reward=r
        if td_override is None:
            self.rpe_baseline=0.99*self.rpe_baseline+0.01*r
            rpe=r - self.rpe_baseline
            if getattr(self,'_pending_external_td',None) is not None:
                rpe=0.65*rpe + 0.35*float(np.clip(self._pending_external_td,-1.5,1.5))
                self._pending_external_td=None
            self._update_actor(rpe, use_trace=True, source='external')
        else:
            rpe=float(td_override)
        # phasic DA with cerebellar error boost (motor timing PE → SNc coupling)
        snc_boost = 0.15*self._last_cereb_err_norm
        self.phasic['dopamine']=0.85*self.phasic['dopamine'] + 0.15*np.clip(rpe + snc_boost,-1.0,1.0)
        self.phasic['dopamine']=float(np.clip(self.phasic['dopamine'], -self.da_phasic_clip, self.da_phasic_clip))

        # integrate RPE into tonic DA with leak
        t = float(self.tonic['dopamine'])
        t = self.da_leak*t + (1.0-self.da_leak)*self.da_baseline + self.da_from_rpe_gain*rpe
        self.tonic['dopamine']=float(np.clip(t, self.da_lo, self.da_hi))

        # phasic 5-HT for negative outcomes (opponent)
        self.phasic['serotonin']=0.85*self.phasic['serotonin'] + 0.15*np.clip(-rpe, -1.0, 1.0)
        self.phasic['serotonin']=float(np.clip(self.phasic['serotonin'], -0.6, 0.6))

        # track running RPE sign (for tonic 5-HT target)
        self._rpe_ema = 0.98*self._rpe_ema + 0.02*rpe
        try:
            self.ltm.assign_credit(rpe)
        except Exception:
            pass

        if r>0: self.tonic['glutamate']=float(_clip01(self.tonic['glutamate']+0.015))
        elif r<0: self.tonic['gaba']=float(_clip01(self.tonic['gaba']+0.015))
        else: self.tonic['acetylcholine']=float(_clip01(self.tonic['acetylcholine']+0.008))
        self.modulate_system_state()

    # ---------- replay / sleep ----------
    def _replay_sequences_TDlambda(self, n_sequences=1, max_len=6):
        if not self.sequences: return
        for _ in range(n_sequences):
            seq=random.choice(self.sequences)
            if not seq: continue
            L=min(len(seq),max_len); G=0.0; lam=self.seq_lambda
            for t in reversed(range(L)):
                ctx,act,rew=seq[t]
                oh=np.zeros(self.n_actions); oh[act]=1.0
                fake_x=(self.predictive_weights_mean@self.rA) + self.W_eff@oh + 0.01*self.rng.normal(size=self.input_size)
                fake_x=np.clip(fake_x,-1.0,1.0)
                self._predict_and_learn(fake_x); self._gamma_inference(fake_x); self._update_lowrank_elig()
                V_now=float(np.dot(self.w_V,self.rA)); td=rew + self.discount*V_now - self.last_V; self.last_V=V_now
                G=td + lam*G; self._dopamine_consolidate(0.15*G); self._update_actor(0.15*G)

    def _replay_rich_episodic(self, n_events=4):
        if not self.episodic_success:
            return
        src=list(self.episodic_success)
        n=int(max(1,min(len(src),n_events)))
        idxs=self.rng.integers(0,len(src),size=n)
        for ii in np.asarray(idxs).ravel():
            ev=src[int(ii)]
            a=int(np.clip(ev.get('action',0),0,max(0,self.n_actions-1)))
            r=float(np.clip(ev.get('reward',0.0),-1.5,1.5))
            td=float(np.clip(0.45*np.tanh(r) + (0.25 if ev.get('success',False) else 0.0), -1.0, 1.0))
            self._append_actor_trace(a, self.rM, source='internal')
            self._update_actor(td, use_trace=True, source='internal')
            self._dopamine_consolidate(0.12*td)

    def _sleep_stage_tick(self):
        circ=self._circadian_val()
        # wake pressure gate
        if self.sleep_pressure < 0.45:
            self.sleep_stage='awake'; self.sleep_stage_step=0
            return self.sleep_stage
        # enter sleep mainly during circadian low phase or strong pressure
        if self.sleep_stage == 'awake':
            if circ < 0.45 or self.sleep_pressure > 0.80:
                self.sleep_stage='n1'; self.sleep_stage_step=0
            return self.sleep_stage
        self.sleep_stage_step += 1
        dur={'n1':8,'n2':18,'n3':24,'rem':14}
        if self.sleep_stage_step >= dur.get(self.sleep_stage,10):
            if self.sleep_stage == 'n1': self.sleep_stage='n2'
            elif self.sleep_stage == 'n2': self.sleep_stage='n3'
            elif self.sleep_stage == 'n3': self.sleep_stage='rem'
            else: self.sleep_stage='n2'
            self.sleep_stage_step=0
        return self.sleep_stage

    def _maybe_replay_or_sleep(self):
        stage=self._sleep_stage_tick()
        if stage == 'awake':
            if self.sequences and (self.tonic['acetylcholine']<0.5) and (sin(self.theta)<-0.7) and (self.rng.random()<0.3):
                self._replay_sequences_TDlambda(n_sequences=1,max_len=6)
            return

        old_ach=float(self.tonic['acetylcholine'])
        if stage == 'n1':
            self.tonic['acetylcholine']=0.42
            if self.rng.random()<0.15:
                self._replay_sequences_TDlambda(n_sequences=1,max_len=5)
            self.sleep_pressure*=0.97
        elif stage == 'n2':
            self.tonic['acetylcholine']=0.30
            n_seq=2 if self.tonic['serotonin']<0.55 else 3
            self._replay_sequences_TDlambda(n_sequences=n_seq,max_len=8)
            self._replay_rich_episodic(n_events=3)
            # spindle-like short consolidation boost
            self._dopamine_consolidate(0.02*(0.5-self._rpe_ema))
            self.sleep_pressure*=0.90
        elif stage == 'n3':
            self.tonic['acetylcholine']=0.22
            self._replay_sequences_TDlambda(n_sequences=3,max_len=10)
            self._replay_rich_episodic(n_events=5)
            # slow-wave downscaling and glial cleanup
            for lr in (self.LR_SAE,self.LR_AAEE,self.LR_AMEE):
                lr.synaptic_scale()
            self.glia['microglia']=float(np.clip(0.98*self.glia['microglia'] + 0.02*self.immune['inflammation'], 0.0, 1.4))
            self.sleep_pressure*=0.82
        else:  # rem
            self.tonic['acetylcholine']=0.50
            self._replay_sequences_TDlambda(n_sequences=2,max_len=7)
            self._replay_rich_episodic(n_events=2)
            # dream-like policy variability
            self.action_weights += 0.002*self.rng.normal(size=self.action_weights.shape)
            _nan_guard(self.action_weights,-1.0,1.0)
            self.sleep_pressure*=0.88
        self.tonic['acetylcholine']=old_ach
        self.modulate_system_state()

    # ---------- structural plasticity ----------
    def _init_sp_meta_if_needed(self):
        for lr in (self.LR_SAE,self.LR_AAEE,self.LR_AMEE):
            if lr not in self._sp_meta:
                r=lr.U.shape[1]; self._sp_meta[lr]={'ema':np.zeros(r,float),'age':np.zeros(r,dtype=int)}
            if lr not in self._sp_usage: self._sp_usage[lr]=np.zeros(lr.U.shape[1],float)
    def _update_usage_counters(self):
        for lr,trace in ((self.LR_SAE,self.trace_S),(self.LR_AAEE,self.trace_A),(self.LR_AMEE,self.trace_A)):
            z=np.abs(lr.V.T@trace)
            if lr not in self._sp_usage or self._sp_usage[lr].shape[0]!=z.shape[0]: self._sp_usage[lr]=np.zeros_like(z)
            self._sp_usage[lr]=0.98*self._sp_usage[lr] + 0.02*z
    def _structural_plasticity_tick(self):
        if getattr(self,'current_time',0)%self._sp_period!=0: return
        self._init_sp_meta_if_needed()
        gw=self._last_gw; gw_energy=float(np.linalg.norm(gw))
        for lr in (self.LR_SAE,self.LR_AAEE,self.LR_AMEE):
            meta=self._sp_meta[lr]; usage=self._sp_usage.get(lr,None); U,V=lr.U,lr.V
            energies=np.linalg.norm(U,axis=0)*np.linalg.norm(V,axis=0)
            meta['ema']=0.98*meta['ema']+0.02*energies; meta['age']+=1
            thr=float(np.percentile(meta['ema'], self._sp_percentile))
            low=np.where((meta['ema']<=thr) & (meta['age']>=self._sp_min_age))[0]
            if low.size==0: continue
            infl=float(self.immune.get('inflammation',0.0))
            dev_scale=1.25 if self.development_stage=='critical' else (1.0 if self.development_stage=='adolescent' else 0.75)
            n_resets=max(1,int(round(self._sp_max_resets*dev_scale*(1.0-0.5*infl))))
            self.rng.shuffle(low); low=low[:n_resets]
            for i in low:
                sigma=0.05; u_new=np.abs(self.rng.normal(0,sigma,size=U.shape[0])); v_new=np.abs(self.rng.normal(0,sigma,size=V.shape[0]))
                try:
                    if gw.size==U.shape[0] and gw_energy>1e-6: u_new=0.7*_unit(gw)+0.3*_unit(u_new); u_new*=sigma
                    if gw.size==V.shape[0] and gw_energy>1e-6: v_new=0.7*_unit(gw)+0.3*_unit(v_new); v_new*=sigma
                except Exception: pass
                U[:,i]=np.abs(u_new); V[:,i]=np.abs(v_new)
                if hasattr(lr,'F') and hasattr(lr,'D'): lr.F[i]=1.0; lr.D[i]=1.0
                meta['ema'][i]=float(np.linalg.norm(U[:,i])*np.linalg.norm(V[:,i])); meta['age'][i]=0
            try: lr.constrain(); lr.synaptic_scale(); lr.spectral_control()
            except Exception: pass

    # ---------- knobs ----------
    def set_gw_to_action(self, enabled:bool): self._gw_to_act_enabled=bool(enabled)
    def set_binding_enabled(self, enabled:bool): self._binding_enabled=bool(enabled)
    def set_cortex_enabled(self, enabled:bool): self.cortex_enabled=bool(enabled)
    def set_hysteresis(self,kappa:float): 
        try: self.workspace.set_hysteresis_kappa(float(kappa))
        except Exception: pass
    def set_plasticity(self, percentile:float=30,min_age:int=5,max_resets:int=3):
        self._sp_percentile=int(np.clip(percentile,0,100)); self._sp_min_age=int(max(1,min_age)); self._sp_max_resets=int(max(1,max_resets))
    def expand_action_set(self, new_n_actions:int):
        new_n=int(np.clip(new_n_actions, 4, self.max_n_actions))
        if new_n <= self.n_actions:
            return int(self.n_actions)
        old_n=self.n_actions
        def _grow_rows(W, std=0.05):
            out=np.zeros((new_n,W.shape[1]),float); out[:W.shape[0]]=W
            if new_n>W.shape[0]: out[W.shape[0]:]=self.rng.normal(0,std,size=(new_n-W.shape[0],W.shape[1]))
            return out
        def _grow_cols(W, std=0.05):
            out=np.zeros((W.shape[0],new_n),float); out[:,:W.shape[1]]=W
            if new_n>W.shape[1]: out[:,W.shape[1]:]=self.rng.normal(0,std,size=(W.shape[0],new_n-W.shape[1]))
            return out
        self.action_weights=_grow_rows(self.action_weights, std=0.08)
        self.avoid_weights=_grow_rows(self.avoid_weights, std=0.05)
        self.W_MD1=_grow_rows(self.W_MD1, std=0.08)
        self.W_MD2=_grow_rows(self.W_MD2, std=0.08)
        self.W_MSTN=_grow_rows(self.W_MSTN, std=0.08)
        self.W_GW_to_act=_grow_rows(self.W_GW_to_act, std=0.05)
        self.W_social=_grow_rows(self.W_social, std=0.03)
        self.W_lang_act=_grow_rows(self.W_lang_act, std=0.02)
        self.W_aff=_grow_rows(self.W_aff, std=0.05)
        self.W_causal=_grow_rows(self.W_causal, std=0.04)
        self.W_epi_value=_grow_rows(self.W_epi_value, std=0.03)
        self.W_tom_act=_grow_rows(self.W_tom_act, std=0.03)
        self.W_active=_grow_rows(self.W_active, std=0.03)
        self.W_goal_act=_grow_rows(self.W_goal_act, std=0.03)
        self.fisher_action=_grow_rows(self.fisher_action, std=0.0)
        self.fisher_avoid=_grow_rows(self.fisher_avoid, std=0.0)
        self.anchor_action=_grow_rows(self.anchor_action, std=0.0)
        self.anchor_avoid=_grow_rows(self.anchor_avoid, std=0.0)
        au=np.zeros(new_n,float); au[:old_n]=self.action_usage_ema[:old_n]
        ae=np.zeros(new_n,float); ae[:old_n]=self.action_effective_ema[:old_n]
        ar=np.zeros(new_n,float); ar[:old_n]=self.action_return_ema[:old_n]
        self.action_usage_ema=au; self.action_effective_ema=ae; self.action_return_ema=ar
        ca=np.zeros((new_n,6),float); ca[:old_n]=self.causal_edge_counts[:old_n]
        cv=np.zeros((new_n,6),float); cv[:old_n]=self.causal_edge_values[:old_n]
        self.causal_edge_counts=ca; self.causal_edge_values=cv
        b=np.zeros(new_n,float); b[:old_n]=self.b_aff[:old_n]
        if new_n > old_n:
            b[old_n:new_n]=self.rng.normal(0,0.05,size=(new_n-old_n,))
            if old_n <= 4 < new_n:
                b[4] = -0.8
            if old_n <= 5 < new_n:
                b[5] = -0.4
        self.b_aff=b
        bc=np.zeros(new_n,float); bc[:old_n]=self.b_causal[:old_n]
        if new_n > old_n:
            bc[old_n:new_n]=self.rng.normal(0,0.03,size=(new_n-old_n,))
        self.b_causal=bc
        self.W_symbol_act=_grow_rows(self.W_symbol_act, std=0.04)
        self.concept_action_values=_grow_cols(self.concept_action_values, std=0.02)
        self.W_eff=_grow_cols(self.W_eff, std=0.02)
        Wo=np.zeros((self.n_options,new_n),float); Wo[:,:old_n]=self.W_opt_to_act[:,:old_n]
        if new_n>old_n:
            Wo[:,old_n:new_n]=self.rng.normal(0,0.04,size=(self.n_options,new_n-old_n))
        self.W_opt_to_act=Wo
        We=np.zeros((self.n_experts,new_n,self.M_E),float)
        We[:,:old_n,:]=self.W_expert_act[:,:old_n,:]
        if new_n>old_n:
            We[:,old_n:new_n,:]=self.rng.normal(0,0.03,size=(self.n_experts,new_n-old_n,self.M_E))
        self.W_expert_act=We
        Wc=np.zeros((self.W_cereb.shape[0], self.A_E + new_n),float)
        Wc[:,:self.A_E]=self.W_cereb[:,:self.A_E]
        Wc[:,self.A_E:self.A_E+old_n]=self.W_cereb[:,self.A_E:self.A_E+old_n]
        if new_n>old_n:
            Wc[:,self.A_E+old_n:]=self.rng.normal(0,0.02,size=(self.W_cereb.shape[0],new_n-old_n))
        self.W_cereb=Wc
        g=np.ones(new_n,float)*0.5; g[:old_n]=self.bg_gate; self.bg_gate=g
        if self._cortex_action_bias is not None:
            old=np.asarray(self._cortex_action_bias,float).ravel()
            b=np.zeros(new_n,float); b[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._cortex_action_bias=b
        try:
            old=np.asarray(self._ltm_last.get('action_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._ltm_last['action_bias']=nb
        except Exception:
            pass
        try:
            old=np.asarray(self._rel_last.get('action_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._rel_last['action_bias']=nb
        except Exception:
            pass
        try:
            old=np.asarray(self._planner_last.get('action_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._planner_last['action_bias']=nb
            old_s=np.asarray(self._planner_last.get('scores',np.zeros(old_n,float)),float).ravel()
            ns=np.zeros(new_n,float); ns[:min(old_s.size,new_n)]=old_s[:min(old_s.size,new_n)]
            self._planner_last['scores']=ns
        except Exception:
            pass
        try:
            old=np.asarray(getattr(self,'_last_aff',np.ones(old_n,float)*0.5),float).ravel()
            na=np.ones(new_n,float)*0.5
            na[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_aff=na
        except Exception:
            self._last_aff=np.ones(new_n,float)*0.5
        try:
            old=np.asarray(getattr(self,'_last_epi_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_epi_bias=nb
        except Exception:
            self._last_epi_bias=np.zeros(new_n,float)
        try:
            old=np.asarray(getattr(self,'_last_active_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_active_bias=nb
        except Exception:
            self._last_active_bias=np.zeros(new_n,float)
        try:
            old=np.asarray(getattr(self,'_last_expert_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_expert_bias=nb
        except Exception:
            self._last_expert_bias=np.zeros(new_n,float)
        try:
            old=np.asarray(getattr(self,'_last_goal_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_goal_bias=nb
        except Exception:
            self._last_goal_bias=np.zeros(new_n,float)
        try:
            old=np.asarray(getattr(self,'_last_concept_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_concept_bias=nb
        except Exception:
            self._last_concept_bias=np.zeros(new_n,float)
        try:
            old=np.asarray(getattr(self,'_last_utility_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_utility_bias=nb
        except Exception:
            self._last_utility_bias=np.zeros(new_n,float)
        try:
            old=np.asarray(getattr(self,'_last_tool_plan_bias',np.zeros(old_n,float)),float).ravel()
            nb=np.zeros(new_n,float); nb[:min(old.size,new_n)]=old[:min(old.size,new_n)]
            self._last_tool_plan_bias=nb
        except Exception:
            self._last_tool_plan_bias=np.zeros(new_n,float)
        self.n_actions=new_n; self.NOOP_IDX=self.n_actions-1
        self._action_vectors[self.NOOP_IDX]=0.0
        self.last_pred_action=int(np.clip(self.last_pred_action,0,self.n_actions-1))
        self._wm_prev_action=int(np.clip(self._wm_prev_action,0,self.n_actions-1))
        try: self.ltm.expand_action_dim(new_n)
        except Exception: pass
        try: self.relmem.expand_action_dim(new_n)
        except Exception: pass
        try: self.world_model.expand_action_dim(new_n)
        except Exception: pass
        return int(self.n_actions)
    def save_state(self, path:str):
        def _pack_pop(pop):
            return {
                'v':pop.v.copy(),'ref':pop.ref.copy(),'a':pop.a.copy(),
                's':pop.s.copy(),'rate':pop.rate.copy(),
            }
        def _pack_lr(lr):
            return {'U':lr.U.copy(),'V':lr.V.copy(),'F':lr.F.copy(),'D':lr.D.copy()}
        arr_names=[
            'rS_E','rA','rAI','rM','rMI','rA_PV','rA_SOM','rA_VIP','rM_PV','rM_SOM','rM_VIP',
            'poolA','wm','bA','bM','rate_avg_A','rate_avg_M','target_vector',
            'predictive_weights_mean','predictive_weights_logvar','_m_mean','_v_mean','_m_logv','_v_logv',
            'W_in_S','W_eff','W_cereb','action_weights','avoid_weights','bg_gate',
            'W_MD1','W_MD2','W_MSTN','w_V','priority_weights','fatigue_levels','gates',
            'trace_S','trace_A','trace_M','eU_SAE','eV_SAE','eU_AAEE','eV_AAEE','eU_AMEE','eV_AMEE',
            'semantic_protos','semantic_counts','W_proto',
            '_last_gw','_last_slots','basal_A_comp','apical_A_comp','ca_A','basal_M_comp','apical_M_comp','ca_M',
            'ampa_A','nmda_A','ampa_M','nmda_M','body_pos','body_vel','interoception','_last_body_vec',
            'W_body_motor','W_social','W_lang_act','_planner_goal','_instruction_vec',
            '_last_input_vec','_last_mem_cue',
            'W_AE_to_PV','W_AE_to_SOM','W_AE_to_VIP','W_A_PV_to_E','W_A_SOM_to_E','W_A_VIP_to_SOM','W_A_VIP_to_E',
            'W_ME_to_PV','W_ME_to_SOM','W_ME_to_VIP','W_M_PV_to_E','W_M_SOM_to_E','W_M_VIP_to_SOM','W_M_VIP_to_E',
            'W_aff','b_aff','W_opt','b_opt','W_opt_to_act','W_inv_move','W_inv_tool',
            'W_symbol_act','W_symbol_goal','_symbol_state','_last_aff_ctx','_last_aff','_last_inv_ctx',
            '_option_last_probs','_pending_opt_ctx',
            'utility_weights','utility_var','_utility_task_err_ema','_utility_shift_ema','_last_utility_features','_last_utility_bias',
            'action_usage_ema','action_effective_ema','action_return_ema','_last_tool_plan_bias',
            'W_causal','b_causal','causal_edge_counts','causal_edge_values','_last_causal_ctx','_last_object_vec',
            'W_plan_gate','W_plan_to_opt','_last_plan_bias',
            'W_epi_value','_last_epi_bias',
            'teacher_intent','W_tom_act','W_active','_last_active_bias',
            'W_expert_gate','b_expert_gate','W_expert_act','expert_usage','_last_expert_probs','_last_expert_bias',
            'fisher_action','fisher_avoid','anchor_action','anchor_avoid','task_perf_ema','homeo_integrator',
            'autonomous_goal','W_goal_act','_last_goal_bias',
            'concept_embeddings','concept_counts','concept_action_values','_last_concept_bias',
            'task_centroids','task_cov_ema','task_embed_count',
        ]
        arrays={}
        for n in arr_names:
            v=getattr(self,n,None)
            if isinstance(v,np.ndarray): arrays[n]=v.copy()
        lowrank_names=('LR_SAE','LR_AAEE','LR_AAEI','LR_AIAE','LR_AMEE','LR_MMEE','LR_MMEI','LR_MIME','LR_ASE_fb','W_MT','W_TA','W_TS')
        pops={
            'pop_AE':_pack_pop(self.pop_AE),'pop_AI':_pack_pop(self.pop_AI),'pop_ME':_pack_pop(self.pop_ME),'pop_MI':_pack_pop(self.pop_MI),
            'pop_A_PV':_pack_pop(self.pop_A_PV),'pop_A_SOM':_pack_pop(self.pop_A_SOM),'pop_A_VIP':_pack_pop(self.pop_A_VIP),
            'pop_M_PV':_pack_pop(self.pop_M_PV),'pop_M_SOM':_pack_pop(self.pop_M_SOM),'pop_M_VIP':_pack_pop(self.pop_M_VIP),
        }
        state={
            'version':7,
            'meta':{
                'input_size':self.input_size,'A_E':self.A_E,'M_E':self.M_E,
                'n_actions':self.n_actions,'max_n_actions':self.max_n_actions,
            },
            'rng_state':self.rng.bit_generator.state,
            'arrays':arrays,
            'lowrank':{n:_pack_lr(getattr(self,n)) for n in lowrank_names},
            'pops':pops,
            'dicts':{
                'tonic':dict(self.tonic),'phasic':dict(self.phasic),'neuromodulators':dict(self.neuromodulators),
                'hormones':dict(self.hormones),'glia':dict(self.glia),'immune':dict(self.immune),'vascular':dict(self.vascular),
                'self_model':dict(getattr(self,'self_model',{})),
                'capability_scales':dict(getattr(self,'capability_scales',{})),
                'homeo_setpoints':dict(getattr(self,'homeo_setpoints',{})),
            },
            'scalars':{
                'current_time':int(self.current_time),'age_steps':int(self.age_steps),'sleep_pressure':float(self.sleep_pressure),
                'sleep_stage':str(self.sleep_stage),'sleep_stage_step':int(self.sleep_stage_step),
                'avg_error':float(self.avg_error),'_avg_error_ema':float(self._avg_error_ema),'_surprise_ema':float(self._surprise_ema),
                '_pred_surprise_ema':float(getattr(self,'_pred_surprise_ema',1.0)),
                '_pred_surprise_mad':float(getattr(self,'_pred_surprise_mad',0.5)),
                '_entropy_ema':float(self._entropy_ema),'_error_trend':float(self._error_trend),
                'last_pred_action':int(self.last_pred_action),'last_V':float(self.last_V),'last_td':float(self.last_td),
                'rpe_baseline':float(self.rpe_baseline),'last_reward':float(self.last_reward),'_rpe_ema':float(self._rpe_ema),
                '_adam_t':int(self._adam_t),'development_stage':str(self.development_stage),
                '_current_task_id':int(getattr(self,'_current_task_id',0)),
                'ltm_store_stride':int(getattr(self,'ltm_store_stride',5)),
                'ltm_td_store_thresh':float(getattr(self,'ltm_td_store_thresh',0.15)),
                'ltm_novelty_store_thresh':float(getattr(self,'ltm_novelty_store_thresh',0.30)),
                '_ltm_last_store_t':int(getattr(self,'_ltm_last_store_t',-10**9)),
                'social_lr':float(getattr(self,'social_lr',0.025)),
                'social_decay':float(getattr(self,'social_decay',0.999)),
                'language_lr':float(getattr(self,'language_lr',0.018)),
                '_wm_prev_action':int(getattr(self,'_wm_prev_action',0)),
                'aff_lr':float(getattr(self,'aff_lr',0.02)),
                'aff_decay':float(getattr(self,'aff_decay',0.9993)),
                '_uncertainty_ema':float(getattr(self,'_uncertainty_ema',1.0)),
                'n_options':int(getattr(self,'n_options',8)),
                'current_option':int(getattr(self,'current_option',0)),
                'option_age':int(getattr(self,'option_age',0)),
                'option_min_dwell':int(getattr(self,'option_min_dwell',3)),
                'option_lr':float(getattr(self,'option_lr',0.035)),
                'option_trace_lambda':float(getattr(self,'option_trace_lambda',0.92)),
                '_cue_memory':int(getattr(self,'_cue_memory',-1)),
                '_cue_memory_conf':float(getattr(self,'_cue_memory_conf',0.0)),
                'utility_lr':float(getattr(self,'utility_lr',0.06)),
                'utility_decay':float(getattr(self,'utility_decay',0.999)),
                '_last_utility_pred':float(getattr(self,'_last_utility_pred',0.0)),
                '_last_utility_err':float(getattr(self,'_last_utility_err',0.0)),
                '_last_utility_conf':float(getattr(self,'_last_utility_conf',0.0)),
                '_cue_reliability_alpha':float(getattr(self,'_cue_reliability_alpha',5.0)),
                '_cue_reliability_beta':float(getattr(self,'_cue_reliability_beta',2.0)),
                '_cue_episode_seen':bool(getattr(self,'_cue_episode_seen',False)),
                '_cue_episode_id':int(getattr(self,'_cue_episode_id',-1)),
                '_cue_episode_strength':float(getattr(self,'_cue_episode_strength',0.0)),
                'inv_lr':float(getattr(self,'inv_lr',0.018)),
                'symbol_lr':float(getattr(self,'symbol_lr',0.015)),
                '_symbol_decay':float(getattr(self,'_symbol_decay',0.995)),
                'actor_trace_lambda':float(getattr(self,'actor_trace_lambda',0.93)),
                '_external_td_ema':float(getattr(self,'_external_td_ema',0.0)),
                '_external_return_ema':float(getattr(self,'_external_return_ema',0.0)),
                '_last_external_reward':float(getattr(self,'_last_external_reward',0.0)),
                '_env_obs_conf':float(getattr(self,'_env_obs_conf',0.0)),
                '_pending_option':int(getattr(self,'_pending_option',0)),
                'curriculum_phase':int(getattr(self,'curriculum_phase',0)),
                'teacher_conf':float(getattr(self,'teacher_conf',0.0)),
                '_allostatic_error':float(getattr(self,'_allostatic_error',0.0)),
                '_last_epi_conf':float(getattr(self,'_last_epi_conf',0.0)),
                'plan_stage_idx':int(getattr(self,'plan_stage_idx',0)),
                'plan_age':int(getattr(self,'plan_age',0)),
                'plan_replan_interval':int(getattr(self,'plan_replan_interval',8)),
                'active_plan_token':str(getattr(self,'active_plan_token','explore')),
                'n_experts':int(getattr(self,'n_experts',4)),
                'consolidation_strength':float(getattr(self,'consolidation_strength',8e-4)),
                'fisher_decay':float(getattr(self,'fisher_decay',0.995)),
                '_consolidation_ema':float(getattr(self,'_consolidation_ema',0.0)),
                'autonomous_goal_conf':float(getattr(self,'autonomous_goal_conf',0.0)),
                'goal_age':int(getattr(self,'goal_age',0)),
                'goal_switch_interval':int(getattr(self,'goal_switch_interval',16)),
                'goal_lr':float(getattr(self,'goal_lr',0.012)),
                'goal_progress_ema':float(getattr(self,'goal_progress_ema',0.0)),
                'n_concepts':int(getattr(self,'n_concepts',96)),
                'concept_lr':float(getattr(self,'concept_lr',0.02)),
                'ood_lr':float(getattr(self,'ood_lr',0.01)),
                '_ood_score':float(getattr(self,'_ood_score',0.0)),
                'transfer_blend':float(getattr(self,'transfer_blend',0.08)),
                '_last_task_switch_t':int(getattr(self,'_last_task_switch_t',-10**9)),
                '_last_task_id_seen':int(getattr(self,'_last_task_id_seen',0)),
                'safety_enabled':bool(getattr(self,'safety_enabled',True)),
                'safety_risk_threshold':float(getattr(self,'safety_risk_threshold',0.68)),
                'safety_tool_penalty':float(getattr(self,'safety_tool_penalty',1.15)),
                'safety_plan_penalty':float(getattr(self,'safety_plan_penalty',1.00)),
                'safety_noop_bonus':float(getattr(self,'safety_noop_bonus',0.40)),
                '_safety_interventions':int(getattr(self,'_safety_interventions',0)),
                'self_improve_interval':int(getattr(self,'self_improve_interval',240)),
                'self_improve_rate':float(getattr(self,'self_improve_rate',0.04)),
                '_self_improve_last_t':int(getattr(self,'_self_improve_last_t',-10**9)),
                'max_task_profiles':int(getattr(self,'max_task_profiles',24)),
                '_next_task_profile':int(getattr(self,'_next_task_profile',0)),
            },
            'memory':{
                'input_history':list(self.input_history),
                'sequences':list(self.sequences),'cur_seq':list(self.cur_seq),
                'recent_rewards':list(self.recent_rewards),
                'autobiographical_log':list(self.autobiographical_log),
                'qualia':list(self.qualia.buf),
                'social_demo':list(self.social_demo),
                'instruction_text':str(getattr(self,'_instruction_text',"")),
                'language_last':dict(getattr(self,'_language_last',{})),
                'option_trace':list(getattr(self,'option_trace',[])),
                'option_credit_trace':list(getattr(self,'option_credit_trace',[])),
                'actor_trace':list(getattr(self,'actor_trace',[])),
                'symbol_tokens':list(getattr(self,'_last_tokens',[])),
                'symbol_text':str(getattr(self,'_last_text',"")),
                'symbol_vocab':dict(getattr(self,'_symbol_vocab',{})),
                'env_ctx':dict(getattr(self,'_env_ctx',{})) if isinstance(getattr(self,'_env_ctx',{}),dict) else {},
                'prev_env_ctx':dict(getattr(self,'_prev_env_ctx',{})) if isinstance(getattr(self,'_prev_env_ctx',{}),dict) else {},
                'plan_stack':list(getattr(self,'plan_stack',[])),
                'plan_trace':list(getattr(self,'plan_trace',[])),
                'episodic_events':list(getattr(self,'episodic_events',[])),
                'episodic_success':list(getattr(self,'episodic_success',[])),
                'social_goal_memory':list(getattr(self,'social_goal_memory',[])),
                'state_visit_counts':dict(getattr(self,'state_visit_counts',{})),
                'uncertainty_map':dict(getattr(self,'uncertainty_map',{})),
                'object_slots':{k:np.asarray(v,float).tolist() for (k,v) in getattr(self,'object_slots',{}).items()},
                'plan_library':{int(k):list(v) for (k,v) in getattr(self,'plan_library',{}).items()},
                'goal_bank':list(getattr(self,'goal_bank',[])),
                'last_concept_ids':[int(i) for i in getattr(self,'_last_concept_ids',[])],
                'transfer_task_bank':dict(getattr(self,'transfer_task_bank',{})),
                'self_improve_history':list(getattr(self,'self_improve_history',[])),
                'last_safety':dict(getattr(self,'_last_safety',{})),
                'last_action_explanation':dict(getattr(self,'_last_action_explanation',{})),
                'task_name_to_profile':dict(getattr(self,'_task_name_to_profile',{})),
                'task_profile_to_name':{int(k):str(v) for (k,v) in getattr(self,'_task_profile_to_name',{}).items()},
                'task_rawid_to_profile':{int(k):int(v) for (k,v) in getattr(self,'_task_rawid_to_profile',{}).items()},
            },
            'queues':{
                'priority_heaps':[list(q.heap) for q in self.queues],
                'priority_counters':[int(q.counter) for q in self.queues],
                'cortex_items':list(self.cortex_queue.items),
                'cortex_counter':int(self.cortex_queue._counter),
                'call_times':list(self._cortex_call_times),
            },
            'ltm': self.ltm.export_state() if hasattr(self,'ltm') else None,
            'relmem': self.relmem.export_state() if hasattr(self,'relmem') else None,
            'world_model': self.world_model.export_state() if hasattr(self,'world_model') else None,
        }
        with open(path,'wb') as f:
            pickle.dump(state,f,protocol=pickle.HIGHEST_PROTOCOL)
    def load_state(self, path:str):
        with open(path,'rb') as f:
            state=pickle.load(f)
        meta=state.get('meta',{})
        if int(meta.get('input_size',self.input_size)) != int(self.input_size):
            raise ValueError("incompatible input_size in saved state")
        if int(meta.get('A_E',self.A_E)) != int(self.A_E) or int(meta.get('M_E',self.M_E)) != int(self.M_E):
            raise ValueError("incompatible hidden dimensions in saved state")
        saved_actions=int(meta.get('n_actions',self.n_actions))
        if saved_actions > self.n_actions:
            self.expand_action_set(saved_actions)
        try:
            self.rng.bit_generator.state=state.get('rng_state',self.rng.bit_generator.state)
        except Exception:
            pass
        for n,v in state.get('arrays',{}).items():
            cur=getattr(self,n,None)
            if isinstance(cur,np.ndarray) and isinstance(v,np.ndarray) and cur.shape==v.shape:
                cur[...] = v
            elif isinstance(v,np.ndarray):
                setattr(self,n,v.copy())
        for dn,dv in state.get('dicts',{}).items():
            obj=getattr(self,dn,None)
            if isinstance(obj,dict) and isinstance(dv,dict):
                obj.clear(); obj.update(dv)
        for k,v in state.get('scalars',{}).items():
            setattr(self,k,v)
        self.max_task_profiles=int(max(1,getattr(self,'max_task_profiles',24)))
        self._ensure_task_array_shapes()
        try:
            if isinstance(self.capability_scales,dict):
                self.capability_scales.setdefault('belief_utility',0.55)
        except Exception:
            self.capability_scales={'belief_utility':0.55}
        if not isinstance(getattr(self,'utility_feature_names',None),(tuple,list)) or len(getattr(self,'utility_feature_names',[])) != int(getattr(self,'_utility_dim',10)):
            self.utility_feature_names=(
                'bias','move','progress','key_gain','door_gain','cue_info',
                'tool_effect','plan_effect','terminal_success','effort'
            )
        if not isinstance(getattr(self,'utility_weights',None),np.ndarray) or self.utility_weights.ndim != 2 or self.utility_weights.shape[1] != int(getattr(self,'_utility_dim',10)):
            base=np.array([0.00,0.12,0.42,0.58,0.62,0.06,0.26,0.18,0.90,-0.18],float)
            self.utility_weights=np.tile(base,(int(getattr(self,'max_task_profiles',24)),1))
        if not isinstance(getattr(self,'utility_var',None),np.ndarray) or self.utility_var.shape != self.utility_weights.shape:
            self.utility_var=np.ones_like(self.utility_weights,float)*0.80
        if not isinstance(getattr(self,'_utility_task_err_ema',None),np.ndarray) or self._utility_task_err_ema.shape[0] != self.utility_weights.shape[0]:
            self._utility_task_err_ema=np.zeros(self.utility_weights.shape[0],float)
        if not isinstance(getattr(self,'_utility_shift_ema',None),np.ndarray) or self._utility_shift_ema.shape[0] != self.utility_weights.shape[0]:
            self._utility_shift_ema=np.zeros(self.utility_weights.shape[0],float)
        if not isinstance(getattr(self,'_last_utility_bias',None),np.ndarray) or self._last_utility_bias.size != self.n_actions:
            self._last_utility_bias=np.zeros(self.n_actions,float)
        if not isinstance(getattr(self,'W_lang_act',None),np.ndarray) or self.W_lang_act.shape != (self.n_actions,self.input_size):
            self.W_lang_act=self.rng.normal(0,0.02,size=(self.n_actions,self.input_size))
        if not isinstance(getattr(self,'action_usage_ema',None),np.ndarray) or self.action_usage_ema.size != self.n_actions:
            self.action_usage_ema=np.zeros(self.n_actions,float)
        if not isinstance(getattr(self,'action_effective_ema',None),np.ndarray) or self.action_effective_ema.size != self.n_actions:
            self.action_effective_ema=np.zeros(self.n_actions,float)
        if not isinstance(getattr(self,'action_return_ema',None),np.ndarray) or self.action_return_ema.size != self.n_actions:
            self.action_return_ema=np.zeros(self.n_actions,float)
        if not isinstance(getattr(self,'_last_tool_plan_bias',None),np.ndarray) or self._last_tool_plan_bias.size != self.n_actions:
            self._last_tool_plan_bias=np.zeros(self.n_actions,float)
        self._cue_reliability_alpha=float(max(0.5,getattr(self,'_cue_reliability_alpha',5.0)))
        self._cue_reliability_beta=float(max(0.5,getattr(self,'_cue_reliability_beta',2.0)))
        self.safety_enabled=bool(getattr(self,'safety_enabled',True))
        self.safety_risk_threshold=float(np.clip(getattr(self,'safety_risk_threshold',0.68),0.2,0.95))
        self.safety_tool_penalty=float(np.clip(getattr(self,'safety_tool_penalty',1.15),0.1,3.0))
        self.safety_plan_penalty=float(np.clip(getattr(self,'safety_plan_penalty',1.00),0.1,3.0))
        self.safety_noop_bonus=float(np.clip(getattr(self,'safety_noop_bonus',0.40),0.0,2.0))
        lowrank=state.get('lowrank',{})
        for name,blk in lowrank.items():
            lr=getattr(self,name,None)
            if lr is None: continue
            if lr.U.shape==blk.get('U',np.zeros(0)).shape: lr.U[...] = blk['U']
            if lr.V.shape==blk.get('V',np.zeros(0)).shape: lr.V[...] = blk['V']
            if lr.F.shape==blk.get('F',np.zeros(0)).shape: lr.F[...] = blk['F']
            if lr.D.shape==blk.get('D',np.zeros(0)).shape: lr.D[...] = blk['D']
        pops=state.get('pops',{})
        for name,blk in pops.items():
            pop=getattr(self,name,None)
            if pop is None: continue
            for fld in ('v','ref','a','s','rate'):
                arr=getattr(pop,fld,None); val=blk.get(fld,None)
                if isinstance(arr,np.ndarray) and isinstance(val,np.ndarray) and arr.shape==val.shape:
                    arr[...] = val
        mem=state.get('memory',{})
        self.input_history=list(mem.get('input_history',self.input_history))
        self.sequences=list(mem.get('sequences',self.sequences))
        self.cur_seq=list(mem.get('cur_seq',self.cur_seq))
        self.recent_rewards=collections.deque(mem.get('recent_rewards',list(self.recent_rewards)), maxlen=200)
        self.autobiographical_log=collections.deque(mem.get('autobiographical_log',list(self.autobiographical_log)), maxlen=4096)
        self.qualia.buf=collections.deque(mem.get('qualia',list(self.qualia.buf)), maxlen=self.qualia.buf.maxlen)
        self.qualia.last=self.qualia.buf[-1] if self.qualia.buf else None
        raw_demo=list(mem.get('social_demo', list(self.social_demo)))
        self.social_demo=collections.deque(maxlen=self.social_demo.maxlen)
        for item in raw_demo:
            try:
                cue, act, conf, tt = item
                self.social_demo.append((self._fit_dim_vec(cue, self.input_size), int(act), float(conf), int(tt)))
            except Exception:
                continue
        self._instruction_text=str(mem.get('instruction_text', getattr(self,'_instruction_text',"")))
        self._language_last=dict(mem.get('language_last', getattr(self,'_language_last',{}))) if isinstance(mem.get('language_last',{}),dict) else {'confidence':0.0,'instruction':self._instruction_text[:120]}
        self.option_trace=collections.deque(mem.get('option_trace', list(getattr(self,'option_trace',[]))), maxlen=getattr(self.option_trace,'maxlen',192))
        self.option_credit_trace=collections.deque(mem.get('option_credit_trace', list(getattr(self,'option_credit_trace',[]))), maxlen=getattr(self.option_credit_trace,'maxlen',128))
        self.actor_trace=collections.deque(mem.get('actor_trace', list(getattr(self,'actor_trace',[]))), maxlen=getattr(self.actor_trace,'maxlen',256))
        self._last_tokens=list(mem.get('symbol_tokens', list(getattr(self,'_last_tokens',[]))))
        self._last_text=str(mem.get('symbol_text', getattr(self,'_last_text',"")))
        self._symbol_vocab=collections.Counter(mem.get('symbol_vocab', dict(getattr(self,'_symbol_vocab',{}))))
        self._env_ctx=dict(mem.get('env_ctx', getattr(self,'_env_ctx',{}))) if isinstance(mem.get('env_ctx',{}),dict) else {}
        self._prev_env_ctx=dict(mem.get('prev_env_ctx', getattr(self,'_prev_env_ctx',{}))) if isinstance(mem.get('prev_env_ctx',{}),dict) else {}
        self.plan_stack=collections.deque(mem.get('plan_stack', list(getattr(self,'plan_stack',[]))), maxlen=getattr(self.plan_stack,'maxlen',16))
        self.plan_trace=collections.deque(mem.get('plan_trace', list(getattr(self,'plan_trace',[]))), maxlen=getattr(self.plan_trace,'maxlen',256))
        self.episodic_events=collections.deque(mem.get('episodic_events', list(getattr(self,'episodic_events',[]))), maxlen=getattr(self.episodic_events,'maxlen',8192))
        self.episodic_success=collections.deque(mem.get('episodic_success', list(getattr(self,'episodic_success',[]))), maxlen=getattr(self.episodic_success,'maxlen',2048))
        self.social_goal_memory=collections.deque(mem.get('social_goal_memory', list(getattr(self,'social_goal_memory',[]))), maxlen=getattr(self.social_goal_memory,'maxlen',128))
        self.state_visit_counts=collections.Counter(mem.get('state_visit_counts', dict(getattr(self,'state_visit_counts',{}))))
        self.uncertainty_map=collections.defaultdict(float, mem.get('uncertainty_map', dict(getattr(self,'uncertainty_map',{}))))
        raw_slots=mem.get('object_slots', {})
        if isinstance(raw_slots,dict):
            for k,v in raw_slots.items():
                try:
                    self.object_slots[str(k)]=np.asarray(v,float)
                except Exception:
                    continue
        raw_pl=mem.get('plan_library', {})
        if isinstance(raw_pl,dict):
            pl={}
            for k,v in raw_pl.items():
                try:
                    pl[int(k)]=[str(t) for t in list(v)]
                except Exception:
                    continue
            if pl:
                self.plan_library=pl
        raw_goal=list(mem.get('goal_bank', list(getattr(self,'goal_bank',[]))))
        self.goal_bank=collections.deque(maxlen=getattr(self.goal_bank,'maxlen',512))
        for it in raw_goal:
            if not isinstance(it,dict):
                continue
            try:
                vec=self._fit_dim_vec(it.get('vec',np.zeros(self.input_size,float)), self.input_size)
                self.goal_bank.append({
                    'vec':vec.copy(),
                    'conf':float(it.get('conf',0.0)),
                    'task':int(it.get('task',0)),
                    't':int(it.get('t',0)),
                    'reward':float(it.get('reward',0.0)),
                })
            except Exception:
                continue
        self._last_concept_ids=[int(i) for i in mem.get('last_concept_ids', list(getattr(self,'_last_concept_ids',[])))[:32]]
        raw_bank=mem.get('transfer_task_bank', {})
        self.transfer_task_bank={}
        if isinstance(raw_bank,dict):
            for k,v in raw_bank.items():
                try:
                    tid=int(k)
                    if not isinstance(v,dict):
                        continue
                    ent={
                        'action_weights':np.asarray(v.get('action_weights',self.action_weights),float).copy(),
                        'avoid_weights':np.asarray(v.get('avoid_weights',self.avoid_weights),float).copy(),
                        'utility':np.asarray(v.get('utility',np.zeros(self._utility_dim,float)),float).ravel().copy(),
                        'tool_eff':float(v.get('tool_eff',0.0)),
                        'plan_eff':float(v.get('plan_eff',0.0)),
                        'quality':float(v.get('quality',0.0)),
                        't':int(v.get('t',0)),
                    }
                    if ent['action_weights'].shape == self.action_weights.shape and ent['avoid_weights'].shape == self.avoid_weights.shape:
                        if ent['utility'].size != self._utility_dim:
                            ent['utility']=self._fit_dim_vec(ent['utility'], self._utility_dim)
                        self.transfer_task_bank[tid]=ent
                except Exception:
                    continue
        self.self_improve_history=collections.deque(mem.get('self_improve_history', list(getattr(self,'self_improve_history',[]))), maxlen=getattr(self.self_improve_history,'maxlen',256))
        self._last_safety=dict(mem.get('last_safety', getattr(self,'_last_safety',{}))) if isinstance(mem.get('last_safety',{}),dict) else {'risk':0.0,'intervened':False,'components':{}}
        self._last_action_explanation=dict(mem.get('last_action_explanation', getattr(self,'_last_action_explanation',{}))) if isinstance(mem.get('last_action_explanation',{}),dict) else {}
        self._task_name_to_profile=dict(mem.get('task_name_to_profile', getattr(self,'_task_name_to_profile',{}))) if isinstance(mem.get('task_name_to_profile',{}),dict) else {}
        self._task_profile_to_name={int(k):str(v) for (k,v) in dict(mem.get('task_profile_to_name', getattr(self,'_task_profile_to_name',{}))).items()} if isinstance(mem.get('task_profile_to_name',{}),dict) else dict(getattr(self,'_task_profile_to_name',{}))
        self._task_rawid_to_profile={int(k):int(v) for (k,v) in dict(mem.get('task_rawid_to_profile', getattr(self,'_task_rawid_to_profile',{}))).items()} if isinstance(mem.get('task_rawid_to_profile',{}),dict) else dict(getattr(self,'_task_rawid_to_profile',{}))
        self._next_task_profile=int(max(getattr(self,'_next_task_profile',0), max(self._task_profile_to_name.keys(), default=-1)+1))
        self._ensure_task_array_shapes()
        self._update_object_model(self._env_ctx if isinstance(self._env_ctx,dict) else {})
        self._pending_external_td=None
        qd=state.get('queues',{})
        heaps=qd.get('priority_heaps',[])
        counters=qd.get('priority_counters',[])
        for i,q in enumerate(self.queues):
            if i < len(heaps): q.heap=list(heaps[i])
            q.counter=int(counters[i]) if i < len(counters) else len(q.heap)
        self.cortex_queue.items=list(qd.get('cortex_items',self.cortex_queue.items))
        self.cortex_queue._counter=int(qd.get('cortex_counter',self.cortex_queue._counter))
        self._cortex_call_times=collections.deque(qd.get('call_times',list(self._cortex_call_times)), maxlen=128)
        try:
            self.ltm.import_state(state.get('ltm',None))
        except Exception:
            pass
        try:
            self.relmem.import_state(state.get('relmem',None))
        except Exception:
            pass
        try:
            self.world_model.import_state(state.get('world_model',None))
        except Exception:
            pass
        try:
            self.world_model.set_goal(self._planner_goal)
        except Exception:
            pass
        self._wm_prev_action=int(np.clip(getattr(self,'_wm_prev_action',self.last_pred_action),0,max(0,self.n_actions-1)))

    # ---------- introspection ----------
    def introspect(self)->dict: 
        rep=self.introspector.report(self)
        # add a few new diagnostics
        rep['hippo_ctx_novelty']=float(getattr(self,'_ctx_novelty',0.0))
        rep['cereb_err_norm']=float(getattr(self,'_last_cereb_err_norm',0.0))
        rep['hormones']=self.hormones.copy()
        rep['glia']=self.glia.copy(); rep['immune']=self.immune.copy(); rep['vascular']=self.vascular.copy()
        rep['development']={'stage':str(self.development_stage),'age_steps':int(self.age_steps),'sp_period':int(self._sp_period)}
        rep['sleep']={'stage':str(self.sleep_stage),'step':int(self.sleep_stage_step),'pressure':float(self.sleep_pressure)}
        rep['body']={'pos':self.body_pos.tolist(),'vel':self.body_vel.tolist(),'intero':self.interoception.tolist()}
        rep['autobiographical_len']=int(len(self.autobiographical_log))
        rep['n_actions']=int(self.n_actions)
        try:
            rep['ltm']={
                'size':int(self.ltm.size),
                'capacity':int(self.ltm.capacity),
                'pending_traces':int(len(self.ltm.pending)),
                'last_confidence':float(self._ltm_last.get('confidence',0.0)),
                'last_novelty':float(self._ltm_last.get('novelty',1.0)),
                'last_value':float(self._ltm_last.get('value',0.0)),
                'store_stride':int(getattr(self,'ltm_store_stride',5)),
                'td_store_thresh':float(getattr(self,'ltm_td_store_thresh',0.15)),
                'nov_store_thresh':float(getattr(self,'ltm_novelty_store_thresh',0.30)),
            }
        except Exception:
            rep['ltm']={'size':0,'capacity':0,'pending_traces':0,'last_confidence':0.0,'last_novelty':1.0,'last_value':0.0,'store_stride':5,'td_store_thresh':0.15,'nov_store_thresh':0.30}
        try:
            rep['relmem']={
                'size':int(self.relmem.size),
                'capacity':int(self.relmem.capacity),
                'last_confidence':float(self._rel_last.get('confidence',0.0)),
                'last_indices':[int(i) for i in self._rel_last.get('indices',[])[:8]],
            }
        except Exception:
            rep['relmem']={'size':0,'capacity':0,'last_confidence':0.0,'last_indices':[]}
        try:
            rep['planner']={
                'confidence':float(self._planner_last.get('confidence',0.0)),
                'model_error':float(getattr(self.world_model,'last_pred_err',0.0)),
                'horizon':int(getattr(self.world_model,'horizon',0)),
                'rollouts':int(getattr(self.world_model,'rollouts',0)),
                'goal_norm':float(np.linalg.norm(self._planner_goal)),
            }
        except Exception:
            rep['planner']={'confidence':0.0,'model_error':0.0,'horizon':0,'rollouts':0,'goal_norm':0.0}
        rep['affordance']={
            'uncertainty_ema':float(getattr(self,'_uncertainty_ema',1.0)),
            'tool_aff':float(self._last_aff[4]) if isinstance(getattr(self,'_last_aff',None),np.ndarray) and self._last_aff.size > 4 else 0.0,
            'plan_aff':float(self._last_aff[5]) if isinstance(getattr(self,'_last_aff',None),np.ndarray) and self._last_aff.size > 5 else 0.0,
            'ctx_conf':float(getattr(self,'_env_obs_conf',0.0)),
        }
        rep['options']={
            'current':int(getattr(self,'current_option',0)),
            'age':int(getattr(self,'option_age',0)),
            'trace_len':int(len(getattr(self,'option_trace',[]))),
            'cue_memory':int(getattr(self,'_cue_memory',-1)),
            'cue_memory_conf':float(getattr(self,'_cue_memory_conf',0.0)),
        }
        rep['symbol']={
            'state_norm':float(np.linalg.norm(getattr(self,'_symbol_state',np.zeros(1,float)))),
            'last_tokens':list(getattr(self,'_last_tokens',[]))[:12],
            'vocab_size':int(len(getattr(self,'_symbol_vocab',{}))),
        }
        rep['inverse']={
            'move_norm':float(np.linalg.norm(getattr(self,'W_inv_move',np.zeros((1,1),float)))),
            'tool_norm':float(np.linalg.norm(getattr(self,'W_inv_tool',np.zeros((1,1),float)))),
            'external_td_ema':float(getattr(self,'_external_td_ema',0.0)),
        }
        tid=int(self._task_profile_index(
            task_id=getattr(self,'_current_task_id',0),
            task_name=(self._env_ctx.get('task_name',None) if isinstance(getattr(self,'_env_ctx',None),dict) else None),
            create=True,
        ))
        try:
            w=np.asarray(getattr(self,'utility_weights',np.zeros((1,10),float)),float)
            names=list(getattr(self,'utility_feature_names',[]))
            ww=w[tid] if (w.ndim == 2 and w.shape[0] > 0) else np.zeros(10,float)
            wd={str(names[i]) if i < len(names) else f'f{i}':float(ww[i]) for i in range(min(10,ww.size))}
        except Exception:
            wd={}
        rep['belief_utility']={
            'task_id':int(tid),
            'confidence':float(getattr(self,'_last_utility_conf',0.0)),
            'pred':float(getattr(self,'_last_utility_pred',0.0)),
            'err':float(getattr(self,'_last_utility_err',0.0)),
            'task_err_ema':float(getattr(self,'_utility_task_err_ema',np.zeros(max(1,int(getattr(self,'max_task_profiles',24))),float))[tid]) if isinstance(getattr(self,'_utility_task_err_ema',None),np.ndarray) and getattr(self,'_utility_task_err_ema').size > tid else 0.0,
            'shift_ema':float(getattr(self,'_utility_shift_ema',np.zeros(max(1,int(getattr(self,'max_task_profiles',24))),float))[tid]) if isinstance(getattr(self,'_utility_shift_ema',None),np.ndarray) and getattr(self,'_utility_shift_ema').size > tid else 0.0,
            'cue_reliability':float(self._cue_reliability()) if hasattr(self,'_cue_reliability') else 0.5,
            'last_bias_norm':float(np.linalg.norm(getattr(self,'_last_utility_bias',np.zeros(1,float)))),
            'weights':wd,
        }
        rep['causal']={
            'ctx_norm':float(np.linalg.norm(getattr(self,'_last_causal_ctx',np.zeros(1,float)))),
            'counterfactual_gain':float(getattr(self,'_counterfactual_gain',0.0)),
            'edge_mean':float(np.mean(getattr(self,'causal_edge_values',np.zeros((1,1),float)))),
            'object_vec_norm':float(np.linalg.norm(getattr(self,'_last_object_vec',np.zeros(1,float)))),
        }
        rep['planning_program']={
            'active_token':str(getattr(self,'active_plan_token','explore')),
            'stack_len':int(len(getattr(self,'plan_stack',[]))),
            'trace_len':int(len(getattr(self,'plan_trace',[]))),
            'stage_idx':int(getattr(self,'plan_stage_idx',0)),
            'curriculum_phase':int(getattr(self,'curriculum_phase',0)),
        }
        rep['episodic_rich']={
            'events':int(len(getattr(self,'episodic_events',[]))),
            'success_events':int(len(getattr(self,'episodic_success',[]))),
            'last_conf':float(getattr(self,'_last_epi_conf',0.0)),
        }
        rep['self_model']=dict(getattr(self,'self_model',{}))
        rep['active_perception']={
            'visited_states':int(len(getattr(self,'state_visit_counts',{}))),
            'uncertainty_cells':int(len(getattr(self,'uncertainty_map',{}))),
            'last_bias_norm':float(np.linalg.norm(getattr(self,'_last_active_bias',np.zeros(1,float)))),
        }
        rep['experts']={
            'n_experts':int(getattr(self,'n_experts',0)),
            'usage':np.asarray(getattr(self,'expert_usage',np.zeros(1,float)),float).tolist(),
            'last_conf':float(np.max(getattr(self,'_last_expert_probs',np.ones(1,float)))),
        }
        rep['continual']={
            'consolidation_ema':float(getattr(self,'_consolidation_ema',0.0)),
            'fisher_mean':float(np.mean(getattr(self,'fisher_action',np.zeros((1,1),float)))),
        }
        rep['allostasis']={
            'error':float(getattr(self,'_allostatic_error',0.0)),
            'integrator':np.asarray(getattr(self,'homeo_integrator',np.zeros(1,float)),float).tolist(),
        }
        rep['autonomous_goal']={
            'conf':float(getattr(self,'autonomous_goal_conf',0.0)),
            'age':int(getattr(self,'goal_age',0)),
            'bank_size':int(len(getattr(self,'goal_bank',[]))),
            'progress_ema':float(getattr(self,'goal_progress_ema',0.0)),
            'bias_norm':float(np.linalg.norm(getattr(self,'_last_goal_bias',np.zeros(1,float)))),
        }
        rep['concept_memory']={
            'n_concepts':int(getattr(self,'n_concepts',0)),
            'active_ids':list(getattr(self,'_last_concept_ids',[]))[:10],
            'counts_mean':float(np.mean(getattr(self,'concept_counts',np.zeros(1,float)))),
            'bias_norm':float(np.linalg.norm(getattr(self,'_last_concept_bias',np.zeros(1,float)))),
        }
        rep['ood']={
            'score':float(getattr(self,'_ood_score',0.0)),
            'task_counts':np.asarray(getattr(self,'task_embed_count',np.zeros(max(1,int(getattr(self,'max_task_profiles',24))),float)),float).tolist(),
        }
        rep['social']={
            'demo_buffer':int(len(self.social_demo)),
            'confidence':float(self._social_last.get('confidence',0.0)) if isinstance(self._social_last,dict) else 0.0,
            'instruction':str(getattr(self,'_instruction_text',""))[:120],
        }
        rep['language']={
            'confidence':float(self._language_last.get('confidence',0.0)) if isinstance(getattr(self,'_language_last',None),dict) else 0.0,
            'instruction':str(self._language_last.get('instruction',''))[:120] if isinstance(getattr(self,'_language_last',None),dict) else '',
            'weight_norm':float(np.linalg.norm(getattr(self,'W_lang_act',np.zeros((1,1),float)))),
        }
        rep['tool_planner_efficiency']={
            'tool_effective_ema':float(self.action_effective_ema[4]) if isinstance(getattr(self,'action_effective_ema',None),np.ndarray) and self.action_effective_ema.size > 4 else 0.0,
            'plan_effective_ema':float(self.action_effective_ema[5]) if isinstance(getattr(self,'action_effective_ema',None),np.ndarray) and self.action_effective_ema.size > 5 else 0.0,
            'tool_return_ema':float(self.action_return_ema[4]) if isinstance(getattr(self,'action_return_ema',None),np.ndarray) and self.action_return_ema.size > 4 else 0.0,
            'plan_return_ema':float(self.action_return_ema[5]) if isinstance(getattr(self,'action_return_ema',None),np.ndarray) and self.action_return_ema.size > 5 else 0.0,
            'last_bias_norm':float(np.linalg.norm(getattr(self,'_last_tool_plan_bias',np.zeros(1,float)))),
        }
        rep['transfer']={
            'bank_size':int(len(getattr(self,'transfer_task_bank',{}))),
            'blend':float(getattr(self,'transfer_blend',0.08)),
            'last_switch_t':int(getattr(self,'_last_task_switch_t',-1)),
            'last_task_id':int(getattr(self,'_last_task_id_seen',-1)),
        }
        rep['task_profiles']={
            'max':int(getattr(self,'max_task_profiles',24)),
            'known':int(len(getattr(self,'_task_profile_to_name',{}))),
            'current_id':int(getattr(self,'_current_task_id',0)),
            'current_name':str(self._task_profile_name(getattr(self,'_current_task_id',0))),
        }
        rep['safety']={
            'enabled':bool(getattr(self,'safety_enabled',True)),
            'risk_threshold':float(getattr(self,'safety_risk_threshold',0.68)),
            'last':dict(getattr(self,'_last_safety',{})),
            'interventions':int(getattr(self,'_safety_interventions',0)),
        }
        rep['decision_explanation']=dict(getattr(self,'_last_action_explanation',{}))
        rep['self_improvement']={
            'interval':int(getattr(self,'self_improve_interval',240)),
            'rate':float(getattr(self,'self_improve_rate',0.04)),
            'history_len':int(len(getattr(self,'self_improve_history',[]))),
            'last':(list(getattr(self,'self_improve_history',[]))[-1] if len(getattr(self,'self_improve_history',[]))>0 else {}),
            'external_return_ema':float(getattr(self,'_external_return_ema',0.0)),
        }
        rep['population']={
            'sensory_dim':int(self.S_E),
            'associative_dim':int(self.M_E),
            'sensory_scale':float(getattr(self,'sensory_scale',1.5)),
            'associative_ratio':float(getattr(self,'associative_ratio',0.75)),
        }
        rep['discount']=float(self.discount)
        rep['cortex']={
            'enabled':bool(self.cortex_enabled),
            'queue_len':int(len(self.cortex_queue)),
            'last_score':float(getattr(self,'_last_cortex_score',0.0)),
            'last_call_t':int(getattr(self,'_last_cortex_call',-1)),
            'last_confidence':float(getattr(getattr(self,'_last_cortex_response',None),'confidence',0.0)) if self._last_cortex_response is not None else 0.0,
            'last_latency_ms':float(getattr(getattr(self,'_last_cortex_response',None),'latency_ms',0.0)) if self._last_cortex_response is not None else 0.0,
            'bias_confidence':float(getattr(self,'_cortex_bias_conf',0.0)),
            'conf_eff':float(getattr(self,'_last_cortex_conf_eff',0.0)),
            'suppress_error':bool(getattr(self,'_cortex_suppress_error',False)),
            'refractory_until':int(getattr(self,'_cortex_refractory_until',-1)),
        }
        return rep
    def get_qualia_trace(self,last_n=256): return self.qualia.get(last_n=last_n)
    def get_current_qualia(self): return self.qualia.last if self.qualia.last is not None else {}
